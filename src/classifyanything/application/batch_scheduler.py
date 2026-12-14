"""Adaptive micro-batch scheduler with worker-thread warmup, GPU keep-alive, and live engine swap."""

from __future__ import annotations

import asyncio
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np

from classifyanything.core.exceptions import ServiceOverloadedError
from classifyanything.core.logging import get_logger
from classifyanything.core.metrics import BATCH_SIZE_HISTOGRAM, INFLIGHT_QUEUE_DEPTH
from classifyanything.domain.ports import VisionEnginePort

logger = get_logger(__name__)


@dataclass(slots=True)
class _BatchItem:
    tensor: np.ndarray  # shape (1, 3, H, W)
    future: asyncio.Future[tuple[np.ndarray, float]]
    enqueued_at: float


class AdaptiveBatchScheduler:
    """Routes single-image inference with bounded latency, worker-thread affinity, and load shedding.

    - When max_batch_size <= 1 (Pure CPU latency-first mode):
      uses direct Semaphore + dedicated threadpool bypass (0ms queue wait overhead).
    - When max_batch_size > 1 (Consumer GPU <=4060 Ti mode):
      greedily drains queued requests with optional coalesce window + adaptive GPU P-state keep-alive.
    """

    def __init__(
        self,
        vision_engine: VisionEnginePort,
        *,
        max_batch_size: int = 1,
        max_wait_ms: float = 2.5,
        max_queue_size: int = 128,
        max_concurrent_inferences: int = 2,
        gpu_keepalive_enabled: bool = False,
        gpu_keepalive_interval_sec: float = 1.5,
        gpu_keepalive_target_ms: float = 5.0,
        gpu_keepalive_max_burst: int = 12,
        gpu_keepalive_idle_timeout_sec: float = 300.0,
    ) -> None:
        self.vision_engine = vision_engine
        self.max_batch_size = max(1, max_batch_size)
        self.max_wait_sec = max(0.0, max_wait_ms / 1000.0)
        self.max_queue_size = max(1, max_queue_size)
        self.max_concurrent = max(1, max_concurrent_inferences)

        self.gpu_keepalive_enabled = bool(gpu_keepalive_enabled)
        self.gpu_keepalive_interval_sec = max(0.25, float(gpu_keepalive_interval_sec))
        self.gpu_keepalive_target_ms = max(1.0, float(gpu_keepalive_target_ms))
        self.gpu_keepalive_max_burst = max(1, int(gpu_keepalive_max_burst))
        self.gpu_keepalive_idle_timeout_sec = max(0.0, float(gpu_keepalive_idle_timeout_sec))

        self._executor = ThreadPoolExecutor(
            max_workers=self.max_concurrent,
            thread_name_prefix="vision-infer",
        )
        self._semaphore = asyncio.Semaphore(self.max_concurrent)
        self._swap_lock = asyncio.Lock()
        self._inflight = 0
        self._queue: asyncio.Queue[_BatchItem] | None = None
        self._worker_task: asyncio.Task[None] | None = None
        self._keepalive_task: asyncio.Task[None] | None = None
        self._last_activity_ts = time.monotonic()
        self._stopped = False

    @property
    def keepalive_active(self) -> bool:
        return (
            self._keepalive_task is not None
            and not self._keepalive_task.done()
            and self._supports_gpu_keepalive()
        )

    def _supports_gpu_keepalive(self) -> bool:
        return (
            self.gpu_keepalive_enabled
            and self.vision_engine.backend_name.startswith("ort-cuda")
            and hasattr(self.vision_engine, "keepalive_ping")
        )

    def _touch_activity(self) -> None:
        self._last_activity_ts = time.monotonic()

    async def start(self) -> None:
        self._stopped = False
        self._touch_activity()
        if self.max_batch_size > 1:
            self._queue = asyncio.Queue(maxsize=self.max_queue_size)
            self._worker_task = asyncio.create_task(self._batch_loop(), name="vision-batch-loop")
            logger.info(
                "micro_batch_scheduler_started",
                max_batch_size=self.max_batch_size,
                max_wait_ms=round(self.max_wait_sec * 1000, 2),
                max_queue_size=self.max_queue_size,
            )
        else:
            self._queue = None
            self._worker_task = None

        self._start_keepalive_if_needed()

    def _start_keepalive_if_needed(self) -> None:
        if self._keepalive_task is not None and not self._keepalive_task.done():
            return
        if self._supports_gpu_keepalive():
            self._keepalive_task = asyncio.create_task(
                self._keepalive_loop(), name="gpu-pstate-keepalive"
            )
            logger.info(
                "gpu_keepalive_started",
                backend=self.vision_engine.backend_name,
                interval_sec=self.gpu_keepalive_interval_sec,
                target_ms=self.gpu_keepalive_target_ms,
                idle_timeout_sec=self.gpu_keepalive_idle_timeout_sec,
            )

    async def _stop_background_tasks(self) -> None:
        for task_attr in ("_keepalive_task", "_worker_task"):
            task: asyncio.Task[None] | None = getattr(self, task_attr)
            if task is not None:
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass
                setattr(self, task_attr, None)

    async def stop(self) -> None:
        self._stopped = True
        await self._stop_background_tasks()
        self._executor.shutdown(wait=False)

    async def warmup(self, batch_sizes: list[int], image_size: int) -> float:
        """Run warmup inside the inference worker thread(s) for CUDA context & Graph affinity."""
        loop = asyncio.get_running_loop()
        self._touch_activity()

        def _warmup_on_worker() -> float:
            return self.vision_engine.warmup(batch_sizes, image_size)

        elapsed_ms = await loop.run_in_executor(self._executor, _warmup_on_worker)
        # Ensure keep-alive is armed after engine transitions to ready
        if not self._stopped:
            self._start_keepalive_if_needed()
        return elapsed_ms

    async def swap_engine(
        self,
        new_engine: VisionEnginePort,
        *,
        max_batch_size: int,
        max_wait_ms: float,
        max_concurrent_inferences: int,
        gpu_keepalive_enabled: bool,
        warmup_batch_sizes: list[int],
        image_size: int,
    ) -> float:
        """Atomically swap active VisionEngine and reconfigure worker pool + keep-alive."""
        async with self._swap_lock:
            # Wait briefly for any in-flight inferences to finish cleanly
            wait_deadline = time.monotonic() + 5.0
            while self._inflight > 0 and time.monotonic() < wait_deadline:
                await asyncio.sleep(0.005)

            self._stopped = True
            await self._stop_background_tasks()
            old_executor = self._executor

            self.vision_engine = new_engine
            self.max_batch_size = max(1, max_batch_size)
            self.max_wait_sec = max(0.0, max_wait_ms / 1000.0)
            self.max_concurrent = max(1, max_concurrent_inferences)
            self.gpu_keepalive_enabled = bool(gpu_keepalive_enabled)

            self._executor = ThreadPoolExecutor(
                max_workers=self.max_concurrent,
                thread_name_prefix="vision-infer",
            )
            self._semaphore = asyncio.Semaphore(self.max_concurrent)

            self._stopped = False
            self._touch_activity()
            if self.max_batch_size > 1:
                self._queue = asyncio.Queue(maxsize=self.max_queue_size)
                self._worker_task = asyncio.create_task(
                    self._batch_loop(), name="vision-batch-loop"
                )
            else:
                self._queue = None
                self._worker_task = None

            warmup_ms = await self.warmup(warmup_batch_sizes, image_size)
            old_executor.shutdown(wait=False)
            return warmup_ms

    def _run_forward_sync(self, batch_tensor: np.ndarray) -> tuple[np.ndarray, float]:
        t0 = time.perf_counter()
        embeddings = self.vision_engine.encode_images(batch_tensor)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        BATCH_SIZE_HISTOGRAM.labels(backend=self.vision_engine.backend_name).observe(
            batch_tensor.shape[0]
        )
        return embeddings, elapsed_ms

    def _run_keepalive_sync(self) -> float:
        """Execute lightweight self-healing GPU ping on the inference worker thread."""
        ping_fn = getattr(self.vision_engine, "keepalive_ping", None)
        if ping_fn is None or not self.vision_engine.is_ready:
            return 0.0
        ms = float(ping_fn())
        if ms > self.gpu_keepalive_target_ms:
            recover_goal = max(3.5, self.gpu_keepalive_target_ms * 0.85)
            for _ in range(self.gpu_keepalive_max_burst):
                if self._stopped or self._inflight > 0:
                    break
                ms = float(ping_fn())
                if ms <= recover_goal:
                    break
        return ms

    async def _keepalive_loop(self) -> None:
        loop = asyncio.get_running_loop()
        while not self._stopped:
            try:
                await asyncio.sleep(self.gpu_keepalive_interval_sec)
            except asyncio.CancelledError:
                return

            if self._stopped or not self._supports_gpu_keepalive():
                continue
            if self._inflight > 0 or not self.vision_engine.is_ready:
                continue
            if (
                self.gpu_keepalive_idle_timeout_sec > 0.0
                and (time.monotonic() - self._last_activity_ts)
                > self.gpu_keepalive_idle_timeout_sec
            ):
                continue

            try:
                await loop.run_in_executor(self._executor, self._run_keepalive_sync)
            except asyncio.CancelledError:
                return
            except Exception as exc:
                logger.debug("gpu_keepalive_tick_error", reason=str(exc))

    async def infer_single(self, tensor: np.ndarray) -> tuple[np.ndarray, float]:
        """Encode one image tensor (1, 3, H, W) -> (embedding (D,), vision_ms)."""
        if self._inflight >= self.max_queue_size:
            raise ServiceOverloadedError(
                f"Inference queue saturated ({self._inflight}/{self.max_queue_size}); retry shortly"
            )
        self._touch_activity()

        # Zero-overhead direct path when batching is disabled (CPU latency mode)
        if self.max_batch_size <= 1 or self._queue is None:
            self._inflight += 1
            INFLIGHT_QUEUE_DEPTH.set(self._inflight)
            try:
                async with self._semaphore:
                    loop = asyncio.get_running_loop()
                    embs, ms = await loop.run_in_executor(
                        self._executor, self._run_forward_sync, tensor
                    )
                    return embs[0], ms
            finally:
                self._inflight -= 1
                INFLIGHT_QUEUE_DEPTH.set(self._inflight)

        # GPU adaptive micro-batching path
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[tuple[np.ndarray, float]] = loop.create_future()
        item = _BatchItem(tensor=tensor, future=fut, enqueued_at=time.perf_counter())
        try:
            self._queue.put_nowait(item)
        except asyncio.QueueFull as exc:
            raise ServiceOverloadedError("Inference micro-batch queue is full") from exc

        self._inflight += 1
        INFLIGHT_QUEUE_DEPTH.set(self._inflight)
        try:
            return await fut
        finally:
            self._inflight -= 1
            INFLIGHT_QUEUE_DEPTH.set(self._inflight)

    async def infer_batch_direct(self, batch_tensor: np.ndarray) -> tuple[np.ndarray, float]:
        """Direct batched vision inference used by /v1/classify/batch-urls."""
        self._touch_activity()
        loop = asyncio.get_running_loop()
        async with self._semaphore:
            return await loop.run_in_executor(
                self._executor, self._run_forward_sync, batch_tensor
            )

    async def _batch_loop(self) -> None:
        assert self._queue is not None
        loop = asyncio.get_running_loop()

        while not self._stopped:
            first = await self._queue.get()
            batch: list[_BatchItem] = [first]

            # Greedy drain: grab all already-queued items with 0ms timer wait
            while len(batch) < self.max_batch_size:
                try:
                    batch.append(self._queue.get_nowait())
                except asyncio.QueueEmpty:
                    break

            # Optional explicit coalesce wait only when max_wait_sec > 0
            if self.max_wait_sec > 0.0 and len(batch) < self.max_batch_size:
                deadline = time.perf_counter() + self.max_wait_sec
                while len(batch) < self.max_batch_size:
                    remaining = deadline - time.perf_counter()
                    if remaining <= 0:
                        break
                    try:
                        nxt = await asyncio.wait_for(self._queue.get(), timeout=remaining)
                        batch.append(nxt)
                    except asyncio.TimeoutError:
                        break

            stacked = (
                batch[0].tensor
                if len(batch) == 1
                else np.concatenate([b.tensor for b in batch], axis=0)
            )
            try:
                embs, forward_ms = await loop.run_in_executor(
                    self._executor, self._run_forward_sync, stacked
                )
                for idx, item in enumerate(batch):
                    if not item.future.done():
                        item.future.set_result((embs[idx], forward_ms))
            except Exception as exc:
                for item in batch:
                    if not item.future.done():
                        item.future.set_exception(exc)
