"""Unit tests for AdaptiveBatchScheduler (CPU direct bypass & GPU dynamic micro-batching)."""

from __future__ import annotations

import asyncio
import threading

import numpy as np
import pytest

from classifyanything.application.batch_scheduler import AdaptiveBatchScheduler
from classifyanything.core.exceptions import ServiceOverloadedError
from classifyanything.infrastructure.inference.mock_engine import MockVisionEngine


@pytest.mark.asyncio
async def test_scheduler_cpu_direct_bypass() -> None:
    engine = MockVisionEngine(embedding_dim=64)
    sched = AdaptiveBatchScheduler(engine, max_batch_size=1, max_concurrent_inferences=2)
    await sched.start()
    try:
        x = np.zeros((1, 3, 256, 256), dtype=np.float32)
        emb, ms = await sched.infer_single(x)
        assert emb.shape == (64,)
        assert np.isclose(np.linalg.norm(emb), 1.0, atol=1e-5)
        assert ms >= 0.0
    finally:
        await sched.stop()


@pytest.mark.asyncio
async def test_scheduler_gpu_micro_batch_concurrent() -> None:
    engine = MockVisionEngine(embedding_dim=64)
    sched = AdaptiveBatchScheduler(
        engine, max_batch_size=4, max_wait_ms=5.0, max_queue_size=16, max_concurrent_inferences=1
    )
    await sched.start()
    try:
        tensors = [np.full((1, 3, 256, 256), float(i) * 0.1, dtype=np.float32) for i in range(6)]
        results = await asyncio.gather(*(sched.infer_single(t) for t in tensors))
        assert len(results) == 6
        for emb, ms in results:
            assert emb.shape == (64,)
            assert ms >= 0.0
    finally:
        await sched.stop()


@pytest.mark.asyncio
async def test_scheduler_load_shedding_when_saturated() -> None:
    engine = MockVisionEngine(embedding_dim=64)
    sched = AdaptiveBatchScheduler(engine, max_batch_size=1, max_queue_size=1)
    sched._inflight = 1
    with pytest.raises(ServiceOverloadedError):
        await sched.infer_single(np.zeros((1, 3, 256, 256), dtype=np.float32))
    sched.close() if hasattr(sched, "close") else await sched.stop()


@pytest.mark.asyncio
async def test_scheduler_worker_thread_warmup_and_keepalive_swap() -> None:
    warmup_threads: list[str] = []
    ping_threads: list[str] = []

    class FakeCudaEngine(MockVisionEngine):
        @property
        def backend_name(self) -> str:
            return "ort-cuda-graph-fp16"

        def warmup(self, batch_sizes: list[int], image_size: int) -> float:
            warmup_threads.append(threading.current_thread().name)
            return super().warmup(batch_sizes, image_size)

        def keepalive_ping(self) -> float:
            ping_threads.append(threading.current_thread().name)
            return 2.0

    cuda_eng = FakeCudaEngine(embedding_dim=64)
    cpu_eng = MockVisionEngine(embedding_dim=64)
    sched = AdaptiveBatchScheduler(
        cuda_eng,
        max_batch_size=4,
        max_wait_ms=0.0,
        max_concurrent_inferences=1,
        gpu_keepalive_enabled=True,
        gpu_keepalive_interval_sec=0.25,
    )
    await sched.start()
    try:
        ms = await sched.warmup([1], 256)
        assert ms >= 0.0
        assert warmup_threads and warmup_threads[0].startswith("vision-infer")
        assert sched.keepalive_active is True

        await asyncio.sleep(0.35)
        assert ping_threads and ping_threads[0].startswith("vision-infer")

        # Swap to CPU engine -> keepalive turns off, batch size becomes 1
        await sched.swap_engine(
            cpu_eng,
            max_batch_size=1,
            max_wait_ms=0.0,
            max_concurrent_inferences=2,
            gpu_keepalive_enabled=False,
            warmup_batch_sizes=[1],
            image_size=256,
        )
        assert sched.keepalive_active is False
        assert sched.vision_engine is cpu_eng
        emb, _ = await sched.infer_single(np.zeros((1, 3, 256, 256), dtype=np.float32))
        assert emb.shape == (64,)
    finally:
        await sched.stop()
