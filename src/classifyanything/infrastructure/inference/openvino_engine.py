"""Pure-CPU OpenVINO inference engines (INT8/FP16/FP32) with InferRequest pooling."""

from __future__ import annotations

import queue
import time
from pathlib import Path
from typing import Any

import numpy as np

from classifyanything.core.logging import get_logger
from classifyanything.domain.math_ops import l2_normalize
from classifyanything.infrastructure.inference.tokenizer_adapter import FastTokenizerAdapter

logger = get_logger(__name__)


def _compact_siglip2_model(model: Any) -> Any:
    """Build a second 6x6 patch graph for the exported SigLIP2 B/32 INT8 model."""
    import cv2
    import openvino as ov

    compact = model.clone()
    patterns = {
        (0, 64, 12, 64): (0, 36, 12, 64),
        (0, 64, 768): (0, 36, 768),
        (64, -1, 64): (36, -1, 64),
        (64, 0, 2, 768): (36, 0, 2, 768),
    }
    positions_found = 0
    for op in compact.get_ordered_ops():
        if op.get_type_name() != "Constant":
            continue
        shape = tuple(op.shape)
        if shape == (1, 64, 768):
            # The two high-norm edge positions carry distinct learned features.
            # Interpolate the smooth field separately to avoid diluting them.
            field = op.data.reshape(8, 8, 768).astype(np.float32)
            edges = field[1, [0, -1]].copy()
            field[1, [0, -1]] = field[2, [0, -1]]
            blocks = [cv2.resize(block, (6, 6), interpolation=cv2.INTER_CUBIC)
                      for block in np.split(field, 6, axis=-1)]
            resized = np.concatenate(blocks, axis=-1)
            resized[1, [0, -1]] = edges
            value = resized.reshape(1, 36, 768).astype(op.data.dtype)
            positions_found += 1
        elif op.get_element_type() == ov.Type.i64 and shape in ((3,), (4,)):
            pattern = patterns.get(tuple(op.data.tolist()))
            if pattern is None:
                continue
            value = np.asarray(pattern, dtype=np.int64)
        else:
            continue
        op.output(0).replace(ov.opset13.constant(value).output(0))
    if positions_found != 1:
        raise ValueError("Unsupported SigLIP2 position embedding layout")
    compact.get_parameters()[0].set_partial_shape(ov.PartialShape([-1, 3, 192, 192]))
    compact.validate_nodes_and_infer_types()
    return compact


class OpenVINOVisionEngine:
    """Thread-safe OpenVINO vision encoder optimized for <=50ms pure CPU SLA."""

    def __init__(
        self,
        model_path: Path,
        meta: dict[str, Any],
        *,
        num_threads: int = 8,
        performance_hint: str = "LATENCY",
        num_streams: int = 1,
        pool_size: int = 2,
        precision_tag: str = "int8",
        compact_multilabel: bool = False,
    ) -> None:
        import openvino as ov

        self._core = ov.Core()
        self._model_id = str(meta.get("model_id", "siglip2-base-patch32-256"))
        self._embedding_dim = int(meta.get("embedding_dim", 768))
        self._logit_scale = float(meta.get("logit_scale", 4.605))
        self._logit_bias = float(meta.get("logit_bias", -10.0))
        self._scoring_mode = str(meta.get("scoring_mode", "sigmoid"))
        self._backend_name = f"openvino-{precision_tag}-cpu"
        self._ready = False

        ov_config: dict[str, Any] = {
            "PERFORMANCE_HINT": performance_hint,
        }
        if num_threads > 0:
            ov_config["INFERENCE_NUM_THREADS"] = str(num_threads)
        if num_streams > 0:
            ov_config["NUM_STREAMS"] = str(num_streams)

        logger.info(
            "loading_openvino_vision_model",
            path=str(model_path),
            config=ov_config,
        )
        t0 = time.perf_counter()
        model = self._core.read_model(str(model_path))
        self.compact_size = 0
        self._compact_pool: queue.LifoQueue[Any] = queue.LifoQueue(maxsize=max(1, pool_size))
        if compact_multilabel:
            try:
                compact = self._core.compile_model(_compact_siglip2_model(model), "CPU", ov_config)
                for _ in range(max(1, pool_size)):
                    self._compact_pool.put(compact.create_infer_request())
                self.compact_size = 192
            except (RuntimeError, ValueError) as exc:
                logger.warning("compact_vision_unavailable", reason=str(exc))
        self._compiled = self._core.compile_model(model, "CPU", ov_config)

        self._pool: queue.LifoQueue[Any] = queue.LifoQueue(maxsize=max(1, pool_size))
        for _ in range(max(1, pool_size)):
            self._pool.put(self._compiled.create_infer_request())

        load_ms = (time.perf_counter() - t0) * 1000.0
        logger.info("openvino_vision_loaded", backend=self._backend_name, load_ms=round(load_ms, 1))

    @property
    def backend_name(self) -> str:
        return self._backend_name

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def embedding_dim(self) -> int:
        return self._embedding_dim

    @property
    def logit_scale(self) -> float:
        return self._logit_scale

    @property
    def logit_bias(self) -> float:
        return self._logit_bias

    @property
    def scoring_mode(self) -> str:
        return self._scoring_mode

    @property
    def is_ready(self) -> bool:
        return self._ready

    def encode_images(self, batch_tensor: np.ndarray) -> np.ndarray:
        pool = self._compact_pool if batch_tensor.shape[-1] == self.compact_size else self._pool
        req = pool.get()
        try:
            tensor = np.ascontiguousarray(batch_tensor, dtype=np.float32)
            result = req.infer([tensor], share_inputs=True)
            return l2_normalize(np.asarray(result[0], dtype=np.float32))
        finally:
            pool.put(req)

    def warmup(self, batch_sizes: list[int], image_size: int) -> float:
        t0 = time.perf_counter()
        for bs in batch_sizes:
            dummy = np.zeros((bs, 3, image_size, image_size), dtype=np.float32)
            _ = self.encode_images(dummy)
        if self.compact_size:
            self.encode_images(np.zeros((1, 3, self.compact_size, self.compact_size), dtype=np.float32))
        self._ready = True
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        logger.info("openvino_vision_warmed_up", batch_sizes=batch_sizes, warmup_ms=round(elapsed_ms, 1))
        return elapsed_ms

    def close(self) -> None:
        self._ready = False


class OpenVINOTextEngine:
    """OpenVINO CPU text encoder for control-plane taxonomy compilation and ad-hoc labels."""

    def __init__(
        self,
        model_path: Path,
        tokenizer: FastTokenizerAdapter,
        meta: dict[str, Any],
        *,
        num_threads: int = 4,
    ) -> None:
        import openvino as ov

        self._core = ov.Core()
        self._tokenizer = tokenizer
        self._embedding_dim = int(meta.get("embedding_dim", 768))
        self._backend_name = "openvino-text-cpu"

        ov_config: dict[str, Any] = {"PERFORMANCE_HINT": "LATENCY"}
        if num_threads > 0:
            ov_config["INFERENCE_NUM_THREADS"] = str(num_threads)

        model = self._core.read_model(str(model_path))
        self._compiled = self._core.compile_model(model, "CPU", ov_config)
        self._input_names = [inp.get_any_name() for inp in self._compiled.inputs]
        self._output_port = self._compiled.output(0)
        self._pool: queue.LifoQueue[Any] = queue.LifoQueue(maxsize=2)
        for _ in range(2):
            self._pool.put(self._compiled.create_infer_request())

    @property
    def backend_name(self) -> str:
        return self._backend_name

    @property
    def embedding_dim(self) -> int:
        return self._embedding_dim

    def encode_texts(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, self._embedding_dim), dtype=np.float32)
        input_ids, attention_mask = self._tokenizer.encode_batch(texts)

        # Process in micro-chunks of 32 to bound peak CPU RAM during large taxonomy registration
        outputs: list[np.ndarray] = []
        chunk_size = 32
        req = self._pool.get()
        try:
            for start in range(0, len(texts), chunk_size):
                end = start + chunk_size
                feed: dict[str, np.ndarray] = {self._input_names[0]: input_ids[start:end]}
                if len(self._input_names) > 1 and "attention_mask" in self._input_names[1]:
                    feed[self._input_names[1]] = attention_mask[start:end]
                res = req.infer(feed)
                outputs.append(np.asarray(res[self._output_port], dtype=np.float32))
        finally:
            self._pool.put(req)

        return l2_normalize(np.vstack(outputs))

    def close(self) -> None:
        return None
