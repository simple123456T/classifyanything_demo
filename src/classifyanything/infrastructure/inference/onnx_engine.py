"""ONNX Runtime inference engines for consumer GPU (<= RTX 4060 Ti 16GB, FP16) & CPU fallback."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

from classifyanything.core.logging import get_logger
from classifyanything.domain.math_ops import l2_normalize
from classifyanything.infrastructure.inference.tokenizer_adapter import FastTokenizerAdapter

logger = get_logger(__name__)


def _preload_cuda_dlls_if_available() -> None:
    """Enable wheel-bundled CUDA 12 / cuDNN 9 DLLs on Windows without system CUDA Toolkit."""
    import os
    import sys

    try:
        # Register nvidia/*/bin inside active venv on Windows before loading ORT CUDA provider
        if sys.platform == "win32":
            site_nvidia = Path(sys.prefix) / "Lib" / "site-packages" / "nvidia"
            if site_nvidia.is_dir():
                for bin_dir in site_nvidia.glob("*/bin"):
                    if bin_dir.is_dir():
                        os.add_dll_directory(str(bin_dir))
                        os.environ["PATH"] = str(bin_dir) + os.pathsep + os.environ.get("PATH", "")

        import onnxruntime as ort

        if hasattr(ort, "preload_dlls"):
            ort.preload_dlls(cuda=True, cudnn=True)
    except Exception as exc:
        logger.debug("ort_preload_dlls_skipped", reason=str(exc))


class ONNXVisionEngine:
    """ONNX Runtime vision encoder supporting CUDA Graph FP16 (<=4060 Ti) and CPU fallback."""

    def __init__(
        self,
        model_path: Path,
        meta: dict[str, Any],
        *,
        device: str = "cuda",
        gpu_device_id: int = 0,
        gpu_mem_limit_mb: int = 3072,
        cpu_num_threads: int = 8,
        precision_tag: str = "fp16",
        enable_cuda_graph: bool = True,
        static_bs1_path: Path | None = None,
        image_size: int | None = None,
    ) -> None:
        import onnxruntime as ort

        if device == "cuda":
            _preload_cuda_dlls_if_available()

        self._ort = ort
        self._model_id = str(meta.get("model_id", "siglip2-base-patch32-256"))
        self._embedding_dim = int(meta.get("embedding_dim", 768))
        self._image_size = int(image_size or meta.get("image_size", 256))
        self._logit_scale = float(meta.get("logit_scale", 4.605))
        self._logit_bias = float(meta.get("logit_bias", -10.0))
        self._scoring_mode = str(meta.get("scoring_mode", "sigmoid"))
        self._gpu_device_id = gpu_device_id
        self._ready = False
        self._graph_lock = threading.Lock()

        # Optional static batch=1 CUDA Graph + pre-allocated IOBinding fast path
        self._static_session: Any = None
        self._static_io_binding: Any = None
        self._static_x_gpu: Any = None
        self._static_y_gpu: Any = None
        self._static_expects_fp16 = True
        self._cuda_graph_active = False

        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if cpu_num_threads > 0:
            sess_opts.intra_op_num_threads = cpu_num_threads
        sess_opts.inter_op_num_threads = 1
        sess_opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

        providers: list[Any] = []
        avail = ort.get_available_providers()
        cuda_requested = device == "cuda" and "CUDAExecutionProvider" in avail
        if cuda_requested:
            providers.append(
                (
                    "CUDAExecutionProvider",
                    {
                        "device_id": gpu_device_id,
                        "arena_extend_strategy": "kSameAsRequested",
                        "gpu_mem_limit": gpu_mem_limit_mb * 1024 * 1024,
                        "cudnn_conv_algo_search": "HEURISTIC",
                        "do_copy_in_default_stream": True,
                    },
                )
            )
        providers.append("CPUExecutionProvider")

        t0 = time.perf_counter()
        self._session = ort.InferenceSession(
            str(model_path), sess_options=sess_opts, providers=providers
        )
        active_providers = self._session.get_providers()
        cuda_active = "CUDAExecutionProvider" in active_providers

        self._input_name = self._session.get_inputs()[0].name
        self._input_type = self._session.get_inputs()[0].type
        self._output_name = self._session.get_outputs()[0].name
        self._expects_fp16 = "float16" in self._input_type

        # Build static bs=1 CUDA Graph + IOBinding fast path when available
        if (
            cuda_active
            and enable_cuda_graph
            and static_bs1_path is not None
            and static_bs1_path.is_file()
        ):
            try:
                self._init_cuda_graph_static_session(
                    static_bs1_path,
                    gpu_device_id=gpu_device_id,
                    gpu_mem_limit_mb=gpu_mem_limit_mb,
                )
            except Exception as exc:
                logger.warning(
                    "onnx_cuda_graph_init_failed_fallback_dynamic",
                    path=str(static_bs1_path),
                    reason=str(exc),
                )
                self._cleanup_static_graph()

        if cuda_active:
            self._backend_name = (
                f"ort-cuda-graph-{precision_tag}"
                if self._cuda_graph_active
                else f"ort-cuda-{precision_tag}"
            )
        else:
            self._backend_name = f"ort-cpu-{precision_tag}"

        load_ms = (time.perf_counter() - t0) * 1000.0
        logger.info(
            "onnx_vision_loaded",
            path=str(model_path),
            static_bs1_path=str(static_bs1_path) if self._cuda_graph_active else None,
            backend=self._backend_name,
            providers=active_providers,
            expects_fp16=self._expects_fp16,
            cuda_graph=self._cuda_graph_active,
            load_ms=round(load_ms, 1),
        )

    def _init_cuda_graph_static_session(
        self,
        static_path: Path,
        *,
        gpu_device_id: int,
        gpu_mem_limit_mb: int,
    ) -> None:
        ort = self._ort
        g_opts = ort.SessionOptions()
        g_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        g_opts.inter_op_num_threads = 1
        g_opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

        cuda_graph_providers: list[Any] = [
            (
                "CUDAExecutionProvider",
                {
                    "device_id": gpu_device_id,
                    "arena_extend_strategy": "kSameAsRequested",
                    "gpu_mem_limit": gpu_mem_limit_mb * 1024 * 1024,
                    "cudnn_conv_algo_search": "HEURISTIC",
                    "do_copy_in_default_stream": True,
                    "enable_cuda_graph": True,
                },
            ),
            "CPUExecutionProvider",
        ]
        sess = ort.InferenceSession(
            str(static_path), sess_options=g_opts, providers=cuda_graph_providers
        )
        if "CUDAExecutionProvider" not in sess.get_providers():
            return

        in_meta = sess.get_inputs()[0]
        out_meta = sess.get_outputs()[0]
        expects_fp16 = "float16" in in_meta.type
        out_fp16 = "float16" in out_meta.type
        in_dtype = np.float16 if expects_fp16 else np.float32
        out_dtype = np.float16 if out_fp16 else np.float32

        dummy_in = np.zeros((1, 3, self._image_size, self._image_size), dtype=in_dtype)
        x_gpu = ort.OrtValue.ortvalue_from_numpy(dummy_in, "cuda", gpu_device_id)
        y_gpu = ort.OrtValue.ortvalue_from_shape_and_type(
            [1, self._embedding_dim], out_dtype, "cuda", gpu_device_id
        )
        io_binding = sess.io_binding()
        io_binding.bind_ortvalue_input(in_meta.name, x_gpu)
        io_binding.bind_ortvalue_output(out_meta.name, y_gpu)

        self._static_session = sess
        self._static_io_binding = io_binding
        self._static_x_gpu = x_gpu
        self._static_y_gpu = y_gpu
        self._static_expects_fp16 = expects_fp16
        self._cuda_graph_active = True

    def _cleanup_static_graph(self) -> None:
        self._static_io_binding = None
        self._static_x_gpu = None
        self._static_y_gpu = None
        self._static_session = None
        self._cuda_graph_active = False

    @property
    def backend_name(self) -> str:
        return self._backend_name

    @property
    def cuda_graph_active(self) -> bool:
        return self._cuda_graph_active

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
        if (
            self._cuda_graph_active
            and batch_tensor.shape[0] == 1
            and batch_tensor.shape[2] == self._image_size
            and batch_tensor.shape[3] == self._image_size
        ):
            in_dtype = np.float16 if self._static_expects_fp16 else np.float32
            inp = np.ascontiguousarray(batch_tensor, dtype=in_dtype)
            with self._graph_lock:
                self._static_x_gpu.update_inplace(inp)
                self._static_session.run_with_iobinding(self._static_io_binding)
                out = self._static_y_gpu.numpy()
            return l2_normalize(np.asarray(out, dtype=np.float32))

        dtype = np.float16 if self._expects_fp16 else np.float32
        inp = np.ascontiguousarray(batch_tensor, dtype=dtype)
        with self._graph_lock:
            out = self._session.run([self._output_name], {self._input_name: inp})[0]
        return l2_normalize(np.asarray(out, dtype=np.float32))

    def keepalive_ping(self) -> float:
        """Zero-copy GPU replay keeping CUDA P-state out of WDDM P8 deep sleep; returns ms."""
        if not self._ready:
            return 0.0
        t0 = time.perf_counter()
        if self._cuda_graph_active:
            with self._graph_lock:
                self._static_session.run_with_iobinding(self._static_io_binding)
                _ = self._static_y_gpu.numpy()
            return (time.perf_counter() - t0) * 1000.0
        if self._backend_name.startswith("ort-cuda"):
            dummy = np.zeros(
                (1, 3, self._image_size, self._image_size),
                dtype=np.float16 if self._expects_fp16 else np.float32,
            )
            with self._graph_lock:
                self._session.run([self._output_name], {self._input_name: dummy})
            return (time.perf_counter() - t0) * 1000.0
        return 0.0

    def warmup(self, batch_sizes: list[int], image_size: int) -> float:
        t0 = time.perf_counter()
        # Run multiple bs=1 passes first so CUDA Graph captures cleanly on the calling worker thread
        # and brings GPU clocks up to active P-state before serving live requests.
        if self._cuda_graph_active:
            dummy1 = np.zeros((1, 3, image_size, image_size), dtype=np.float32)
            for _ in range(5):
                _ = self.encode_images(dummy1)
        for bs in batch_sizes:
            if bs == 1 and self._cuda_graph_active:
                continue
            dummy = np.zeros((bs, 3, image_size, image_size), dtype=np.float32)
            _ = self.encode_images(dummy)
        self._ready = True
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        logger.info(
            "onnx_vision_warmed_up",
            backend=self._backend_name,
            batch_sizes=batch_sizes,
            cuda_graph=self._cuda_graph_active,
            warmup_ms=round(elapsed_ms, 1),
        )
        return elapsed_ms

    def close(self) -> None:
        self._ready = False
        with self._graph_lock:
            self._cleanup_static_graph()


class ONNXTextEngine:
    """ONNX Runtime CPU/CUDA text encoder."""

    def __init__(
        self,
        model_path: Path,
        tokenizer: FastTokenizerAdapter,
        meta: dict[str, Any],
        *,
        device: str = "cpu",
        cpu_num_threads: int = 4,
    ) -> None:
        import onnxruntime as ort

        if device == "cuda":
            _preload_cuda_dlls_if_available()

        self._tokenizer = tokenizer
        self._embedding_dim = int(meta.get("embedding_dim", 768))

        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if cpu_num_threads > 0:
            sess_opts.intra_op_num_threads = cpu_num_threads
        sess_opts.inter_op_num_threads = 1

        providers: list[str] = ["CPUExecutionProvider"]
        if device == "cuda" and "CUDAExecutionProvider" in ort.get_available_providers():
            providers.insert(0, "CUDAExecutionProvider")

        self._session = ort.InferenceSession(
            str(model_path), sess_options=sess_opts, providers=providers
        )
        self._input_names = [inp.name for inp in self._session.get_inputs()]
        self._output_name = self._session.get_outputs()[0].name
        self._backend_name = (
            "ort-text-cuda"
            if "CUDAExecutionProvider" in self._session.get_providers()
            else "ort-text-cpu"
        )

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
        outputs: list[np.ndarray] = []
        chunk_size = 32
        for start in range(0, len(texts), chunk_size):
            end = start + chunk_size
            feed: dict[str, np.ndarray] = {self._input_names[0]: input_ids[start:end]}
            if len(self._input_names) > 1 and "attention_mask" in self._input_names[1]:
                feed[self._input_names[1]] = attention_mask[start:end]
            out = self._session.run([self._output_name], feed)[0]
            outputs.append(np.asarray(out, dtype=np.float32))
        return l2_normalize(np.vstack(outputs))

    def close(self) -> None:
        return None
