"""Hardware-probing runtime factory routing CPU (OpenVINO INT8) and GPU (ORT-CUDA FP16)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from classifyanything.core.config import Settings
from classifyanything.core.logging import get_logger
from classifyanything.domain.ports import TextEnginePort, VisionEnginePort
from classifyanything.infrastructure.inference.mock_engine import (
    MockTextEngine,
    MockVisionEngine,
)
from classifyanything.infrastructure.inference.onnx_engine import (
    ONNXTextEngine,
    ONNXVisionEngine,
    _preload_cuda_dlls_if_available,
)
from classifyanything.infrastructure.inference.onnx_optimizer import ensure_static_bs1_fp16_onnx
from classifyanything.infrastructure.inference.openvino_engine import (
    OpenVINOTextEngine,
    OpenVINOVisionEngine,
)
from classifyanything.infrastructure.inference.tokenizer_adapter import FastTokenizerAdapter

logger = get_logger(__name__)


def _has_cuda_provider() -> bool:
    try:
        import onnxruntime as ort

        _preload_cuda_dlls_if_available()
        return "CUDAExecutionProvider" in ort.get_available_providers()
    except Exception:
        return False


def _has_openvino() -> bool:
    try:
        import openvino  # noqa: F401

        return True
    except Exception:
        return False


def _load_model_meta(model_dir: Path) -> dict[str, Any]:
    meta_path = model_dir / "model_meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(
            f"Missing model_meta.json in '{model_dir}'. Run scripts/export_model.py first."
        )
    with meta_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def detect_available_devices(settings: Settings) -> list[str]:
    """Return available vision inference devices on this host ('cuda', 'cpu', or 'mock')."""
    if settings.model.device.lower().strip() == "mock":
        return ["mock"]
    if settings.model.profile == "chinese_clip_b16":
        return ["cpu"]
    devices: list[str] = []
    if _has_cuda_provider():
        devices.append("cuda")
    devices.append("cpu")
    return devices


def build_vision_engine(
    settings: Settings,
    *,
    device_override: str | None = None,
    precision_override: str | None = None,
) -> VisionEnginePort:
    """Build a single VisionEngine (supports hot-switching between CUDA and CPU at runtime)."""
    device = (device_override or settings.model.device).lower().strip()
    precision = (precision_override or settings.model.precision).lower().strip()

    if device == "mock":
        logger.info("building_mock_vision_engine")
        return MockVisionEngine()

    model_dir = Path(settings.model.model_dir)
    meta = _load_model_meta(model_dir)

    if device == "auto":
        device = "cuda" if _has_cuda_provider() else "cpu"
        logger.info("auto_detected_device", resolved_device=device)

    if device == "cuda" and _has_cuda_provider():
        fp16_onnx = model_dir / "vision_encoder_fp16.onnx"
        fp32_onnx = model_dir / "vision_encoder.onnx"
        if precision in ("auto", "fp16", "int8") and fp16_onnx.exists():
            v_path, p_tag = fp16_onnx, "fp16"
        else:
            v_path, p_tag = fp32_onnx, "fp32"

        static_bs1_path: Path | None = None
        if settings.runtime.enable_cuda_graph and p_tag == "fp16":
            static_bs1_path = ensure_static_bs1_fp16_onnx(model_dir)

        return ONNXVisionEngine(
            v_path,
            meta,
            device="cuda",
            gpu_device_id=settings.runtime.gpu_device_id,
            gpu_mem_limit_mb=settings.runtime.gpu_mem_limit_mb,
            cpu_num_threads=settings.runtime.cpu_num_threads,
            precision_tag=p_tag,
            enable_cuda_graph=settings.runtime.enable_cuda_graph,
            static_bs1_path=static_bs1_path,
            image_size=settings.image.target_size,
        )

    # Pure CPU path: prefer OpenVINO INT8 -> OpenVINO FP16 -> OpenVINO FP32/ONNX -> ORT CPU
    ov_int8 = model_dir / "openvino" / "vision_int8.xml"
    ov_fp16 = model_dir / "openvino" / "vision_fp16.xml"
    ov_fp32 = model_dir / "openvino" / "vision_fp32.xml"
    v_onnx = model_dir / "vision_encoder.onnx"

    if _has_openvino():
        if precision in ("auto", "int8") and ov_int8.exists():
            v_path, p_tag = ov_int8, "int8"
        elif precision in ("auto", "fp16") and ov_fp16.exists():
            v_path, p_tag = ov_fp16, "fp16"
        elif ov_fp32.exists():
            v_path, p_tag = ov_fp32, "fp32"
        else:
            v_path, p_tag = v_onnx, "fp32"

        return OpenVINOVisionEngine(
            v_path,
            meta,
            num_threads=settings.runtime.cpu_num_threads,
            performance_hint=settings.runtime.cpu_performance_hint,
            num_streams=settings.runtime.cpu_num_streams,
            compact_multilabel=(
                settings.classification.cpu_compact_multilabel
                and settings.runtime.max_batch_size == 1
                and settings.image.target_size == 256
                and meta.get("profile_id") == "siglip2_b32_256"
                and p_tag == "int8"
            ),
            pool_size=max(2, settings.runtime.max_concurrent_inferences),
            precision_tag=p_tag,
        )

    return ONNXVisionEngine(
        v_onnx,
        meta,
        device="cpu",
        cpu_num_threads=settings.runtime.cpu_num_threads,
        precision_tag="fp32",
        enable_cuda_graph=False,
    )


def build_engines(settings: Settings) -> tuple[VisionEnginePort, TextEnginePort]:
    """Build optimal (VisionEngine, TextEngine) pair based on hardware and config."""
    device = settings.model.device.lower().strip()
    if device == "mock":
        logger.info("building_mock_engines")
        return MockVisionEngine(), MockTextEngine()

    model_dir = Path(settings.model.model_dir)
    if settings.model.profile == "chinese_clip_b16":
        from classifyanything.infrastructure.inference.chinese_clip import ChineseClipEngine

        if device not in ("cpu", "auto") or settings.image.target_size != 224:
            raise ValueError("Chinese-CLIP trial requires CPU and image size 224")
        engine = ChineseClipEngine(model_dir, settings.runtime.cpu_num_threads)
        return engine, engine
    meta = _load_model_meta(model_dir)
    tokenizer = FastTokenizerAdapter.from_model_dir(model_dir, meta)

    vision_engine = build_vision_engine(settings)

    # Text tower: default stays on CPU so 256k-vocab embeddings consume 0 MB GPU VRAM
    text_dev = settings.model.text_device.lower().strip()
    text_threads = settings.runtime.cpu_text_num_threads
    if text_threads is None:
        vision_threads = settings.runtime.cpu_num_threads
        text_threads = max(2, vision_threads // 2) if vision_threads > 0 else 0
    t_ov_fp16 = model_dir / "openvino" / "text_fp16.xml"
    t_onnx = model_dir / "text_encoder.onnx"
    if text_dev == "cpu" and _has_openvino() and t_ov_fp16.exists():
        text_engine: TextEnginePort = OpenVINOTextEngine(
            t_ov_fp16,
            tokenizer,
            meta,
            num_threads=text_threads,
        )
    else:
        text_engine = ONNXTextEngine(
            t_onnx,
            tokenizer,
            meta,
            device=text_dev,
            cpu_num_threads=text_threads,
        )

    return vision_engine, text_engine
