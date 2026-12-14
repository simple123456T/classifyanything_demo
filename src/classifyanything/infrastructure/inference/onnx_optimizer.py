"""Offline/on-demand ONNX graph optimization for zero-CPU-fallback CUDA Graph inference.

Fixes dynamic batch=1, runs ORT constant folding to eliminate dynamic Shape/Gather/Unsqueeze/Concat
subgraphs (reducing 1416 raw nodes / 201 CPU fallback nodes down to ~539 pure-GPU nodes), and
converts cleanly to FP16 so ONNX Runtime can capture the entire Vision Encoder into a single
CUDA Graph launch (<2ms on RTX 4060 Ti).
"""

from __future__ import annotations

import os
import tempfile
import time
from pathlib import Path

from classifyanything.core.logging import get_logger

logger = get_logger(__name__)

STATIC_BS1_FP16_FILENAME = "vision_encoder_static_bs1_fp16.onnx"


def build_static_bs1_fp16_onnx(
    fp32_onnx_path: Path,
    out_path: Path,
) -> Path:
    """Fold dynamic batch=1 shape subgraphs and convert to pure FP16 ONNX for CUDA Graph."""
    import onnx
    import onnxruntime as ort
    from onnxruntime.tools.onnx_model_utils import make_dim_param_fixed
    from onnxruntime.transformers.float16 import convert_float_to_float16

    t0 = time.perf_counter()
    model = onnx.load(str(fp32_onnx_path))
    inp0 = model.graph.input[0]
    dim0 = inp0.type.tensor_type.shape.dim[0]
    if dim0.dim_param:
        make_dim_param_fixed(model.graph, dim0.dim_param, 1)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=str(out_path.parent)) as tmp_dir:
        tmp_root = Path(tmp_dir)
        fixed_path = tmp_root / "fixed_bs1.onnx"
        folded_path = tmp_root / "folded_bs1.onnx"
        fp16_tmp_path = tmp_root / "folded_bs1_fp16.onnx"

        onnx.save(model, str(fixed_path))

        # Constant-fold static shape ops on CPU EP without hardware-specific NCHWc rewrites
        fold_opts = ort.SessionOptions()
        fold_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        fold_opts.optimized_model_filepath = str(folded_path)
        _ = ort.InferenceSession(
            str(fixed_path),
            sess_options=fold_opts,
            providers=["CPUExecutionProvider"],
        )

        folded_model = onnx.load(str(folded_path))
        folded_nodes = len(folded_model.graph.node)

        # Convert folded graph to pure FP16 (ORT CUDA LayerNorm & Softmax accumulate in FP32)
        fp16_model = convert_float_to_float16(
            folded_model,
            keep_io_types=False,
            op_block_list=[],
        )
        onnx.save(fp16_model, str(fp16_tmp_path))
        os.replace(fp16_tmp_path, out_path)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    logger.info(
        "built_static_bs1_fp16_onnx",
        source=str(fp32_onnx_path),
        output=str(out_path),
        folded_nodes=folded_nodes,
        size_mb=round(out_path.stat().st_size / 1e6, 2),
        build_ms=round(elapsed_ms, 1),
    )
    return out_path


def ensure_static_bs1_fp16_onnx(model_dir: Path) -> Path | None:
    """Return path to static bs=1 FP16 ONNX, building it once from vision_encoder.onnx if missing."""
    target = model_dir / STATIC_BS1_FP16_FILENAME
    if target.is_file():
        return target

    fp32_src = model_dir / "vision_encoder.onnx"
    if not fp32_src.is_file():
        return None

    try:
        return build_static_bs1_fp16_onnx(fp32_src, target)
    except Exception as exc:
        logger.warning(
            "static_bs1_fp16_build_skipped",
            model_dir=str(model_dir),
            reason=str(exc),
        )
        return None
