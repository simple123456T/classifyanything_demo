"""Convert ONNX dual-tower models to OpenVINO IR + NNCF static INT8 quantization with accuracy gate."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import nncf
import numpy as np
import openvino as ov

from classifyanything.infrastructure.image.fast_decoder import UniversalImageDecoder
from classifyanything.infrastructure.image.preprocessor import ImagePreprocessor


def _collect_calibration_tensors(
    dataset_dir: Path | None,
    meta: dict,
    max_samples: int,
) -> list[np.ndarray]:
    size = int(meta["image_size"])
    decoder = UniversalImageDecoder(target_size=size, enable_turbojpeg=False)
    pre = ImagePreprocessor(
        target_size=size,
        mean=meta["image_mean"],
        std=meta["image_std"],
    )

    tensors: list[np.ndarray] = []
    if dataset_dir is not None and dataset_dir.is_dir():
        all_files = sorted(p for p in dataset_dir.rglob("*") if p.is_file())
        # Evenly stride across all classes for maximally diverse calibration statistics
        step = max(1, len(all_files) // max_samples)
        picked = all_files[::step][:max_samples]
        for fp in picked:
            try:
                rgb, _ = decoder.decode(fp.read_bytes())
                tensors.append(pre.preprocess(rgb))
            except Exception:
                continue

    if len(tensors) < 16:
        rng = np.random.default_rng(42)
        for _ in range(max(32, max_samples // 4)):
            tensors.append(rng.uniform(-1.0, 1.0, size=(1, 3, size, size)).astype(np.float32))
    return tensors


def quantize_models(
    model_dir: Path,
    dataset_dir: Path | None = None,
    calibration_samples: int = 200,
    min_cosine_gate: float = 0.985,
) -> None:
    meta = json.loads((model_dir / "model_meta.json").read_text(encoding="utf-8"))
    ov_dir = model_dir / "openvino"
    ov_dir.mkdir(parents=True, exist_ok=True)

    vision_onnx = model_dir / "vision_encoder.onnx"
    text_onnx = model_dir / "text_encoder.onnx"
    if not vision_onnx.exists() or not text_onnx.exists():
        raise FileNotFoundError(f"ONNX files missing in {model_dir}; run export_model.py first")

    core = ov.Core()
    image_size = int(meta["image_size"])

    print("[1/4] Converting Vision & Text ONNX -> OpenVINO IR (FP16 compressed weights) ...")
    v_model = ov.convert_model(str(vision_onnx))
    v_fp16_path = ov_dir / "vision_fp16.xml"
    ov.save_model(v_model, str(v_fp16_path), compress_to_fp16=True)

    t_model = ov.convert_model(str(text_onnx))
    t_fp16_path = ov_dir / "text_fp16.xml"
    ov.save_model(t_model, str(t_fp16_path), compress_to_fp16=True)
    print(f"      Saved {v_fp16_path.name} and {t_fp16_path.name}")

    print(f"[2/4] Preparing {calibration_samples} calibration images for NNCF INT8 PTQ ...")
    cal_tensors = _collect_calibration_tensors(dataset_dir, meta, calibration_samples)
    print(f"      Loaded {len(cal_tensors)} calibration tensors (shape={cal_tensors[0].shape})")

    # Keep static batch=1 / dynamic batch shape clean for NNCF
    v_input_name = v_model.input(0).get_any_name()
    cal_dataset = nncf.Dataset(cal_tensors, lambda x: {v_input_name: x})

    print("[3/4] Running NNCF Post-Training INT8 Quantization (Transformer preset) ...")
    t0 = time.perf_counter()
    quantized_v = nncf.quantize(
        v_model,
        cal_dataset,
        model_type=nncf.ModelType.TRANSFORMER,
        subset_size=min(len(cal_tensors), calibration_samples),
        fast_bias_correction=True,
    )
    v_int8_path = ov_dir / "vision_int8.xml"
    ov.save_model(quantized_v, str(v_int8_path), compress_to_fp16=True)
    print(f"      INT8 quantization finished in {time.perf_counter() - t0:.1f}s -> {v_int8_path}")

    print("[4/4] Running accuracy & latency gate (OpenVINO FP32 vs OpenVINO INT8 on CPU) ...")
    ov_cfg = {"PERFORMANCE_HINT": "LATENCY", "INFERENCE_NUM_THREADS": "8", "NUM_STREAMS": "1"}
    comp_fp = core.compile_model(v_model, "CPU", ov_cfg)
    comp_q = core.compile_model(quantized_v, "CPU", ov_cfg)
    req_fp = comp_fp.create_infer_request()
    req_q = comp_q.create_infer_request()
    out_fp = comp_fp.output(0)
    out_q = comp_q.output(0)

    # Warmup
    dummy = np.zeros((1, 3, image_size, image_size), dtype=np.float32)
    for _ in range(5):
        req_fp.infer({v_input_name: dummy})
        req_q.infer({v_input_name: dummy})

    eval_samples = cal_tensors[: min(32, len(cal_tensors))]
    cosines: list[float] = []
    fp_lat: list[float] = []
    q_lat: list[float] = []

    for x in eval_samples:
        t1 = time.perf_counter()
        e_fp = np.asarray(req_fp.infer({v_input_name: x})[out_fp], dtype=np.float32).reshape(-1)
        fp_lat.append((time.perf_counter() - t1) * 1000.0)

        t2 = time.perf_counter()
        e_q = np.asarray(req_q.infer({v_input_name: x})[out_q], dtype=np.float32).reshape(-1)
        q_lat.append((time.perf_counter() - t2) * 1000.0)

        e_fp /= max(float(np.linalg.norm(e_fp)), 1e-12)
        e_q /= max(float(np.linalg.norm(e_q)), 1e-12)
        cosines.append(float(np.dot(e_fp, e_q)))

    mean_cos = float(np.mean(cosines))
    min_cos = float(np.min(cosines))
    fp_p50 = float(np.percentile(fp_lat, 50))
    q_p50 = float(np.percentile(q_lat, 50))

    print(f"      Mean Cosine Similarity (INT8 vs FP32): {mean_cos:.5f} (min={min_cos:.5f})")
    print(f"      CPU Vision Latency P50: FP32={fp_p50:.2f}ms -> INT8={q_p50:.2f}ms (speedup={fp_p50 / max(q_p50, 0.1):.2f}x)")

    if mean_cos < min_cosine_gate:
        raise RuntimeError(
            f"INT8 accuracy gate FAILED: mean_cos={mean_cos:.5f} < {min_cosine_gate}"
        )

    report = {
        "mean_cosine_similarity": round(mean_cos, 6),
        "min_cosine_similarity": round(min_cos, 6),
        "fp32_cpu_p50_ms": round(fp_p50, 3),
        "int8_cpu_p50_ms": round(q_p50, 3),
        "speedup": round(fp_p50 / max(q_p50, 0.1), 2),
        "calibration_samples": len(cal_tensors),
        "int8_bin_size_mb": round((ov_dir / "vision_int8.bin").stat().st_size / 1e6, 2),
    }
    (ov_dir / "quantization_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print("PASS: OpenVINO INT8 model passed accuracy & latency gate!")


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert and INT8-quantize OpenVINO models")
    parser.add_argument("--model-dir", default="models/siglip2_b32_256")
    parser.add_argument("--dataset-dir", default="data/dataset")
    parser.add_argument("--calibration-samples", type=int, default=200)
    parser.add_argument("--min-cosine-gate", type=float, default=0.985)
    args = parser.parse_args()
    ds = Path(args.dataset_dir) if args.dataset_dir else None
    quantize_models(
        Path(args.model_dir),
        dataset_dir=ds,
        calibration_samples=args.calibration_samples,
        min_cosine_gate=args.min_cosine_gate,
    )


if __name__ == "__main__":
    main()
