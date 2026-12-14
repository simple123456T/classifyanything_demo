"""CPU-only Chinese-CLIP export, INT8 calibration and same-split regression check."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import openvino as ov
from freeze_lab import LAB, gallery, images

from classifyanything.domain.background import background_stats
from classifyanything.domain.evaluation import Trial
from classifyanything.domain.math_ops import l2_normalize

FP = LAB / "cn_fp.xml"
INT = LAB / "cn_int8.xml"
MODEL = Path(".cache/chinese_clip_b16")


def export():
    import torch

    from classifyanything.infrastructure.inference.chinese_clip import ChineseClipEngine

    encoder = ChineseClipEngine(MODEL, 6)

    class Vision(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.vision = encoder.model.vision_model
            self.project = encoder.model.visual_projection

        def forward(self, x):
            return self.project(self.vision(pixel_values=x, return_dict=False)[1])

    example = torch.zeros(1, 3, 224, 224)
    net = Vision().eval()
    with torch.no_grad():
        ir = ov.convert_model(net, example_input=example, input=[1, 3, 224, 224])
        ov.save_model(ir, FP, compress_to_fp16=False)
    print("Exported", FP, flush=True)


def inputs(ref, rows):
    from transformers import ChineseCLIPImageProcessorPil

    proc = ChineseCLIPImageProcessorPil.from_pretrained(MODEL, local_files_only=True)
    for rgb in images(ref, rows, 224):
        yield proc(images=rgb, return_tensors="np", input_data_format="channels_last").pixel_values


def quantize():
    import nncf

    ref, rows, test = gallery()
    dev = sorted((r for r, t in zip(rows, test, strict=True) if not t), key=lambda r: r["sha256"])[
        :64
    ]
    calibration = list(inputs(ref, dev))
    model = ov.Core().read_model(FP)
    ir = nncf.quantize(
        model,
        nncf.Dataset(calibration),
        model_type=nncf.ModelType.TRANSFORMER,
        subset_size=len(calibration),
    )
    ov.save_model(ir, INT, compress_to_fp16=False)
    print("Quantized", INT, flush=True)


def evaluate():
    ref, rows, test = gallery()
    paths = ref["categories"]
    hashes = [r["sha256"] for r in rows]
    base = np.load(LAB / "cn.npz", allow_pickle=False)
    trial = np.load(LAB / "cn_name_diverse.npz", allow_pickle=False)
    if (
        base["hashes"].tolist() != hashes
        or trial["hashes"].tolist() != hashes
        or trial["paths"].tolist() != paths
    ):
        raise ValueError("Gallery mismatch")
    texts = trial["texts"]
    truth = np.array([[p in r["labels"] for p in paths] for r in rows])
    report = {}

    def record(name, x, ms):
        mean, std = background_stats(x[~test], texts)
        scores = 1 / (1 + np.exp(-((x @ texts.T - mean) / std - 2).clip(-40, 40)))
        metrics = Trial(paths, truth, test).evaluate(scores)
        report[name] = {
            "ms_p50_p95": np.percentile(ms, [50, 95]).tolist(),
            "cosine_mean": float((x * base["vectors"]).sum(1).mean()),
            "metrics": metrics,
        }
        print(
            name, report[name]["ms_p50_p95"], report[name]["cosine_mean"], metrics["f1"], flush=True
        )

    record("torch", base["vectors"], base["ms"])
    core = ov.Core()
    for path in (FP, INT):
        model = core.compile_model(
            path,
            "CPU",
            {"PERFORMANCE_HINT": "LATENCY", "INFERENCE_NUM_THREADS": "6", "NUM_STREAMS": "1"},
        )
        vectors = []
        ms = []
        for px in inputs(ref, rows):
            t = time.perf_counter()
            vectors.append(l2_normalize(model([px])[0][0]))
            ms.append((time.perf_counter() - t) * 1000)
        x = np.stack(vectors)
        record(path.stem, x, ms)
        np.savez(
            LAB / f"{path.stem}.npz", vectors=x, hashes=hashes, ms=ms, model_id=base["model_id"]
        )
        (LAB / "quantization.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["export", "quantize", "evaluate"])
    globals()[parser.parse_args().stage]()
