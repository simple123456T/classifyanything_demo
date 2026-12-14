"""Frozen, content-verified gallery split shared by all offline model adapters."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import httpx
import numpy as np

from classifyanything.infrastructure.image.fast_decoder import UniversalImageDecoder

LAB = Path(".cache/lab")
GALLERY = Path("data/gallery_review_20261213")


def gallery():
    ref = json.loads((GALLERY / "reference.json").read_text("utf8"))
    compare = json.loads((GALLERY / "comparison.json").read_text("utf8"))
    rows = [r for r in ref["items"] if r["labels"] is not None]
    test = {r["sha256"]: r["labels"] for r in compare["items"]}
    hashes = [r["sha256"] for r in rows]
    if (
        len(set(hashes)) != len(rows)
        or len(test) != len(compare["items"])
        or not test.keys() <= set(hashes)
    ):
        raise ValueError("Frozen evaluation rows must be unique and present in the reference set")
    if any(test.get(r["sha256"], r["labels"]) != r["labels"] for r in rows):
        raise ValueError("Conflicting annotations")
    return ref, rows, np.array([h in test for h in hashes])


def images(ref, rows, size):
    decoder = UniversalImageDecoder(target_size=size)
    with httpx.Client(timeout=40, trust_env=False) as client:
        result = (
            client.post(
                "http://127.0.0.1:8901/evaluation-api/gallery",
                headers={"X-ClassifyAnything-Evaluation": "1"},
                json={"gallery_id": ref["gallery_id"]},
            )
            .raise_for_status()
            .json()
        )
        urls = {i["path"]: i["url"] for i in result["images"]}
        for row in rows:
            data = client.get(urls[row["path"]]).raise_for_status().content
            if hashlib.sha256(data).hexdigest() != row["sha256"]:
                raise ValueError(f"Content changed for item {row['id']}")
            yield decoder.decode(data)[0]


def encode(engine, preprocess, size, dest):
    ref, rows, _ = gallery()
    vectors = []
    ms = []
    for i, rgb in enumerate(images(ref, rows, size)):
        vector = preprocess(rgb)
        start = time.perf_counter()
        vectors.append(engine.encode_images(vector)[0].copy())
        ms.append((time.perf_counter() - start) * 1000)
        if i % 100 == 0:
            print(engine.model_id, i, flush=True)
    np.savez(
        dest, model_id=engine.model_id, hashes=[r["sha256"] for r in rows], vectors=vectors, ms=ms
    )
    print("vision median / p95", np.percentile(ms, [50, 95]), flush=True)


if __name__ == "__main__":
    from classifyanything.infrastructure.image.preprocessor import ImagePreprocessor
    from classifyanything.infrastructure.inference.chinese_clip import ChineseClipEngine
    from classifyanything.infrastructure.inference.openvino_engine import OpenVINOVisionEngine

    LAB.mkdir(exist_ok=True, parents=True)
    folder = Path("models/siglip2_b32_256")
    meta = json.loads((folder / "model_meta.json").read_text("utf8"))
    if not (LAB / "sig.npz").exists():
        sig = OpenVINOVisionEngine(
            folder / "openvino/vision_int8.xml", meta, num_threads=6, compact_multilabel=True
        )
        encode(sig, ImagePreprocessor(target_size=192).preprocess, 192, LAB / "sig.npz")
        del sig
    if not (LAB / "cn.npz").exists():
        cn = ChineseClipEngine(Path(".cache/chinese_clip_b16"), 6)
        encode(cn, cn.preprocess, 224, LAB / "cn.npz")
