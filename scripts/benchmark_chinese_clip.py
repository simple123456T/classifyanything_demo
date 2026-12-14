"""Replay the six-root folder experiment and create a label-free Chinese-CLIP bank."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from classifyanything.domain.background import background_stats
from classifyanything.domain.math_ops import l2_normalize
from classifyanything.infrastructure.image.fast_decoder import UniversalImageDecoder
from classifyanything.infrastructure.inference.chinese_clip import ChineseClipEngine
from classifyanything.infrastructure.inference.openvino_engine import OpenVINOTextEngine
from classifyanything.infrastructure.inference.tokenizer_adapter import FastTokenizerAdapter

FOLDER = Path(".cache/chinese_clip_b16")


def encode_names(engine, labels):
    words = labels + [s.split(" / ")[-1] for s in labels]
    vectors = engine.encode_texts(
        [
            p.format(w)
            for w in words
            for p in ["{}", "一张关于{}的图片", "画面中的主要内容是{}", "这是一张{}的照片"]
        ]
    )
    v = l2_normalize(vectors.reshape(len(words), 4, -1).mean(1))
    return l2_normalize(v[: len(labels)] + v[len(labels) :])


def encode_chinese(labels, hashes):
    engine = ChineseClipEngine(FOLDER, 6)
    files = {
        hashlib.sha256(p.read_bytes()).hexdigest(): p
        for p in Path("data/dataset").glob("*/*/*")
        if p.is_file() and p.parts[-3] in labels
    }
    decode = UniversalImageDecoder(target_size=224)
    x = []
    ms = []
    for i, h in enumerate(hashes):
        rgb, _ = decode.decode(files[h].read_bytes())
        pixels = engine.preprocess(rgb)
        start = time.perf_counter()
        x.append(engine.encode_images(pixels)[0])
        ms.append((time.perf_counter() - start) * 1000)
        if i % 100 == 0:
            print(i, len(hashes), flush=True)
    np.savez(
        FOLDER / "bench.npz",
        x=x,
        hashes=hashes,
        labels=labels,
        t=encode_names(engine, labels),
        ms=ms,
    )


def evaluate(name, x, texts, labels, truth, reference):
    leaves = np.array([i for i, l in enumerate(labels) if " / " in l])
    parent = np.array([labels.index(l.split(" / ")[0]) for l in labels])
    roots = np.unique(parent)
    scores = x @ texts.T
    top = leaves[scores[:, leaves].argmax(axis=1)]
    print(name, "Top-1 root, leaf", (parent[top] == parent[truth]).mean(), (top == truth).mean())
    mean, std = background_stats(x[reference], texts)
    expected = truth[~reference, None] == np.arange(len(labels))
    for z in (1.5, 2.0, 2.5):
        hits = (scores[~reference] - mean) / std >= z
        # Each branch is evaluated separately. Other branches approximate off-topic inputs.
        for leaf in leaves:
            hits[:, parent[leaf]] |= hits[:, leaf]
        target = parent[truth[~reference], None] == roots
        for title, p, r in [
            ("leaves", hits[:, leaves], expected[:, leaves]),
            ("branches", hits[:, roots], target),
        ]:
            tp, fp, fn = (p & r).sum(), (p & ~r).sum(), (~p & r).sum()
            print(
                z,
                title,
                "TP/FP/FN",
                tp,
                fp,
                fn,
                "P/R/F1",
                np.round([tp / max(1, tp + fp), tp / (tp + fn), 2 * tp / (2 * tp + fp + fn)], 4),
            )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reencode", action="store_true")
    args = parser.parse_args()
    sig = np.load(".cache/bench_dynamic_6.npz", allow_pickle=False)
    labels = sig["labels"].tolist()
    unique = {}
    for i, (digest, label) in enumerate(zip(sig["hashes"], sig["y"], strict=True)):
        if digest in unique and sig["y"][unique[digest]] != label:
            raise ValueError("Conflicting annotations for identical images")
        unique.setdefault(digest, i)
    hashes = sorted(unique)
    indices = [unique[h] for h in hashes]
    if args.reencode or not (FOLDER / "bench.npz").exists():
        encode_chinese(labels, hashes)
    cn = np.load(FOLDER / "bench.npz", allow_pickle=False)
    if labels != cn["labels"].tolist() or hashes != cn["hashes"].tolist():
        raise ValueError("Incompatible caches. Use --reencode")
    reference = np.array([int(h[:8], 16) % 5 < 3 for h in hashes])
    np.savez(
        FOLDER / "background.npz", model_id=ChineseClipEngine.model_id, vectors=cn["x"][reference]
    )
    print("reference, test", reference.sum(), (~reference).sum())
    truth = np.array([labels.index(l) for l in sig["y"][indices]])
    folder = Path("models/siglip2_b32_256")
    meta = json.loads((folder / "model_meta.json").read_text("utf8"))
    text = OpenVINOTextEngine(
        folder / "openvino/text_fp16.xml",
        FastTokenizerAdapter.from_model_dir(folder, meta),
        meta,
        num_threads=6,
    )
    evaluate("SigLIP2", sig["x"][indices], encode_names(text, labels), labels, truth, reference)
    evaluate("Chinese-CLIP", cn["x"], cn["t"], labels, truth, reference)
    print("Chinese-CLIP vision ms P50/P95", np.percentile(cn["ms"], [50, 95]))


if __name__ == "__main__":
    main()
