"""Replay the four people labels on the frozen December gallery, without fetching images."""

from __future__ import annotations

import hashlib
import json
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from classifyanything.application.classification_svc import ClassificationService
from classifyanything.core.config import load_settings
from classifyanything.domain.math_ops import score_and_rank
from classifyanything.infrastructure.cache.memory_cache import InMemoryCache
from classifyanything.infrastructure.inference.openvino_engine import OpenVINOTextEngine
from classifyanything.infrastructure.inference.tokenizer_adapter import FastTokenizerAdapter

LABELS = ["人物", "人物 / 多人合影", "人物 / 成年人", "人物 / 未成年"]
GALLERY = Path("data/gallery_review_20261213")
VECTORS = Path(".cache/gallery_review/vec.npy")


def read_gallery():
    # This cache is positional. Reject changed ordering or regenerated vectors.
    for path, digest in (
        (
            GALLERY / "reference.json",
            "0725b0a3a48171721aa9763661e54dea265f8b0b5f46ab03666c4395219163d7",
        ),
        (VECTORS, "a978055d3f94c44036bf9150bdc34421a7eb73aa8722f5af07e596431aab89f6"),
        (
            GALLERY / "comparison.json",
            "ffcda77bef72ed0d0bcba488d8d86d74fcac581a2331362ab9e9dd4974cfa047",
        ),
    ):
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Frozen gallery file changed: {path}")
    reference = json.loads((GALLERY / "reference.json").read_text("utf-8"))["items"]
    comparison = json.loads((GALLERY / "comparison.json").read_text("utf-8"))["items"]
    rows = [r for r in reference if r["labels"] is not None]
    embeddings = {r["sha256"]: v for r, v in zip(rows, np.load(VECTORS), strict=True)}
    images = [embeddings[r["sha256"]] for r in comparison]
    example = next(embeddings[r["sha256"]] for r in rows if r["id"] == 27)
    return images, comparison, example


def expand(labels):
    hits = set(labels).intersection(LABELS)
    if hits:
        hits.add(LABELS[0])
    return [label in hits for label in LABELS]


def report(name, truth, predicted, rows):
    tp = (predicted & truth).sum(axis=0)
    fp = (predicted & ~truth).sum(axis=0)
    fn = (~predicted & truth).sum(axis=0)
    print(f"\n{name}  逐图完全匹配 {(truth == predicted).all(axis=1).sum()}/{len(rows)}")
    for label, a, b, c in zip(
        [*LABELS, "微平均"],
        np.append(tp, tp.sum()),
        np.append(fp, fp.sum()),
        np.append(fn, fn.sum()),
        strict=True,
    ):
        precision = f"{a / (a + b):.2%}" if a + b else "—"
        print(
            f"{label}  TP={a} FP={b} FN={c}  P={precision} R={a / (a + c):.2%} F1={2 * a / (2 * a + b + c):.2%}"
        )
    for title, mask in [
        ("人物误报", predicted[:, 0] & ~truth[:, 0]),
        ("人物漏报", ~predicted[:, 0] & truth[:, 0]),
    ]:
        print(title, [rows[i]["id"] for i in np.flatnonzero(mask)])


def main():
    images, rows, example = read_gallery()
    truth = np.array([expand(row["labels"]) for row in rows])
    cfg = load_settings("configs/cpu_prod.yaml")
    folder = Path(cfg.model.model_dir)
    meta = json.loads((folder / "model_meta.json").read_text("utf-8"))
    engine = OpenVINOTextEngine(
        folder / "openvino/text_fp16.xml",
        FastTokenizerAdapter.from_model_dir(folder, meta),
        meta,
        num_threads=6,
    )

    # The frozen preset contains no aliases for these four paths.
    def compile_labels(enabled):
        config = cfg.classification.model_copy(
            update={"compact_small_tree": set(LABELS) if enabled else set()}
        )
        with closing(
            ClassificationService(
                vision_engine=SimpleNamespace(model_id=meta["model_id"], compact_size=192),
                text_engine=engine,
                cache=InMemoryCache(),
                config=config,
                decoder=SimpleNamespace(),
                preprocessor=SimpleNamespace(),
                scheduler=None,
                fetcher=None,
            )
        ) as service:
            return service._compile_adhoc_labels_sync(LABELS, 0.003, adaptive=True)[0]

    with closing(engine):
        base = compile_labels(False)
        calibrated = compile_labels(True)
    if calibrated.cutoff_weights is None:
        raise ValueError("Missing compact calibration for the people tree")
    prompts = replace(calibrated, cutoff_offsets=None, cutoff_weights=None)
    for name, compiled, threshold in [
        ("原方案", base, None),
        ("仅提高到 0.008", base, 0.008),
        ("仅专用描述", prompts, None),
        (
            "专用描述和类别偏移",
            replace(
                calibrated,
                cutoff_weights=None,
                cutoff_offsets=np.array(
                    [cfg.classification.adaptive_labels[lbl].cutoff_offset for lbl in LABELS]
                ),
            ),
            None,
        ),
        ("专用描述、类别偏移和视觉校准", calibrated, None),
    ]:
        predictions = []
        for vector in [*images, example]:
            ranked, unknown = score_and_rank(
                vector,
                compiled,
                logit_scale=meta["logit_scale"],
                logit_bias=meta["logit_bias"],
                top_k=len(LABELS),
                multi_label=True,
                adaptive_multilabel=True,
                threshold_override=threshold,
            )
            predictions.append(expand([] if unknown else [p.name for p in ranked]))
        report(name, truth, np.array(predictions[:-1]), rows)
        print("#27", "未命中" if unknown else [(p.name, p.score) for p in ranked])


if __name__ == "__main__":
    main()
