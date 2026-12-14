"""Replay frozen features through the configured service compiler and online scoring kernel."""

import json
from contextlib import closing
from pathlib import Path

import numpy as np
from freeze_lab import LAB, gallery

from classifyanything.application.classification_svc import ClassificationService
from classifyanything.core.config import load_settings
from classifyanything.domain.evaluation import Trial
from classifyanything.domain.math_ops import score_and_rank
from classifyanything.infrastructure.cache.memory_cache import InMemoryCache
from classifyanything.infrastructure.image.fast_decoder import UniversalImageDecoder
from classifyanything.infrastructure.inference.chinese_clip import ChineseClipEngine


def main():
    cfg = load_settings("configs/feedback_lab.yaml")
    engine = ChineseClipEngine(Path(cfg.model.model_dir), 6)
    ref, rows, test = gallery()
    paths = ref["categories"]
    base = np.load(LAB / "cn.npz", allow_pickle=False)
    if base["hashes"].tolist() != [r["sha256"] for r in rows]:
        raise ValueError("Gallery mismatch")
    truth = np.array([[p in r["labels"] for p in paths] for r in rows])
    report = {}
    expected = json.loads((LAB / "cn_simulation.json").read_text("utf8"))
    with closing(
        ClassificationService(
            vision_engine=engine,
            text_engine=engine,
            cache=InMemoryCache(),
            config=cfg.classification,
            scheduler=None,
            preprocessor=engine,
            decoder=UniversalImageDecoder(target_size=224),
            fetcher=None,
        )
    ) as service:
        for root in ["人物", "all"]:
            cols = [i for i, p in enumerate(paths) if root == "all" or p.split(" / ")[0] == root]
            labels = [paths[i] for i in cols]
            compiled, _ = service._compile_adhoc_labels_sync(labels, 0.5)
            predictions = []
            for row, vector in zip(rows, base["vectors"], strict=True):
                ranked, unknown = score_and_rank(
                    vector,
                    compiled,
                    logit_scale=engine.logit_scale,
                    logit_bias=engine.logit_bias,
                    top_k=len(labels),
                    multi_label=True,
                )
                if row["id"] == 27 and root == "人物":
                    report["item_27_unknown"] = unknown
                hits = set() if unknown else {p.name for p in ranked}
                predictions.append([p in hits for p in labels])
            actual = Trial(labels, truth[:, cols], test).evaluate(
                np.array(predictions, dtype=float)
            )
            report[root] = {
                "matches_offline": actual == expected[root],
                "f1": actual["f1"],
                "heads": len(compiled.feedback[0]) if compiled.feedback else 0,
            }
            if actual != expected[root]:
                raise ValueError(f"Service and offline metrics differ: {report}")
    print(report)
    (LAB / "service.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8"
    )


if __name__ == "__main__":
    main()
