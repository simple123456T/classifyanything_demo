"""Fit from a verified embedding cache and workbench export, with a protected comparison split."""

import argparse
import json
from pathlib import Path

import numpy as np
from freeze_lab import LAB, gallery

from classifyanything.domain.evaluation import Trial
from classifyanything.domain.feedback import annotations, feedback_logits, fit


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--key", choices=["sig", "cn"], required=True)
    parser.add_argument(
        "--annotations",
        type=Path,
        help="Fully reviewed rows from the frozen gallery; default simulates feedback using development rows",
    )
    parser.add_argument(
        "--precision-first",
        action="store_true",
        help="Require 90% leave-one-out precision on reviewed data",
    )
    args = parser.parse_args()
    key = args.key
    ref, rows, test = gallery()
    paths = ref["categories"]
    hashes = [r["sha256"] for r in rows]
    base = np.load(LAB / f"{key}.npz", allow_pickle=False)
    trial = np.load(LAB / f"{key}_name_diverse.npz", allow_pickle=False)
    if (
        base["hashes"].tolist() != hashes
        or trial["hashes"].tolist() != hashes
        or trial["paths"].tolist() != paths
    ):
        raise ValueError("Trial data mismatch")
    data = json.loads(args.annotations.read_text("utf-8-sig")) if args.annotations else ref
    if sorted(data["categories"]) != sorted(paths):
        raise ValueError("Expected complete frozen taxonomy")
    ids, y = annotations(
        paths,
        data["items"],
        hashes,
        path_hashes={r["path"]: r["sha256"] for r in rows},
        excluded=set(np.array(hashes)[test]),
    )
    x = base["vectors"]
    indices, weights, cutoffs = fit(x[ids], y, min_precision=0.9 if args.precision_first else 0.5)
    backend, size = ("torch-chinese-clip-cpu", 224) if key == "cn" else ("openvino-int8-cpu", 192)
    stem = key + ("_reviewed" if args.annotations else "_simulation")
    if args.precision_first:
        stem += "_strict"
    np.savez(
        LAB / f"{stem}.npz",
        version=1,
        model_id=base["model_id"],
        backend=backend,
        size=size,
        paths=np.array(paths)[indices],
        texts=trial["texts"][indices],
        weights=weights,
        cutoffs=cutoffs,
    )
    truth = np.array([[p in r["labels"] for p in paths] for r in rows])
    scores = trial["scores"].copy()
    scores[:, indices] = 1 / (1 + np.exp(-feedback_logits(x, weights, cutoffs).clip(-40, 40)))
    report = {"reviewed": len(ids), "trained": np.array(paths)[indices].tolist()}
    for root in ["all", "人物"]:
        cols = [i for i, p in enumerate(paths) if root == "all" or p.split(" / ")[0] == root]
        metrics = Trial([paths[i] for i in cols], truth[:, cols], test).evaluate(scores[:, cols])
        report[root] = metrics
        print(
            stem, len(ids), len(indices), root, {k: v for k, v in metrics.items() if k != "by_path"}
        )
    (LAB / f"{stem}.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8"
    )


if __name__ == "__main__":
    main()
