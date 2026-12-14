"""Local, bounded binary review of the most ambiguous root predictions."""

import argparse
import json
import time

import numpy as np
from freeze_lab import LAB, gallery, images

from classifyanything.application.second_opinion import load_reviewer, review_rgb
from classifyanything.domain.evaluation import counts, expand


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="人物")
    parser.add_argument("--limit", type=int, default=16)
    args = parser.parse_args()
    ref, rows, test = gallery()
    paths = ref["categories"]
    if args.limit < 1 or args.root not in paths or " / " in args.root or "<|" in args.root:
        parser.error("Choose an existing root category and a positive review budget")
    with np.load(LAB / "cn_name_diverse.npz", allow_pickle=False) as data:
        if (
            data["hashes"].tolist() != [r["sha256"] for r in rows]
            or data["paths"].tolist() != paths
        ):
            raise ValueError("Gallery mismatch")
        cols = [i for i, p in enumerate(paths) if p.split(" / ")[0] == args.root]
        score = data["scores"][:, cols].max(1)
    eligible = np.flatnonzero(test)
    chosen = eligible[np.argsort(abs(score[eligible] - 0.5), kind="stable")[: args.limit]]
    folder = LAB / "vl"
    load_reviewer(folder)
    output = []
    ms = []
    for i, rgb in enumerate(images(ref, [rows[j] for j in chosen], 512)):
        start = time.perf_counter()
        score, n = review_rgb(folder, rgb, args.root)
        output.append(score)
        ms.append((time.perf_counter() - start) * 1000)
        print(i, n, round(ms[-1]), round(output[-1], 3), flush=True)
    truth = expand(paths, np.array([[p in row["labels"] for p in paths] for row in rows]))[
        :, paths.index(args.root)
    ]
    before = score >= 0.5
    after = before.copy()
    prob = np.array(output)
    after[chosen] = np.where((prob > 0.8) | (prob < 0.2), prob > 0.8, before[chosen])
    report = {
        "root": args.root,
        "reviewed": len(chosen),
        "changed": int((before != after).sum()),
        "ms_p50_p95": np.percentile(ms, [50, 95]).tolist(),
        "before": counts(truth[test], before[test]),
        "after": counts(truth[test], after[test]),
    }
    print(report)
    (LAB / "review.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf8"
    )
    np.savez(LAB / "review.npz", hashes=[rows[j]["sha256"] for j in chosen], ms=ms, yes=output)


if __name__ == "__main__":
    main()
