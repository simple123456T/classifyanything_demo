"""Evaluate the Chinese-CLIP trial against the local gallery through the workbench proxy."""

import json
from pathlib import Path

import httpx
import numpy as np

ROOT = Path("data/gallery_review_20261213")
LABELS = ["人物", "人物 / 多人合影", "人物 / 成年人", "人物 / 未成年"]


def expand(labels):
    names = set(labels) & set(LABELS)
    if names:
        names.add("人物")
    return [name in names for name in LABELS]


def main():
    ref = json.loads((ROOT / "reference.json").read_text("utf8"))
    sample = json.loads((ROOT / "comparison.json").read_text("utf8"))["items"]
    example = next(i for i in ref["items"] if i["id"] == 27)
    with httpx.Client(
        base_url="http://127.0.0.1:8901/evaluation-api/",
        headers={"X-ClassifyAnything-Evaluation": "1"},
        trust_env=False,
        timeout=120,
    ) as c:
        ready = c.get("readyz").raise_for_status().json()
        assert ready["runtime_backend"] == "torch-chinese-clip-cpu" and ready["background_z"] == 2.0
        gallery = (
            c.post("gallery", json={"gallery_id": ref["gallery_id"]}).raise_for_status().json()
        )
        by_path = {r["path"]: r for r in gallery["images"]}
        for desc in [{}, {LABELS[1]: "两人或多人一起面向镜头摆姿势拍照"}]:
            results = []
            for n, item in enumerate([example, *sample]):
                row = by_path[item["path"]]
                reply = (
                    c.post(
                        "classify-url",
                        json={
                            "image_url": row["url"],
                            "signature": row["signature"],
                            "labels": LABELS,
                            "top_k": 4,
                            "multi_label": True,
                            "use_embedding_cache": True,
                            "descriptions": desc,
                        },
                    )
                    .raise_for_status()
                    .json()
                )
                assert reply["runtime_backend"] == ready["runtime_backend"]
                hits = [] if reply["is_unknown"] else [a["name"] for a in reply["predictions"]]
                if n == 0:
                    print(
                        "example",
                        hits,
                        [(p["name"], p["score"]) for p in reply["predictions"]],
                        flush=True,
                    )
                    continue
                results.append(
                    (
                        item["id"],
                        expand(item["labels"]),
                        expand(hits),
                        reply["latency_ms"]["vision"],
                    )
                )
                if n % 50 == 0:
                    print("progress", n, flush=True)
            ids, truth, pred, ms = map(np.array, zip(*results, strict=True))
            tp = (truth & pred).sum(0)
            fp = (~truth & pred).sum(0)
            fn = (truth & ~pred).sum(0)
            print(
                "description",
                desc,
                "TP FP FN",
                tp,
                fp,
                fn,
                "micro P/R/F1",
                tp.sum() / pred.sum(),
                tp.sum() / truth.sum(),
                2 * tp.sum() / (pred.sum() + truth.sum()),
                "exact",
                (truth == pred).all(1).sum(),
                "vision ms P50/P95",
                np.percentile(ms, [50, 95]),
                flush=True,
            )
            print("false positives", ids[~truth[:, 0] & pred[:, 0]], flush=True)
            np.savez(
                ".cache/chinese_clip_b16/people_" + str(len(desc)) + ".npz",
                ids=ids,
                truth=truth,
                pred=pred,
                ms=ms,
            )


if __name__ == "__main__":
    main()
