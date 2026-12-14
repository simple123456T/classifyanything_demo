"""Evaluate a frozen dataset through the same local CPU upload route as the workbench."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import random
import time
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath, PureWindowsPath

import httpx
import numpy as np


def read_input(root: Path, row: dict) -> bytes:
    relative = PurePosixPath(row["path"])
    if (
        relative.is_absolute()
        or ".." in relative.parts
        or "\\" in row["path"]
        or PureWindowsPath(row["path"]).anchor
    ):
        raise ValueError("Invalid path in manifest")
    path = root.joinpath(*relative.parts)
    raw = path.read_bytes()
    if len(raw) != row["bytes"] or hashlib.sha256(raw).hexdigest() != row["sha256"]:
        raise ValueError("File differs from the frozen manifest")
    return raw


def load_plan(
    manifest: Path, per_class: int | None, groups_per_class: int | None = None
) -> list[dict]:
    with manifest.open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    rng = random.Random(73271)
    if groups_per_class is not None:
        groups_by_class: dict[str, dict[str | int, list[dict]]] = defaultdict(dict)
        for index, row in enumerate(rows):
            groups = groups_by_class[row["category"]]
            groups.setdefault(row.get("sha256", index), []).append(row)
        rows = []
        for groups in groups_by_class.values():
            samples = list(groups.values())
            for group in rng.sample(samples, min(len(samples), groups_per_class)):
                rows.extend(group)
        rng.shuffle(rows)
    elif per_class is not None:
        groups = defaultdict(list)
        for row in rows:
            groups[row["category"]].append(row)
        rows = [
            row
            for group in groups.values()
            for row in rng.sample(group, min(len(group), per_class))
        ]
        rng.shuffle(rows)
    return rows


def percentile(values: list[float]) -> list[float] | None:
    if not values:
        return None
    return [round(float(v), 3) for v in np.percentile(values, [50, 95, 99])]


def group_inputs(rows: list[dict], *, group_by_content: bool) -> list[list[tuple[int, dict]]]:
    groups: dict[str | int, list[tuple[int, dict]]] = {}
    for index, row in enumerate(rows, start=1):
        key = row.get("sha256", index) if group_by_content else index
        groups.setdefault(key, []).append((index, row))
    return list(groups.values())


async def run(args: argparse.Namespace, labels: list[str], rows: list[dict]) -> dict:
    url = f"http://127.0.0.1:{args.port}/evaluation-api/classify"
    fields = {"labels": json.dumps(labels, ensure_ascii=False), "top_k": "1"}
    headers = {"X-ClassifyAnything-Evaluation": "1"}
    summary: dict = {}
    confusion: dict[str, Counter[str]] = defaultdict(Counter)
    accepted: dict[str, Counter[str]] = defaultdict(Counter)
    complete: dict[str, Counter[str]] = defaultdict(Counter)
    timings: dict[str, list[float]] = defaultdict(list)
    group_order = args.group_by_content or args.reuse_identical
    workload = iter(group_inputs(rows, group_by_content=group_order))
    failed = 0
    unknown = 0
    reused = 0
    completed = 0

    with args.results.open("x", encoding="utf-8", newline="\n") as results:
        async with httpx.AsyncClient(trust_env=False, timeout=45) as client:

            async def classify(index: int, row: dict, verified_prediction: dict | None) -> dict:
                root_label = row["category"].split(" / ", 1)[0]
                item = {"id": index, "category": row["category"], "expected_root": root_label}
                started = time.perf_counter_ns()
                try:
                    if "sha256" not in row:
                        raise ValueError(row.get("issue", "Missing fingerprint"))
                    raw = await asyncio.to_thread(read_input, args.root, row)
                    verified = time.perf_counter_ns()
                    item.update(bytes=len(raw), verified_read_ms=(verified - started) / 1e6)
                    if verified_prediction is not None:
                        return {
                            **item,
                            **verified_prediction,
                            "e2e_ms": (verified - started) / 1e6,
                            "reused": True,
                        }
                    response = await client.post(
                        url,
                        headers=headers,
                        data=fields,
                        files={"file": ("image", raw, "application/octet-stream")},
                    )
                    response.raise_for_status()
                    payload = response.json()
                    if payload["runtime_backend"] != args.backend:
                        raise ValueError("Unexpected backend during CPU evaluation")
                    prediction = payload["predictions"][0]["name"]
                    return {
                        **item,
                        "prediction": prediction,
                        "prediction_root": prediction.split(" / ", 1)[0],
                        "unknown": payload["is_unknown"],
                        "e2e_ms": (time.perf_counter_ns() - started) / 1e6,
                        "server_ms": payload["latency_ms"]["total"],
                        "decode_ms": payload["latency_ms"]["decode"],
                        "vision_ms": payload["latency_ms"]["vision"],
                    }
                except (httpx.HTTPError, OSError, ValueError, KeyError, IndexError) as exc:
                    return {**item, "error": type(exc).__name__ + ": " + str(exc)}

            def record(item: dict) -> None:
                nonlocal completed, failed, reused, unknown
                results.write(json.dumps(item, ensure_ascii=False) + "\n")
                predicted = item.get("prediction_root", "<failure>")
                failed += "error" in item
                unknown += item.get("unknown", False)
                reused += item.get("reused", False)
                confusion[item["expected_root"]][predicted] += 1
                accepted[item["expected_root"]][
                    "<unknown>" if item.get("unknown") else predicted
                ] += 1
                complete[item["category"]][item.get("prediction", "<failure>")] += 1
                for key in ("verified_read_ms", "e2e_ms", "server_ms", "decode_ms", "vision_ms"):
                    if key in item:
                        timings[key].append(item[key])
                if "e2e_ms" in item:
                    subset = "reused_e2e_ms" if item.get("reused") else "inferred_e2e_ms"
                    timings[subset].append(item["e2e_ms"])
                completed += 1
                if completed % 200 == 0:
                    results.flush()
                    print(
                        f"Evaluated {completed:,}/{len(rows):,}, reused {reused:,}, failures {failed}",
                        flush=True,
                    )

            async def worker() -> None:
                for group in workload:
                    verified_prediction = None
                    for index, row in group:
                        item = await classify(index, row, verified_prediction)
                        record(item)
                        if (
                            args.reuse_identical
                            and "prediction" in item
                            and verified_prediction is None
                        ):
                            verified_prediction = {
                                key: item[key]
                                for key in ("prediction", "prediction_root", "unknown")
                            }

            started = time.perf_counter()
            await asyncio.gather(*(worker() for _ in range(args.concurrency)))
            elapsed = time.perf_counter() - started

    for expected, predictions in confusion.items():
        count = sum(predictions.values())
        correct = predictions[expected]
        predicted_count = sum(values[expected] for values in confusion.values())
        summary[expected] = {
            "total": count,
            "correct": correct,
            "recall": correct / count,
            "precision": correct / predicted_count if predicted_count else None,
            "recall_after_rejection": accepted[expected][expected] / count,
            "predictions": dict(predictions),
        }
    with args.manifest.open("rb") as stream:
        manifest_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
    return {
        "manifest_sha256": manifest_sha256,
        "backend": args.backend,
        "candidate_labels": labels,
        "concurrency": args.concurrency,
        "sample_per_class": args.per_class,
        "sample_groups_per_class": args.groups_per_class,
        "total": len(rows),
        "failures": failed,
        "reused_identical": reused,
        "unknown": unknown,
        "seconds": round(elapsed, 3),
        "throughput": round(len(rows) / elapsed, 3),
        "p50_p95_p99": {key: percentile(values) for key, values in timings.items()},
        "root_results": summary,
        "complete_path": {
            label: {"correct": values[label], "total": sum(values.values())}
            for label, values in complete.items()
            if label in labels
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("results", type=Path)
    parser.add_argument(
        "--labels-from", type=Path, required=True, help="JSON list or object with 'labels'"
    )
    parser.add_argument("--port", type=int, default=8899)
    parser.add_argument("--concurrency", type=int, default=2)
    sampling = parser.add_mutually_exclusive_group()
    sampling.add_argument("--per-class", type=int)
    sampling.add_argument(
        "--groups-per-class", type=int, help="Sample complete exact-duplicate groups"
    )
    parser.add_argument(
        "--group-by-content", action="store_true", help="Group byte-identical files"
    )
    parser.add_argument(
        "--reuse-identical",
        action="store_true",
        help="Verify each file and reuse predictions by SHA-256",
    )
    parser.add_argument("--backend", default="openvino-int8-cpu")
    args = parser.parse_args()
    args.root = args.root.resolve()
    if args.results.resolve().is_relative_to(args.root):
        parser.error("Store results outside the evaluation directory.")
    limits = (args.concurrency, args.per_class, args.groups_per_class)
    if any(value is not None and value < 1 for value in limits):
        parser.error("Concurrency and optional per-class sample size must be positive.")
    rows = load_plan(args.manifest, args.per_class, args.groups_per_class)
    if not rows:
        parser.error("The manifest is empty.")
    config = json.loads(args.labels_from.read_text(encoding="utf-8"))
    labels = config["labels"] if isinstance(config, dict) else config
    if not isinstance(labels, list) or not labels or not all(isinstance(x, str) for x in labels):
        parser.error("Candidate labels must be a non-empty JSON list of strings.")
    summary = asyncio.run(run(args, labels, rows))
    serialised = json.dumps(summary, indent=2, ensure_ascii=False)
    args.results.with_suffix(".summary.json").write_text(serialised + "\n", encoding="utf-8")
    print(serialised, flush=True)


if __name__ == "__main__":
    main()
