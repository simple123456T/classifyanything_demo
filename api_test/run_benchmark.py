r"""ClassifyAnything Image Classification API Benchmark Harness (GPU vs CPU).

Fetches image URLs from MySQL (`image_classify.image_urls.url`), invokes the
ClassifyAnything HTTP API in both GPU (`cuda`) and CPU (`cpu`) modes, and
generates `report_data.json` + `report_data.js` for the interactive frontend
report dashboard in this folder.

Usage:
    .\.venv\Scripts\python.exe api_test\run_benchmark.py
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import socket
import subprocess
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

import httpx
import numpy as np
import pymysql

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from concurrency_telemetry import run_concurrency_suite  # noqa: E402

CATEGORIES: list[str] = ["刀具", "办公环境", "枪支弹药", "现金", "网站后台截图"]
CATEGORY_SET = set(CATEGORIES)


def detect_hardware_info() -> dict[str, Any]:
    """Collect CPU, GPU, OS, and Python metadata for the benchmark report."""
    info: dict[str, Any] = {
        "os": f"{platform.system()} {platform.release()} ({platform.machine()})",
        "python": platform.python_version(),
        "cpu_name": platform.processor() or "Unknown CPU",
        "cpu_logical_cores": os.cpu_count() or 0,
        "gpu_name": "N/A",
        "gpu_memory_total_mib": None,
        "gpu_memory_used_mib": None,
    }
    if platform.system() == "Windows":
        try:
            out = subprocess.check_output(
                [
                    "powershell",
                    "-NoProfile",
                    "-Command",
                    "(Get-CimInstance Win32_Processor | Select-Object -First 1 -ExpandProperty Name)",
                ],
                text=True,
                timeout=5,
            ).strip()
            if out:
                info["cpu_name"] = out
        except Exception:
            pass

    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.used",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        ).strip()
        if out:
            parts = [p.strip() for p in out.splitlines()[0].split(",")]
            if len(parts) >= 3:
                info["gpu_name"] = parts[0]
                info["gpu_memory_total_mib"] = int(float(parts[1]))
                info["gpu_memory_used_mib"] = int(float(parts[2]))
    except Exception:
        pass
    return info


def get_local_ipv4_candidates() -> list[str]:
    """Discover non-loopback IPv4 addresses on this machine."""
    ips: list[str] = []
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            ip = s.getsockname()[0]
            if ip and not ip.startswith("127."):
                ips.append(ip)
    except Exception:
        pass
    try:
        hostname = socket.gethostname()
        for res in socket.getaddrinfo(hostname, None, socket.AF_INET):
            ip = res[4][0]
            if ip and not ip.startswith("127.") and ip not in ips:
                ips.append(ip)
    except Exception:
        pass
    return ips


def discover_api_base_url(
    explicit_url: str | None = None,
    *,
    trust_env: bool = False,
) -> tuple[str, dict[str, Any]]:
    """Probe candidate URLs to find the live ClassifyAnything API server."""
    candidates: list[str] = []
    if explicit_url:
        candidates.append(explicit_url.rstrip("/"))
    else:
        candidates.extend(
            [
                "http://127.0.0.1:8000",
                "http://127.0.0.1:8100",
            ]
        )
        for ip in get_local_ipv4_candidates():
            candidates.append(f"http://{ip}:8000")
            candidates.append(f"http://{ip}:8100")
        candidates.extend(
            [
                "http://localhost:8000",
                "http://localhost:8100",
                "http://127.0.0.1:8001",
                "http://127.0.0.1:8080",
            ]
        )

    seen: set[str] = set()
    errors: list[str] = []
    with httpx.Client(timeout=4.0, trust_env=trust_env) as client:
        for base in candidates:
            if base in seen:
                continue
            seen.add(base)
            try:
                resp = client.get(f"{base}/readyz")
                if resp.status_code == 200:
                    data = resp.json()
                    if isinstance(data, dict) and "model_id" in data and "available_devices" in data:
                        return base, data
            except Exception as exc:
                errors.append(f"{base}: {exc}")

    raise RuntimeError(
        "未能自动发现运行中的 ClassifyAnything 图片分类服务！\n"
        f"已探测地址: {', '.join(candidates)}\n"
        "请确认服务已启动，或通过 --api-url 指定接口地址（例如 --api-url http://127.0.0.1:8000）。\n"
        f"探测详情: {'; '.join(errors[:4])}"
    )


def extract_ground_truth_from_url(url: str) -> tuple[str, str]:
    """Extract (true_category, filename) from a URL path like /测试图片7/刀具/xxx.jpg."""
    parsed = urlparse(url)
    decoded_path = unquote(parsed.path).strip("/")
    parts = [p for p in decoded_path.split("/") if p]
    filename = parts[-1] if parts else url
    for segment in reversed(parts[:-1]):
        if segment in CATEGORY_SET:
            return segment, filename
    # Fallback: parent directory segment
    parent = parts[-2] if len(parts) >= 2 else "未知类别"
    return parent, filename


def fetch_image_urls_from_mysql(
    *,
    host: str,
    port: int,
    user: str,
    password: str,
    database: str,
    table: str,
    url_column: str,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Fetch image URLs directly from MySQL container (`image_classify.image_urls.url`)."""
    try:
        conn = pymysql.connect(
            host=host,
            port=port,
            user=user,
            password=password,
            database=database,
            charset="utf8mb4",
            connect_timeout=8,
            read_timeout=30,
        )
    except pymysql.err.OperationalError as exc:
        code = exc.args[0] if exc.args else None
        if code == 1045:
            raise PermissionError(
                f"MySQL 用户名或密码不正确 (Error 1045): user='{user}'@{host}:{port}。"
                "请检查密码并重新传入 --mysql-password。"
            ) from exc
        raise ConnectionError(
            f"无法连接到 MySQL ({host}:{port}/{database}): {exc}"
        ) from exc

    try:
        with conn.cursor() as cur:
            sql = f"SELECT id, `{url_column}` FROM `{table}` ORDER BY id ASC"
            if limit and limit > 0:
                sql += f" LIMIT {int(limit)}"
            cur.execute(sql)
            rows = cur.fetchall()
    finally:
        conn.close()

    records: list[dict[str, Any]] = []
    for row_id, url in rows:
        if not url:
            continue
        url_str = str(url).strip()
        true_cat, filename = extract_ground_truth_from_url(url_str)
        records.append(
            {
                "id": int(row_id),
                "url": url_str,
                "true_label": true_cat,
                "filename": filename,
            }
        )
    return records


def summarize_latencies(values: list[float]) -> dict[str, float]:
    """Compute min, median (P50), mean, P90, P95, P99, max, and std in ms."""
    if not values:
        return {
            "count": 0,
            "min": 0.0,
            "p50": 0.0,
            "median": 0.0,
            "mean": 0.0,
            "p90": 0.0,
            "p95": 0.0,
            "p99": 0.0,
            "max": 0.0,
            "std": 0.0,
            "sum": 0.0,
        }
    arr = np.asarray(values, dtype=np.float64)
    p50 = float(np.median(arr))
    return {
        "count": int(arr.size),
        "min": round(float(np.min(arr)), 3),
        "p50": round(p50, 3),
        "median": round(p50, 3),
        "mean": round(float(np.mean(arr)), 3),
        "p90": round(float(np.percentile(arr, 90)), 3),
        "p95": round(float(np.percentile(arr, 95)), 3),
        "p99": round(float(np.percentile(arr, 99)), 3),
        "max": round(float(np.max(arr)), 3),
        "std": round(float(np.std(arr)), 3),
        "sum": round(float(np.sum(arr)), 3),
    }


def build_histogram(values: list[float], bin_edges: list[float]) -> list[dict[str, Any]]:
    """Bucket latencies into fixed edges so GPU and CPU histograms share the exact X axis."""
    if not values:
        return []
    arr = np.asarray(values, dtype=np.float64)
    total = int(arr.size)
    buckets: list[dict[str, Any]] = []
    for idx in range(len(bin_edges) - 1):
        lo = bin_edges[idx]
        hi = bin_edges[idx + 1]
        if idx == len(bin_edges) - 2:
            cnt = int(np.sum((arr >= lo) & (arr <= hi)))
        else:
            cnt = int(np.sum((arr >= lo) & (arr < hi)))
        buckets.append(
            {
                "label": f"{lo:g}-{hi:g}ms",
                "lo": lo,
                "hi": hi,
                "count": cnt,
                "pct": round(cnt / max(total, 1) * 100.0, 2),
            }
        )
    overflow = int(np.sum(arr > bin_edges[-1]))
    buckets.append(
        {
            "label": f">{bin_edges[-1]:g}ms",
            "lo": bin_edges[-1],
            "hi": None,
            "count": overflow,
            "pct": round(overflow / max(total, 1) * 100.0, 2),
        }
    )
    return buckets


def build_timeline_series(values: list[float], max_points: int = 120) -> list[dict[str, Any]]:
    """Downsample per-request latencies into rolling-window points for stability charts."""
    n = len(values)
    if n == 0:
        return []
    if n <= max_points:
        return [
            {
                "index": i + 1,
                "median_ms": round(v, 2),
                "mean_ms": round(v, 2),
                "p95_ms": round(v, 2),
            }
            for i, v in enumerate(values)
        ]
    chunk_size = math.ceil(n / max_points)
    points: list[dict[str, Any]] = []
    for start in range(0, n, chunk_size):
        chunk = values[start : start + chunk_size]
        arr = np.asarray(chunk, dtype=np.float64)
        points.append(
            {
                "index": start + len(chunk),
                "range": f"#{start + 1}-{start + len(chunk)}",
                "median_ms": round(float(np.median(arr)), 2),
                "mean_ms": round(float(np.mean(arr)), 2),
                "p95_ms": round(float(np.percentile(arr, 95)), 2),
            }
        )
    return points


def run_mode_benchmark(
    client: httpx.Client,
    api_base_url: str,
    device: str,
    records: list[dict[str, Any]],
    *,
    warmup_count: int = 5,
    batch_test_size: int = 64,
    progress_every: int = 250,
) -> tuple[dict[str, Any], dict[int, dict[str, Any]]]:
    """Switch API runtime to `device` ('cuda' or 'cpu') and benchmark all records."""
    mode_label = "GPU 显卡模式 (CUDA FP16)" if device == "cuda" else "CPU 模式 (OpenVINO INT8)"
    print(f"\n{'=' * 78}")
    print(f"[{mode_label}] 正在切换推理设备至: {device} ...")

    sw_resp = client.post(
        f"{api_base_url}/v1/runtime/device",
        json={"device": device},
        timeout=120.0,
    )
    sw_resp.raise_for_status()
    runtime_info = sw_resp.json()
    print(
        f"  设备切换完成: backend={runtime_info.get('runtime_backend')} | "
        f"switch_ms={runtime_info.get('switch_ms')}ms | "
        f"cuda_graph={runtime_info.get('cuda_graph_active')} | "
        f"keepalive={runtime_info.get('gpu_keepalive_active')}"
    )

    # Clear server embedding cache so every single test request is 100% real end-to-end inference
    client.post(f"{api_base_url}/v1/cache/embeddings/clear", timeout=15.0)

    # Warmup requests (prime label embeddings, HTTP pool, GPU clocks / CPU thread pool)
    warmup_urls = [r["url"] for r in records[: max(1, min(warmup_count, len(records)))]]
    t_warm0 = time.perf_counter()
    for wu in warmup_urls:
        client.post(
            f"{api_base_url}/v1/classify/url",
            json={
                "image_url": wu,
                "labels": CATEGORIES,
                "top_k": len(CATEGORIES),
                "use_embedding_cache": False,
            },
            timeout=30.0,
        )
    warmup_elapsed_ms = (time.perf_counter() - t_warm0) * 1000.0
    print(f"  预热完成 ({len(warmup_urls)} 张样本, 耗时 {warmup_elapsed_ms:.1f} ms，不计入正式统计)")

    # Main full-dataset sequential single-image benchmark
    total_n = len(records)
    per_image_map: dict[int, dict[str, Any]] = {}
    client_latencies: list[float] = []
    server_totals: list[float] = []
    server_computes: list[float] = []
    stage_fetch: list[float] = []
    stage_decode: list[float] = []
    stage_preprocess: list[float] = []
    stage_vision: list[float] = []
    stage_text: list[float] = []
    stage_match: list[float] = []

    per_cat_client_ms: dict[str, list[float]] = defaultdict(list)
    per_cat_server_ms: dict[str, list[float]] = defaultdict(list)
    per_cat_vision_ms: dict[str, list[float]] = defaultdict(list)
    per_cat_scores: dict[str, list[float]] = defaultdict(list)
    per_cat_unknowns: Counter[str] = Counter()
    per_cat_total: Counter[str] = Counter()
    per_cat_succeeded: Counter[str] = Counter()
    per_cat_correct: Counter[str] = Counter()
    per_cat_top2_correct: Counter[str] = Counter()

    confusion: dict[str, dict[str, int]] = {
        true_c: {pred_c: 0 for pred_c in CATEGORIES} for true_c in CATEGORIES
    }
    formats_counter: Counter[str] = Counter()
    decoder_tier_counter: Counter[str] = Counter()
    misclassified: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []

    fastest_sample: dict[str, Any] | None = None
    slowest_sample: dict[str, Any] | None = None
    fastest_server_sample: dict[str, Any] | None = None
    slowest_server_sample: dict[str, Any] | None = None

    started_at = datetime.now().isoformat(timespec="seconds")
    wall_t0 = time.perf_counter()

    for idx, rec in enumerate(records, start=1):
        rec_id = rec["id"]
        url = rec["url"]
        true_label = rec["true_label"]
        filename = rec["filename"]
        per_cat_total[true_label] += 1

        req_t0 = time.perf_counter()
        try:
            resp = client.post(
                f"{api_base_url}/v1/classify/url",
                json={
                    "image_url": url,
                    "labels": CATEGORIES,
                    "top_k": len(CATEGORIES),
                    "use_embedding_cache": False,
                },
                timeout=30.0,
            )
            client_ms = (time.perf_counter() - req_t0) * 1000.0
            if resp.status_code != 200:
                errors.append(
                    {
                        "id": rec_id,
                        "url": url,
                        "filename": filename,
                        "true_label": true_label,
                        "status_code": resp.status_code,
                        "error": resp.text[:300],
                        "client_ms": round(client_ms, 3),
                    }
                )
                continue

            data = resp.json()
            preds = data.get("predictions") or []
            if not preds:
                errors.append(
                    {
                        "id": rec_id,
                        "url": url,
                        "filename": filename,
                        "true_label": true_label,
                        "status_code": 200,
                        "error": "Empty predictions returned",
                        "client_ms": round(client_ms, 3),
                    }
                )
                continue

            top1 = preds[0]
            pred_label = str(top1["name"])
            top1_score = float(top1["score"])
            top2_names = [str(p["name"]) for p in preds[:2]]
            is_correct = pred_label == true_label
            is_top2 = true_label in top2_names
            is_unknown = bool(data.get("is_unknown", False))
            lat = data.get("latency_ms") or {}
            img_meta = data.get("image_meta") or {}

            s_total = float(lat.get("total", client_ms))
            s_compute = float(lat.get("compute", 0.0))
            s_fetch = float(lat.get("fetch", 0.0))
            s_decode = float(lat.get("decode", 0.0))
            s_pre = float(lat.get("preprocess", 0.0))
            s_vision = float(lat.get("vision", 0.0))
            s_text = float(lat.get("text", 0.0))
            s_match = float(lat.get("match", 0.0))

            client_latencies.append(client_ms)
            server_totals.append(s_total)
            server_computes.append(s_compute)
            stage_fetch.append(s_fetch)
            stage_decode.append(s_decode)
            stage_preprocess.append(s_pre)
            stage_vision.append(s_vision)
            stage_text.append(s_text)
            stage_match.append(s_match)

            per_cat_succeeded[true_label] += 1
            per_cat_client_ms[true_label].append(client_ms)
            per_cat_server_ms[true_label].append(s_total)
            per_cat_vision_ms[true_label].append(s_vision)
            per_cat_scores[true_label].append(top1_score)
            if is_unknown:
                per_cat_unknowns[true_label] += 1
            if is_correct:
                per_cat_correct[true_label] += 1
            if is_top2:
                per_cat_top2_correct[true_label] += 1

            if true_label in confusion and pred_label in confusion[true_label]:
                confusion[true_label][pred_label] += 1

            if img_meta:
                formats_counter[str(img_meta.get("format", "UNKNOWN"))] += 1
                decoder_tier_counter[str(img_meta.get("decoder_tier", "unknown"))] += 1

            sample_compact = {
                "id": rec_id,
                "url": url,
                "filename": filename,
                "true_label": true_label,
                "pred_label": pred_label,
                "correct": is_correct,
                "is_unknown": is_unknown,
                "top1_score": round(top1_score, 6),
                "top3": [
                    {
                        "name": str(p["name"]),
                        "score": round(float(p["score"]), 6),
                        "raw_cosine": round(float(p.get("raw_cosine", 0.0)), 5),
                    }
                    for p in preds[:3]
                ],
                "client_ms": round(client_ms, 3),
                "server_total_ms": round(s_total, 3),
                "fetch_ms": round(s_fetch, 3),
                "decode_ms": round(s_decode, 3),
                "preprocess_ms": round(s_pre, 3),
                "vision_ms": round(s_vision, 3),
                "match_ms": round(s_match, 3),
                "format": img_meta.get("format"),
                "width": img_meta.get("width"),
                "height": img_meta.get("height"),
                "bytes_size": img_meta.get("bytes_size"),
                "decoder_tier": img_meta.get("decoder_tier"),
            }
            per_image_map[rec_id] = sample_compact

            if fastest_sample is None or client_ms < fastest_sample["client_ms"]:
                fastest_sample = sample_compact
            if slowest_sample is None or client_ms > slowest_sample["client_ms"]:
                slowest_sample = sample_compact
            if fastest_server_sample is None or s_total < fastest_server_sample["server_total_ms"]:
                fastest_server_sample = sample_compact
            if slowest_server_sample is None or s_total > slowest_server_sample["server_total_ms"]:
                slowest_server_sample = sample_compact

            if not is_correct:
                misclassified.append(sample_compact)

        except Exception as exc:
            client_ms = (time.perf_counter() - req_t0) * 1000.0
            errors.append(
                {
                    "id": rec_id,
                    "url": url,
                    "filename": filename,
                    "true_label": true_label,
                    "status_code": None,
                    "error": str(exc),
                    "client_ms": round(client_ms, 3),
                }
            )

        if idx % progress_every == 0 or idx == total_n:
            elapsed = time.perf_counter() - wall_t0
            cur_acc = sum(per_cat_correct.values()) / max(sum(per_cat_succeeded.values()), 1) * 100.0
            cur_qps = idx / max(elapsed, 1e-6)
            print(
                f"  [{device.upper()}] {idx:4d}/{total_n} ({idx / total_n * 100:5.1f}%) | "
                f"耗时 {elapsed:6.1f}s | 速度 {cur_qps:5.1f} 张/秒 | 实时准确率 {cur_acc:5.2f}% | "
                f"失败 {len(errors)}"
            )

    wall_total_sec = time.perf_counter() - wall_t0
    finished_at = datetime.now().isoformat(timespec="seconds")

    # Supplementary Batch-64 Throughput Test (Cold, No Embedding Cache)
    batch_bench: dict[str, Any] = {}
    if batch_test_size > 0 and len(records) >= 8:
        # Stratified sample across the 5 categories
        by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in records:
            by_cat[r["true_label"]].append(r)
        batch_items: list[dict[str, str]] = []
        per_c = max(1, batch_test_size // len(CATEGORIES))
        for c in CATEGORIES:
            for r in by_cat[c][:per_c]:
                batch_items.append({"record_id": str(r["id"]), "image_url": r["url"]})
        # Fill remainder up to batch_test_size (max 64 per API schema)
        target_bs = min(64, batch_test_size, len(records))
        idx_extra = 0
        while len(batch_items) < target_bs and idx_extra < len(records):
            cand = records[idx_extra]
            if not any(it["record_id"] == str(cand["id"]) for it in batch_items):
                batch_items.append({"record_id": str(cand["id"]), "image_url": cand["url"]})
            idx_extra += 1

        tb0 = time.perf_counter()
        b_resp = client.post(
            f"{api_base_url}/v1/classify/batch-urls",
            json={
                "items": batch_items,
                "labels": CATEGORIES,
                "top_k": len(CATEGORIES),
                "use_embedding_cache": False,
            },
            timeout=120.0,
        )
        b_client_ms = (time.perf_counter() - tb0) * 1000.0
        if b_resp.status_code == 200:
            bd = b_resp.json()
            b_server_ms = float(bd.get("batch_total_ms", b_client_ms))
            b_succ = int(bd.get("succeeded", 0))
            batch_bench = {
                "batch_size": len(batch_items),
                "succeeded": b_succ,
                "failed": int(bd.get("failed", 0)),
                "client_total_ms": round(b_client_ms, 2),
                "server_total_ms": round(b_server_ms, 2),
                "amortized_client_ms_per_img": round(b_client_ms / max(b_succ, 1), 3),
                "amortized_server_ms_per_img": round(b_server_ms / max(b_succ, 1), 3),
                "throughput_qps": round(b_succ / max(b_client_ms / 1000.0, 1e-6), 2),
            }
            print(
                f"  [{device.upper()} 批量补充测试 Batch-{len(batch_items)}] "
                f"总耗时 {b_client_ms:.1f}ms | 摊薄 {batch_bench['amortized_client_ms_per_img']:.2f}ms/张 | "
                f"吞吐 {batch_bench['throughput_qps']:.1f} 张/秒"
            )

    # Aggregate classification metrics (overall & per-category Precision / Recall / F1)
    succeeded_total = sum(per_cat_succeeded.values())
    correct_total = sum(per_cat_correct.values())
    top2_correct_total = sum(per_cat_top2_correct.values())
    unknown_total = sum(per_cat_unknowns.values())
    overall_acc = (correct_total / max(succeeded_total, 1)) * 100.0
    overall_top2_acc = (top2_correct_total / max(succeeded_total, 1)) * 100.0

    per_category_metrics: list[dict[str, Any]] = []
    macro_p_sum = 0.0
    macro_r_sum = 0.0
    macro_f1_sum = 0.0
    weighted_f1_sum = 0.0

    for cat in CATEGORIES:
        tp = confusion[cat][cat]
        fn = sum(confusion[cat][p] for p in CATEGORIES if p != cat)
        fp = sum(confusion[t][cat] for t in CATEGORIES if t != cat)
        support = per_cat_succeeded[cat]
        recall = tp / max(tp + fn, 1)
        precision = tp / max(tp + fp, 1)
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        macro_p_sum += precision
        macro_r_sum += recall
        macro_f1_sum += f1
        weighted_f1_sum += f1 * support

        cat_client_stats = summarize_latencies(per_cat_client_ms[cat])
        cat_server_stats = summarize_latencies(per_cat_server_ms[cat])
        cat_vision_stats = summarize_latencies(per_cat_vision_ms[cat])
        avg_score = float(np.mean(per_cat_scores[cat])) if per_cat_scores[cat] else 0.0

        per_category_metrics.append(
            {
                "category": cat,
                "total": per_cat_total[cat],
                "succeeded": support,
                "failed": per_cat_total[cat] - support,
                "correct": tp,
                "incorrect": support - tp,
                "accuracy_pct": round(recall * 100.0, 2),
                "top2_accuracy_pct": round(per_cat_top2_correct[cat] / max(support, 1) * 100.0, 2),
                "precision_pct": round(precision * 100.0, 2),
                "recall_pct": round(recall * 100.0, 2),
                "f1_pct": round(f1 * 100.0, 2),
                "avg_top1_score": round(avg_score, 4),
                "unknown_count": per_cat_unknowns[cat],
                "unknown_rate_pct": round(per_cat_unknowns[cat] / max(support, 1) * 100.0, 2),
                "client_latency_ms": cat_client_stats,
                "server_latency_ms": cat_server_stats,
                "vision_latency_ms": cat_vision_stats,
            }
        )

    num_cats = len(CATEGORIES)
    macro_precision = macro_p_sum / num_cats * 100.0
    macro_recall = macro_r_sum / num_cats * 100.0
    macro_f1 = macro_f1_sum / num_cats * 100.0
    weighted_f1 = weighted_f1_sum / max(succeeded_total, 1) * 100.0

    # Top-10 slowest & fastest samples for outlier analysis
    all_samples_sorted_client = sorted(per_image_map.values(), key=lambda x: x["client_ms"])
    fastest_top5 = all_samples_sorted_client[:5]
    slowest_top10 = list(reversed(all_samples_sorted_client[-10:]))

    client_stats = summarize_latencies(client_latencies)
    server_total_stats = summarize_latencies(server_totals)
    server_compute_stats = summarize_latencies(server_computes)
    stage_stats = {
        "fetch": summarize_latencies(stage_fetch),
        "decode": summarize_latencies(stage_decode),
        "preprocess": summarize_latencies(stage_preprocess),
        "vision": summarize_latencies(stage_vision),
        "text": summarize_latencies(stage_text),
        "match": summarize_latencies(stage_match),
        "compute": server_compute_stats,
        "total": server_total_stats,
    }

    throughput_imgs_per_sec = succeeded_total / max(wall_total_sec, 1e-6)
    throughput_imgs_per_min = throughput_imgs_per_sec * 60.0

    mode_report: dict[str, Any] = {
        "device": device,
        "mode_label": mode_label,
        "runtime": runtime_info,
        "started_at": started_at,
        "finished_at": finished_at,
        "warmup_count": len(warmup_urls),
        "warmup_elapsed_ms": round(warmup_elapsed_ms, 2),
        "counts": {
            "total_images": total_n,
            "succeeded": succeeded_total,
            "failed": len(errors),
            "correct": correct_total,
            "incorrect": succeeded_total - correct_total,
            "top2_correct": top2_correct_total,
            "unknown_flagged": unknown_total,
        },
        "accuracy": {
            "overall_pct": round(overall_acc, 2),
            "top2_pct": round(overall_top2_acc, 2),
            "macro_precision_pct": round(macro_precision, 2),
            "macro_recall_pct": round(macro_recall, 2),
            "macro_f1_pct": round(macro_f1, 2),
            "weighted_f1_pct": round(weighted_f1, 2),
            "unknown_rate_pct": round(unknown_total / max(succeeded_total, 1) * 100.0, 2),
        },
        "speed": {
            "total_duration_sec": round(wall_total_sec, 3),
            "total_duration_ms": round(wall_total_sec * 1000.0, 2),
            "images_per_sec": round(throughput_imgs_per_sec, 2),
            "images_per_min": round(throughput_imgs_per_min, 1),
            "avg_ms_per_image_wall": round((wall_total_sec * 1000.0) / max(succeeded_total, 1), 3),
        },
        "client_latency_ms": client_stats,
        "server_latency_ms": server_total_stats,
        "stage_latency_ms": stage_stats,
        "per_category": per_category_metrics,
        "confusion_matrix": {
            "labels": CATEGORIES,
            "matrix": [[confusion[t][p] for p in CATEGORIES] for t in CATEGORIES],
        },
        "histogram_client_ms": build_histogram(
            client_latencies, [0, 10, 15, 20, 25, 30, 35, 40, 50, 60, 80, 100, 150]
        ),
        "histogram_vision_ms": build_histogram(
            stage_vision, [0, 2, 4, 6, 8, 10, 15, 20, 25, 30, 40, 60]
        ),
        "timeline_client_ms": build_timeline_series(client_latencies, max_points=100),
        "timeline_vision_ms": build_timeline_series(stage_vision, max_points=100),
        "formats": dict(formats_counter.most_common()),
        "decoder_tiers": dict(decoder_tier_counter.most_common()),
        "extremes": {
            "fastest_client": fastest_sample,
            "slowest_client": slowest_sample,
            "fastest_server": fastest_server_sample,
            "slowest_server": slowest_server_sample,
            "fastest_top5": fastest_top5,
            "slowest_top10": slowest_top10,
        },
        "batch_benchmark": batch_bench,
        "misclassified": sorted(misclassified, key=lambda x: -x["top1_score"]),
        "errors": errors,
    }
    return mode_report, per_image_map


def build_comparison(
    gpu_report: dict[str, Any],
    cpu_report: dict[str, Any],
    gpu_map: dict[int, dict[str, Any]],
    cpu_map: dict[int, dict[str, Any]],
) -> dict[str, Any]:
    """Compute GPU vs CPU deltas, speedup factors, and prediction consistency."""
    common_ids = sorted(set(gpu_map.keys()) & set(cpu_map.keys()))
    same_pred = 0
    both_correct = 0
    both_wrong = 0
    only_gpu_correct = 0
    only_cpu_correct = 0
    disagreements: list[dict[str, Any]] = []

    for rid in common_ids:
        g = gpu_map[rid]
        c = cpu_map[rid]
        if g["pred_label"] == c["pred_label"]:
            same_pred += 1
        else:
            disagreements.append(
                {
                    "id": rid,
                    "url": g["url"],
                    "filename": g["filename"],
                    "true_label": g["true_label"],
                    "gpu_pred": g["pred_label"],
                    "gpu_score": g["top1_score"],
                    "gpu_correct": g["correct"],
                    "cpu_pred": c["pred_label"],
                    "cpu_score": c["top1_score"],
                    "cpu_correct": c["correct"],
                    "gpu_client_ms": g["client_ms"],
                    "cpu_client_ms": c["client_ms"],
                }
            )
        if g["correct"] and c["correct"]:
            both_correct += 1
        elif not g["correct"] and not c["correct"]:
            both_wrong += 1
        elif g["correct"] and not c["correct"]:
            only_gpu_correct += 1
        else:
            only_cpu_correct += 1

    gpu_wall = gpu_report["speed"]["total_duration_sec"]
    cpu_wall = cpu_report["speed"]["total_duration_sec"]
    gpu_p50 = gpu_report["client_latency_ms"]["median"]
    cpu_p50 = cpu_report["client_latency_ms"]["median"]
    gpu_vis_p50 = gpu_report["stage_latency_ms"]["vision"]["median"]
    cpu_vis_p50 = cpu_report["stage_latency_ms"]["vision"]["median"]
    gpu_comp_p50 = gpu_report["stage_latency_ms"]["compute"]["median"]
    cpu_comp_p50 = cpu_report["stage_latency_ms"]["compute"]["median"]

    return {
        "common_samples": len(common_ids),
        "prediction_agreement_count": same_pred,
        "prediction_agreement_pct": round(same_pred / max(len(common_ids), 1) * 100.0, 2),
        "both_correct": both_correct,
        "both_wrong": both_wrong,
        "only_gpu_correct": only_gpu_correct,
        "only_cpu_correct": only_cpu_correct,
        "accuracy_diff_pct": round(
            gpu_report["accuracy"]["overall_pct"] - cpu_report["accuracy"]["overall_pct"], 2
        ),
        "e2e_speedup_x": round(cpu_wall / max(gpu_wall, 1e-6), 2),
        "median_latency_speedup_x": round(cpu_p50 / max(gpu_p50, 1e-6), 2),
        "compute_speedup_x": round(cpu_comp_p50 / max(gpu_comp_p50, 1e-6), 2),
        "vision_speedup_x": round(cpu_vis_p50 / max(gpu_vis_p50, 1e-6), 2),
        "time_saved_sec": round(cpu_wall - gpu_wall, 2),
        "disagreements": disagreements,
    }


def save_report_files(report: dict[str, Any], out_dir: Path) -> tuple[Path, Path]:
    """Write report_data.json and report_data.js (for direct file:// viewing without CORS)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "report_data.json"
    js_path = out_dir / "report_data.js"

    payload_str = json.dumps(report, ensure_ascii=False, indent=2)
    json_path.write_text(payload_str, encoding="utf-8")
    js_path.write_text(
        f"// Auto-generated by run_benchmark.py at {report['meta']['generated_at']}\n"
        f"window.__BENCHMARK_REPORT__ = {payload_str};\n",
        encoding="utf-8",
    )
    return json_path, js_path


def print_summary(report: dict[str, Any]) -> None:
    """Print an easy-to-read final comparison table in the terminal."""
    g = report["modes"]["cuda"]
    c = report["modes"]["cpu"]
    cmp_data = report["comparison"]

    print("\n" + "=" * 86)
    print("ClassifyAnything 图片分类接口测试报告汇总 (GPU vs CPU)")
    print("=" * 86)
    print(f"样本总数: {report['meta']['dataset']['total_urls']} 张 | 类别数: {len(CATEGORIES)} ({', '.join(CATEGORIES)})")
    print(f"{'指标':<24} | {'GPU (CUDA FP16)':>24} | {'CPU (OpenVINO INT8)':>24}")
    print("-" * 86)
    rows = [
        ("推理后端", g["runtime"]["runtime_backend"], c["runtime"]["runtime_backend"]),
        ("成功 / 失败", f"{g['counts']['succeeded']} / {g['counts']['failed']}", f"{c['counts']['succeeded']} / {c['counts']['failed']}"),
        ("总体准确率 (Top-1)", f"{g['accuracy']['overall_pct']:.2f}%", f"{c['accuracy']['overall_pct']:.2f}%"),
        ("Top-2 准确率", f"{g['accuracy']['top2_pct']:.2f}%", f"{c['accuracy']['top2_pct']:.2f}%"),
        ("Macro F1", f"{g['accuracy']['macro_f1_pct']:.2f}%", f"{c['accuracy']['macro_f1_pct']:.2f}%"),
        ("总体耗时 (秒)", f"{g['speed']['total_duration_sec']:.2f} s", f"{c['speed']['total_duration_sec']:.2f} s"),
        ("处理速度 (张/秒)", f"{g['speed']['images_per_sec']:.2f} img/s", f"{c['speed']['images_per_sec']:.2f} img/s"),
        ("单张平均耗时 (Client)", f"{g['client_latency_ms']['mean']:.2f} ms", f"{c['client_latency_ms']['mean']:.2f} ms"),
        ("单张中位数 P50 (Client)", f"{g['client_latency_ms']['median']:.2f} ms", f"{c['client_latency_ms']['median']:.2f} ms"),
        ("单张最小耗时 (Client)", f"{g['client_latency_ms']['min']:.2f} ms", f"{c['client_latency_ms']['min']:.2f} ms"),
        ("单张最大耗时 (Client)", f"{g['client_latency_ms']['max']:.2f} ms", f"{c['client_latency_ms']['max']:.2f} ms"),
        ("单张 P95 耗时 (Client)", f"{g['client_latency_ms']['p95']:.2f} ms", f"{c['client_latency_ms']['p95']:.2f} ms"),
        ("单张 P99 耗时 (Client)", f"{g['client_latency_ms']['p99']:.2f} ms", f"{c['client_latency_ms']['p99']:.2f} ms"),
        ("纯视觉推理 P50 (Vision)", f"{g['stage_latency_ms']['vision']['median']:.2f} ms", f"{c['stage_latency_ms']['vision']['median']:.2f} ms"),
        ("服务端总耗时 P50", f"{g['server_latency_ms']['median']:.2f} ms", f"{c['server_latency_ms']['median']:.2f} ms"),
    ]
    for label, gv, cv in rows:
        print(f"{label:<24} | {gv:>24} | {cv:>24}")
    print("-" * 86)
    print(
        f"端到端加速比: {cmp_data['e2e_speedup_x']}x | 纯视觉推理加速比: {cmp_data['vision_speedup_x']}x | "
        f"GPU/CPU 预测一致率: {cmp_data['prediction_agreement_pct']:.2f}% ({cmp_data['prediction_agreement_count']}/{cmp_data['common_samples']})"
    )
    print("\n各类别准确率明细:")
    print(f"{'类别':<14} | {'样本数':>6} | {'GPU准确率':>10} | {'CPU准确率':>10} | {'GPU中位耗时':>12} | {'CPU中位耗时':>12}")
    print("-" * 86)
    for gc, cc in zip(g["per_category"], c["per_category"], strict=True):
        print(
            f"{gc['category']:<14} | {gc['succeeded']:>6d} | "
            f"{gc['accuracy_pct']:>9.2f}% | {cc['accuracy_pct']:>9.2f}% | "
            f"{gc['client_latency_ms']['median']:>10.2f}ms | {cc['client_latency_ms']['median']:>10.2f}ms"
        )
    print("=" * 86)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark ClassifyAnything Image Classification API (GPU vs CPU) using MySQL image URLs"
    )
    parser.add_argument("--api-url", default=None, help="ClassifyAnything API base URL (auto-discovered if omitted)")
    parser.add_argument("--mysql-host", default=os.getenv("MYSQL_HOST", "127.0.0.1"))
    parser.add_argument("--mysql-port", type=int, default=int(os.getenv("MYSQL_PORT", "3306")))
    parser.add_argument("--mysql-user", default=os.getenv("MYSQL_USER", "root"))
    parser.add_argument("--mysql-password", default=os.getenv("MYSQL_PASSWORD", "admin789"))
    parser.add_argument("--mysql-db", default=os.getenv("MYSQL_DB", "image_classify"))
    parser.add_argument("--mysql-table", default=os.getenv("MYSQL_TABLE", "image_urls"))
    parser.add_argument("--mysql-column", default=os.getenv("MYSQL_COLUMN", "url"))
    parser.add_argument("--limit", type=int, default=0, help="Limit total images for quick dry-runs (0 = all)")
    parser.add_argument("--warmup", type=int, default=5, help="Warmup requests per mode (excluded from stats)")
    parser.add_argument("--batch-size", type=int, default=64, help="Supplementary batch-urls test size (<=64)")
    parser.add_argument("--trust-env", action="store_true", help="Honor OS HTTP_PROXY/HTTPS_PROXY (default: bypass proxy)")
    parser.add_argument(
        "--concurrency-levels",
        default="1,4,8,16,32",
        help="Comma-separated concurrency levels for GPU/CPU resource & bottleneck sweep",
    )
    parser.add_argument(
        "--concurrency-window",
        type=float,
        default=6.0,
        help="Minimum steady-state sampling window (seconds) per concurrency level",
    )
    parser.add_argument("--skip-concurrency", action="store_true", help="Skip concurrency & hardware resource benchmark")
    parser.add_argument(
        "--merge-existing-accuracy",
        action="store_true",
        help="Keep existing sequential accuracy data from output-dir/report_data.json and only run concurrency telemetry",
    )
    parser.add_argument("--output-dir", default=str(SCRIPT_DIR), help="Directory to write report_data.json/js")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)

    print("[1/4] 正在检测本机硬件与运行中的图片分类 API ...")
    hw = detect_hardware_info()
    api_base_url, ready_info = discover_api_base_url(args.api_url, trust_env=args.trust_env)
    original_device = str(ready_info.get("active_device", "cuda"))
    available_devices = list(ready_info.get("available_devices", []))
    print(f"  API 地址: {api_base_url}")
    print(f"  模型: {ready_info.get('model_id')} | 当前设备: {original_device} | 可用设备: {available_devices}")
    print(f"  CPU: {hw['cpu_name']} ({hw['cpu_logical_cores']} 逻辑核心)")
    print(f"  GPU: {hw['gpu_name']} ({hw['gpu_memory_total_mib']} MiB)")

    if "cuda" not in available_devices or "cpu" not in available_devices:
        raise RuntimeError(
            f"当前服务端可用设备为 {available_devices}，无法同时执行 GPU(cuda) 与 CPU(cpu) 双模式测试。"
        )

    print(
        f"\n[2/4] 正在从 MySQL ({args.mysql_host}:{args.mysql_port}/{args.mysql_db}.{args.mysql_table}.{args.mysql_column}) 读取图片 URL ..."
    )
    records = fetch_image_urls_from_mysql(
        host=args.mysql_host,
        port=args.mysql_port,
        user=args.mysql_user,
        password=args.mysql_password,
        database=args.mysql_db,
        table=args.mysql_table,
        url_column=args.mysql_column,
        limit=args.limit if args.limit > 0 else None,
    )
    if not records:
        raise RuntimeError("MySQL 表中未读取到任何图片 URL！")

    cat_dist = Counter(r["true_label"] for r in records)
    print(f"  成功读取 {len(records)} 条图片 URL，各类别数量分布:")
    for cat in CATEGORIES:
        print(f"    - {cat}: {cat_dist.get(cat, 0)} 张")
    unknown_cats = {k: v for k, v in cat_dist.items() if k not in CATEGORY_SET}
    if unknown_cats:
        print(f"  [注意] 发现未在预设 5 类中的目录标签: {unknown_cats}")

    print("\n[3/5] 开始执行 GPU 显卡模式与 CPU 模式双轮全量准确率与单图耗时测试 ...")
    existing_json_path = out_dir / "report_data.json"
    concurrency_levels = [
        int(x.strip()) for x in str(args.concurrency_levels).split(",") if x.strip().isdigit() and int(x.strip()) > 0
    ] or [1, 4, 8, 16, 32]

    limits = httpx.Limits(max_connections=16, max_keepalive_connections=8)
    concurrency_report: dict[str, Any] | None = None
    with httpx.Client(limits=limits, timeout=60.0, trust_env=args.trust_env) as client:
        try:
            if args.merge_existing_accuracy and existing_json_path.is_file():
                prev = json.loads(existing_json_path.read_text(encoding="utf-8"))
                gpu_report = prev["modes"]["cuda"]
                cpu_report = prev["modes"]["cpu"]
                comparison = prev["comparison"]
                print(
                    f"  已复用现有全量准确率基线 ({existing_json_path.name}, "
                    f"GPU={gpu_report['accuracy']['overall_pct']}%, CPU={cpu_report['accuracy']['overall_pct']}%)"
                )
            else:
                gpu_report, gpu_map = run_mode_benchmark(
                    client,
                    api_base_url,
                    "cuda",
                    records,
                    warmup_count=args.warmup,
                    batch_test_size=args.batch_size,
                )
                cpu_report, cpu_map = run_mode_benchmark(
                    client,
                    api_base_url,
                    "cpu",
                    records,
                    warmup_count=args.warmup,
                    batch_test_size=args.batch_size,
                )
                comparison = build_comparison(gpu_report, cpu_report, gpu_map, cpu_map)

            if not args.skip_concurrency:
                print("\n[4/5] 开始执行真实并发压测、GPU 显存/利用率瓶颈定位与 CPU 资源监控 ...")
                failed_ids = {
                    int(e["id"])
                    for e in (gpu_report.get("errors") or []) + (cpu_report.get("errors") or [])
                    if e.get("id") is not None
                }
                concurrency_report = run_concurrency_suite(
                    api_base_url=api_base_url,
                    records=records,
                    categories=CATEGORIES,
                    failed_ids=failed_ids,
                    concurrency_levels=concurrency_levels,
                    window_sec=args.concurrency_window,
                    trust_env=args.trust_env,
                )
        finally:
            # Restore original active device so the running server stays in its initial state
            try:
                client.post(
                    f"{api_base_url}/v1/runtime/device",
                    json={"device": original_device},
                    timeout=60.0,
                )
                print(f"\n  已将服务端推理设备恢复至初始状态: {original_device}")
            except Exception:
                pass

    print("\n[5/5] 正在汇总对比数据并写入测试报告文件 ...")
    full_report: dict[str, Any] = {
        "meta": {
            "report_title": "ClassifyAnything 图片分类接口测试报告（GPU vs CPU）",
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "api_base_url": api_base_url,
            "endpoint": "/v1/classify/url",
            "batch_endpoint": "/v1/classify/batch-urls",
            "model_id": ready_info.get("model_id", "siglip2-base-patch32-256"),
            "scoring_mode": ready_info.get("scoring_mode", "sigmoid"),
            "use_embedding_cache": False,
            "categories": CATEGORIES,
            "hardware": hw,
            "mysql": {
                "host": args.mysql_host,
                "port": args.mysql_port,
                "database": args.mysql_db,
                "table": args.mysql_table,
                "column": args.mysql_column,
                "user": args.mysql_user,
            },
            "dataset": {
                "total_urls": len(records),
                "category_counts": {c: cat_dist.get(c, 0) for c in CATEGORIES},
            },
        },
        "modes": {
            "cuda": gpu_report,
            "cpu": cpu_report,
        },
        "comparison": comparison,
        "concurrency_benchmark": concurrency_report,
    }

    json_path, js_path = save_report_files(full_report, out_dir)
    print_summary(full_report)
    print(f"\n报告数据已生成:\n  - JSON: {json_path}\n  - JS  : {js_path}")
    print(f"打开前端页面查看可视化报告: {out_dir / 'benchmark-report.html'}")


if __name__ == "__main__":
    try:
        main()
    except PermissionError as exc:
        print(f"\n[认证失败] {exc}", file=sys.stderr)
        sys.exit(2)
    except Exception as exc:
        print(f"\n[测试终止] {exc}", file=sys.stderr)
        sys.exit(1)
