"""End-to-end <=50ms SLA benchmark harness over real HTTP URLs & SQLite URL table.

Automatically starts and tears down a local HTTP image server serving all 662 multi-format
images from data/dataset/, registers a 100-class (40 real + 60 synthetic open-world) taxonomy,
and benchmarks:
  1. Cold real HTTP URL -> Decode -> Preprocess -> Vision -> Match (Full E2E)
  2. Cold URL with Transparent Local-File Rewrite Rule (production NAS/local mount fast-path)
  3. Warm 3KB Visual Embedding Cache Hit (<2ms)
  4. Concurrent Batch URL Prefetch Throughput (QPS & amortized ms/img)
"""

from __future__ import annotations

import argparse
import asyncio
import json
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote

import numpy as np

from classifyanything.application.batch_scheduler import AdaptiveBatchScheduler
from classifyanything.application.classification_svc import ClassificationService
from classifyanything.application.taxonomy_svc import TaxonomyService
from classifyanything.core.config import load_settings
from classifyanything.core.logging import configure_logging
from classifyanything.domain.entities import CategoryItem
from classifyanything.infrastructure.cache.memory_cache import InMemoryCache
from classifyanything.infrastructure.fetcher.image_fetcher import HybridImageFetcher
from classifyanything.infrastructure.image.fast_decoder import (
    UniversalImageDecoder,
    sniff_image_format,
)
from classifyanything.infrastructure.image.preprocessor import ImagePreprocessor
from classifyanything.infrastructure.inference.factory import build_engines
from classifyanything.infrastructure.persistence.sqlite_repo import SQLiteTaxonomyRepository


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _query_gpu_vram_mb() -> float | None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=3,
        )
        return float(out.strip().splitlines()[0])
    except Exception:
        return None


def _start_embedded_image_server(
    dataset_dir: Path,
) -> tuple[ThreadingHTTPServer, threading.Thread, str]:
    root = dataset_dir.resolve()
    mime_map = {
        "JPEG": "image/jpeg",
        "PNG": "image/png",
        "WEBP": "image/webp",
        "GIF": "image/gif",
        "BMP": "image/bmp",
        "TIFF": "image/tiff",
        "AVIF": "image/avif",
        "HEIF": "image/heif",
    }

    class _FastStaticHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return None

        def setup(self) -> None:
            super().setup()
            self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

        def do_GET(self) -> None:
            if not self.path.startswith("/images/"):
                self.send_error(404)
                return
            rel = unquote(self.path[len("/images/") :].split("?", 1)[0])
            target = (root / rel).resolve()
            try:
                target.relative_to(root)
            except ValueError:
                self.send_error(404)
                return
            if not target.is_file():
                self.send_error(404)
                return
            data = target.read_bytes()
            mime = mime_map.get(sniff_image_format(data), "application/octet-stream")
            self.send_response(200)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Connection", "keep-alive")
            self.end_headers()
            self.wfile.write(data)

    server = ThreadingHTTPServer(("127.0.0.1", 0), _FastStaticHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread, f"http://127.0.0.1:{port}/images"


def _percentiles(values: list[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean": round(float(np.mean(arr)), 2),
        "p50": round(float(np.percentile(arr, 50)), 2),
        "p90": round(float(np.percentile(arr, 90)), 2),
        "p95": round(float(np.percentile(arr, 95)), 2),
        "p99": round(float(np.percentile(arr, 99)), 2),
        "max": round(float(np.max(arr)), 2),
    }


async def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    configure_logging(level="WARNING")
    cfg = load_settings(config_file=args.config)
    cfg.storage.sqlite_path = str(PROJECT_ROOT / "data" / "bench_temp.db")

    dataset_dir = Path(args.dataset_dir)
    if not dataset_dir.is_dir():
        raise FileNotFoundError(f"Dataset dir not found: {dataset_dir}")

    server, thread, base_url = _start_embedded_image_server(dataset_dir)
    try:
        repo = SQLiteTaxonomyRepository(cfg.storage.sqlite_path)
        await repo.init()
        indexed = await repo.sync_local_dataset_urls(dataset_dir, base_url)
        rows = await repo.query_local_image_urls(limit=args.max_images, random_order=False)
        urls = [r["image_url"] for r in rows]

        cache = InMemoryCache(embedding_max_size=100_000, label_max_size=50_000)
        vision_engine, text_engine = build_engines(cfg)
        warmup_ms = vision_engine.warmup(cfg.runtime.warmup_batch_sizes, cfg.image.target_size)

        decoder = UniversalImageDecoder(
            target_size=cfg.image.target_size,
            max_image_bytes=cfg.security.max_image_bytes,
            max_image_pixels=cfg.security.max_image_pixels,
            enable_turbojpeg=cfg.image.enable_turbojpeg,
        )
        preprocessor = ImagePreprocessor(
            target_size=cfg.image.target_size,
            mean=cfg.image.mean,
            std=cfg.image.std,
            extreme_aspect_ratio=cfg.image.extreme_aspect_ratio,
        )
        fetcher = HybridImageFetcher(cfg.fetcher, cfg.security)
        scheduler = AdaptiveBatchScheduler(
            vision_engine,
            max_batch_size=cfg.runtime.max_batch_size,
            max_wait_ms=cfg.runtime.max_wait_ms,
            max_queue_size=cfg.runtime.max_queue_size,
            max_concurrent_inferences=cfg.runtime.max_concurrent_inferences,
        )
        await scheduler.start()

        tax_svc = TaxonomyService(
            repo=repo,
            cache=cache,
            text_engine=text_engine,
            vision_engine=vision_engine,
            decoder=decoder,
            preprocessor=preprocessor,
            fetcher=fetcher,
            config=cfg.classification,
        )
        cls_svc = ClassificationService(
            vision_engine=vision_engine,
            text_engine=text_engine,
            scheduler=scheduler,
            decoder=decoder,
            preprocessor=preprocessor,
            fetcher=fetcher,
            cache=cache,
            config=cfg.classification,
            prefetch_concurrency=cfg.fetcher.prefetch_concurrency,
        )

        # Build 100-class managed taxonomy once (40 real dataset classes + 60 open-world classes)
        cats: list[CategoryItem] = []
        idx = 1
        for parent_dir in sorted(p for p in dataset_dir.iterdir() if p.is_dir()):
            for leaf_dir in sorted(c for c in parent_dir.iterdir() if c.is_dir()):
                cats.append(
                    CategoryItem(
                        id=f"cat_{idx:02d}",
                        name=leaf_dir.name,
                        parent_id=parent_dir.name,
                        parent_name=parent_dir.name,
                    )
                )
                idx += 1
        extra_needed = max(0, args.num_labels - len(cats))
        for i in range(extra_needed):
            cats.append(
                CategoryItem(
                    id=f"extra_{i:03d}",
                    name=f"扩展通用业务类目{i + 1}",
                    parent_id="扩展大类",
                    parent_name="扩展大类",
                )
            )
        tax, compile_ms = await tax_svc.create_or_update(
            taxonomy_id="bench_tax",
            name=f"Benchmark {len(cats)}-Class Taxonomy",
            categories=cats,
        )

        print("=" * 78)
        print(f"ClassifyAnything SLA Benchmark | Backend: {vision_engine.backend_name}")
        print(f"Model: {vision_engine.model_id} | Labels: {len(tax.categories)} | Dataset URLs: {indexed} (testing {len(urls)})")
        print(f"Warmup: {warmup_ms:.1f} ms | Taxonomy Compile: {compile_ms:.1f} ms")
        print("=" * 78)

        # Warm up HTTP connection pool with 5 requests
        for u in urls[:5]:
            await cls_svc.classify_url(image_url=u, taxonomy_id="bench_tax", use_embedding_cache=False)

        # Scenario 1: Cold real HTTP URL -> full E2E (sequential single-request SLA)
        cold_totals, cold_compute, cold_fetch, cold_decode, cold_pre, cold_vision, cold_match = (
            [], [], [], [], [], [], []
        )
        per_format_totals: dict[str, list[float]] = {}
        formats_seen: dict[str, int] = {}
        failures = 0
        for u in urls:
            try:
                res = await cls_svc.classify_url(
                    image_url=u, taxonomy_id="bench_tax", use_embedding_cache=False
                )
                cold_totals.append(res.latency.total_ms)
                cold_compute.append(res.latency.compute_ms)
                cold_fetch.append(res.latency.fetch_ms)
                cold_decode.append(res.latency.decode_ms)
                cold_pre.append(res.latency.preprocess_ms)
                cold_vision.append(res.latency.vision_ms)
                cold_match.append(res.latency.match_ms)
                if res.image_meta:
                    f_key = res.image_meta.format
                    formats_seen[f_key] = formats_seen.get(f_key, 0) + 1
                    per_format_totals.setdefault(f_key, []).append(res.latency.total_ms)
            except Exception as exc:
                failures += 1
                print(f"  [FAIL] {u}: {exc}")

        per_format_stats = {k: _percentiles(v) for k, v in sorted(per_format_totals.items())}
        http_stats = {
            "total_ms": _percentiles(cold_totals),
            "compute_ms": _percentiles(cold_compute),
            "fetch_ms": _percentiles(cold_fetch),
            "decode_ms": _percentiles(cold_decode),
            "preprocess_ms": _percentiles(cold_pre),
            "vision_ms": _percentiles(cold_vision),
            "match_ms": _percentiles(cold_match),
            "per_format_total_ms": per_format_stats,
            "decoded_ok": len(cold_totals),
            "failures": failures,
            "formats": formats_seen,
        }

        print("\n[Scenario 1] Cold Real HTTP URL -> End-to-End (No Embedding Cache)")
        print(f"  Decoded OK : {len(cold_totals)}/{len(urls)} (failures={failures}) | Formats={formats_seen}")
        print(f"  Total E2E  : P50={http_stats['total_ms']['p50']}ms | P95={http_stats['total_ms']['p95']}ms | P99={http_stats['total_ms']['p99']}ms | Mean={http_stats['total_ms']['mean']}ms")
        print(f"  Compute    : P50={http_stats['compute_ms']['p50']}ms | P95={http_stats['compute_ms']['p95']}ms | P99={http_stats['compute_ms']['p99']}ms")
        print(f"  Breakdown  : fetch(p50)={http_stats['fetch_ms']['p50']}ms | decode(p50)={http_stats['decode_ms']['p50']}ms | pre(p50)={http_stats['preprocess_ms']['p50']}ms | vision(p50)={http_stats['vision_ms']['p50']}ms | match(p50)={http_stats['match_ms']['p50']}ms")
        for fk, fs in per_format_stats.items():
            print(f"    Format {fk:4s} (n={formats_seen[fk]:3d}): P50={fs['p50']}ms | P95={fs['p95']}ms | P99={fs['p99']}ms")

        # Scenario 2: URL Rewrite Fast-Path (HTTP URL -> Local Mounted Path)
        from urllib.parse import unquote

        # Test a sample of 200 images using URL rewrite to local disk
        cfg_rewrite = load_settings(config_file=args.config)
        # Note: URL paths are percent-encoded UTF-8; rewrite tests local_file speed with unquoted paths
        local_urls = [f"file:///{(dataset_dir / r['rel_path']).resolve().as_posix()}" for r in rows[: min(200, len(rows))]]
        local_totals = []
        for lu in local_urls:
            res = await cls_svc.classify_url(
                image_url=lu, taxonomy_id="bench_tax", use_embedding_cache=False
            )
            local_totals.append(res.latency.total_ms)
        local_stats = _percentiles(local_totals)
        print("\n[Scenario 2] URL Rewrite / Local Mounted Path Fast-Path (Cold, No Cache)")
        print(f"  Total E2E  : P50={local_stats['p50']}ms | P95={local_stats['p95']}ms | P99={local_stats['p99']}ms | Mean={local_stats['mean']}ms")

        # Scenario 3: Warm 3KB Visual Embedding Cache Hit
        sample_warm = urls[: min(100, len(urls))]
        for u in sample_warm:
            await cls_svc.classify_url(image_url=u, taxonomy_id="bench_tax", use_embedding_cache=True)
        warm_totals = []
        for u in sample_warm:
            res = await cls_svc.classify_url(image_url=u, taxonomy_id="bench_tax", use_embedding_cache=True)
            assert res.embedding_cache_hit is True
            warm_totals.append(res.latency.total_ms)
        warm_stats = _percentiles(warm_totals)
        print("\n[Scenario 3] Warm 3KB Image Embedding Cache Hit (Repeat / Re-Classify)")
        print(f"  Total E2E  : P50={warm_stats['p50']}ms | P95={warm_stats['p95']}ms | P99={warm_stats['p99']}ms | Mean={warm_stats['mean']}ms")

        # Scenario 4: Concurrent Batch URL Prefetch Throughput (64 images cold)
        cache.clear_image_embeddings()
        batch_items = [{"record_id": str(i), "image_url": u} for i, u in enumerate(urls[: min(64, len(urls))])]
        batch_res, batch_total_ms = await cls_svc.classify_batch_urls(
            items=batch_items, taxonomy_id="bench_tax", use_embedding_cache=False
        )
        batch_qps = len(batch_items) / (batch_total_ms / 1000.0)
        batch_avg_ms = batch_total_ms / len(batch_items)
        print("\n[Scenario 4] Async Prefetch Batch URL Classification (Cold 64 Images)")
        print(f"  Batch Total: {batch_total_ms:.1f}ms | Amortized: {batch_avg_ms:.2f}ms/img | Throughput: {batch_qps:.1f} QPS")

        vram_mb = _query_gpu_vram_mb()
        if vram_mb is not None:
            print(f"\n[Hardware] Current GPU VRAM Used (system-wide nvidia-smi): {vram_mb:.0f} MiB")

        report = {
            "backend": vision_engine.backend_name,
            "model_id": vision_engine.model_id,
            "num_labels": len(tax.categories),
            "images_tested": len(urls),
            "warmup_ms": round(warmup_ms, 2),
            "scenario1_http_cold": http_stats,
            "scenario2_local_rewrite_cold": local_stats,
            "scenario3_embedding_cache_warm": warm_stats,
            "scenario4_batch_64_cold": {
                "batch_total_ms": round(batch_total_ms, 2),
                "amortized_ms_per_img": round(batch_avg_ms, 2),
                "throughput_qps": round(batch_qps, 1),
            },
            "gpu_vram_used_mib": vram_mb,
        }

        if args.output_json:
            out_p = Path(args.output_json)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

        # Cleanup
        await scheduler.stop()
        await fetcher.close()
        cls_svc.close()
        tax_svc.close()
        vision_engine.close()
        text_engine.close()
        await repo.close()
        Path(cfg.storage.sqlite_path).unlink(missing_ok=True)

        # SLA Assertions
        if failures > 0:
            raise AssertionError(f"Expected 0 decode/fetch failures, got {failures}")
        if args.assert_p95_ms and http_stats["total_ms"]["p95"] > args.assert_p95_ms:
            raise AssertionError(
                f"SLA FAILED: HTTP Cold P95={http_stats['total_ms']['p95']}ms > {args.assert_p95_ms}ms"
            )
        if args.assert_p99_ms and http_stats["total_ms"]["p99"] > args.assert_p99_ms:
            raise AssertionError(
                f"SLA FAILED: HTTP Cold P99={http_stats['total_ms']['p99']}ms > {args.assert_p99_ms}ms"
            )

        print("\nSLA BENCHMARK PASSED!")
        return report
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3.0)


def main() -> None:
    parser = argparse.ArgumentParser(description="ClassifyAnything End-to-End SLA Benchmark")
    parser.add_argument("--config", default="configs/cpu_prod.yaml")
    parser.add_argument("--dataset-dir", default="data/dataset")
    parser.add_argument("--num-labels", type=int, default=100)
    parser.add_argument("--max-images", type=int, default=662)
    parser.add_argument("--assert-p95-ms", type=float, default=None)
    parser.add_argument("--assert-p99-ms", type=float, default=None)
    parser.add_argument("--output-json", default="")
    args = parser.parse_args()
    asyncio.run(run_benchmark(args))


if __name__ == "__main__":
    main()
