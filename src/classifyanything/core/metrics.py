"""Prometheus observability metrics for stage-level SLA monitoring."""

from __future__ import annotations

from prometheus_client import Counter, Gauge, Histogram

LATENCY_BUCKETS_MS = (
    0.5,
    1.0,
    2.0,
    4.0,
    6.0,
    8.0,
    10.0,
    15.0,
    20.0,
    25.0,
    30.0,
    35.0,
    40.0,
    45.0,
    50.0,
    75.0,
    100.0,
    200.0,
    500.0,
)

CLASSIFY_REQUESTS_TOTAL = Counter(
    "classifyanything_requests_total",
    "Total classification requests handled",
    labelnames=("endpoint", "status", "backend", "cache_hit"),
)

STAGE_LATENCY_MS = Histogram(
    "classifyanything_stage_latency_ms",
    "Per-stage classification latency in milliseconds",
    labelnames=("stage", "backend"),
    buckets=LATENCY_BUCKETS_MS,
)

IMAGE_FORMAT_TOTAL = Counter(
    "classifyanything_image_format_total",
    "Decoded image format distribution",
    labelnames=("format", "decoder_tier"),
)

FILE_RESULTS_REUSED_TOTAL = Counter(
    "classifyanything_file_results_reused_total",
    "Upload requests served by SHA-256 verified result reuse",
    labelnames=("backend",),
)

BATCH_SIZE_HISTOGRAM = Histogram(
    "classifyanything_batch_size",
    "Actual vision inference batch sizes executed",
    labelnames=("backend",),
    buckets=(1, 2, 4, 8, 16, 32),
)

EMBEDDING_CACHE_SIZE = Gauge(
    "classifyanything_embedding_cache_entries",
    "Current entries stored in L1 3KB image embedding cache",
)

TAXONOMY_CACHE_COUNT = Gauge(
    "classifyanything_taxonomies_loaded",
    "Number of compiled taxonomies resident in L1 RAM",
)

INFLIGHT_QUEUE_DEPTH = Gauge(
    "classifyanything_inflight_queue_depth",
    "Current queued items awaiting vision inference",
)
