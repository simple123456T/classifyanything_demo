"""Data-plane hot-path classification service (<50ms E2E SLA)."""

from __future__ import annotations

import asyncio
import hashlib
import time
import uuid
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from copy import copy
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from classifyanything.application.batch_scheduler import AdaptiveBatchScheduler
from classifyanything.application.fixed_roots import BACKEND, MODEL_ID, ROOTS, FixedRootsClassifier
from classifyanything.core.config import ClassificationConfig
from classifyanything.core.exceptions import (
    ModelNotReadyError,
    TaxonomyNotFoundError,
    ValidationError,
)
from classifyanything.core.metrics import (
    CLASSIFY_REQUESTS_TOTAL,
    FILE_RESULTS_REUSED_TOTAL,
    IMAGE_FORMAT_TOTAL,
    STAGE_LATENCY_MS,
)
from classifyanything.domain.background import background_stats, load_background
from classifyanything.domain.entities import (
    CategoryItem,
    ClassificationResult,
    CompiledTaxonomy,
    ImageMeta,
    LatencyBreakdown,
)
from classifyanything.domain.feedback import Feedback
from classifyanything.domain.math_ops import (
    build_label_prompts,
    l2_normalize,
    score_and_rank,
)
from classifyanything.domain.ports import (
    CachePort,
    ImageFetcherPort,
    TextEnginePort,
    VisionEnginePort,
)
from classifyanything.domain.semantics import load_hints, resolve_hints
from classifyanything.infrastructure.image.fast_decoder import UniversalImageDecoder
from classifyanything.infrastructure.image.preprocessor import ImagePreprocessor

FileReuseKey = tuple[str, bytes, tuple[str, ...], float | None, bool, int, bool]
FILE_REUSE_CAPACITY = 32
MAX_REUSABLE_LABEL_CHARS = 8192


def _sha256_hex(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _load_calibration(path: Path | None) -> dict[str, tuple[np.ndarray, float]]:
    if path is None or not path.is_file():
        return {}
    with np.load(path, allow_pickle=False) as data:
        names, weights, bias = data["names"], data["weights"], data["bias"]
        if weights.shape != (len(names), 768) or bias.shape != (len(names),):
            raise ValueError("Invalid SigLIP2 compact calibration dimensions")
        if not np.isfinite(weights).all() or not np.isfinite(bias).all():
            raise ValueError("Non-finite compact calibration coefficients")
        return {
            str(name): (row, float(offset))
            for name, row, offset in zip(names, weights, bias, strict=True)
        }


class ClassificationService:
    """High-throughput, low-latency image classification orchestrator.

    Supports:
    - Managed Taxonomy Mode (taxonomy_id -> 0ms L1 matrix lookup)
    - Ad-Hoc Labels Mode (labels[] -> L1 per-label LRU + concurrent dual-tower hiding on cold miss)
    - 3KB Image Embedding Cache (url_hash -> <1.5ms re-classification across any taxonomy)
    - Async Prefetch Batch URL Classification (producer-consumer I/O overlap)
    """

    def __init__(
        self,
        *,
        vision_engine: VisionEnginePort,
        text_engine: TextEnginePort,
        scheduler: AdaptiveBatchScheduler,
        decoder: UniversalImageDecoder,
        preprocessor: ImagePreprocessor,
        fetcher: ImageFetcherPort,
        cache: CachePort,
        config: ClassificationConfig,
        prefetch_concurrency: int = 16,
        fixed_roots_model: Path | None = None,
    ) -> None:
        self.vision_engine = vision_engine
        self.text_engine = text_engine
        self.scheduler = scheduler
        self.decoder = decoder
        self.preprocessor = preprocessor
        self.fetcher = fetcher
        self.cache = cache
        self.config = config
        self.prefetch_concurrency = max(1, prefetch_concurrency)
        self._decode_executor = ThreadPoolExecutor(max_workers=4, thread_name_prefix="img-decode")
        self._adhoc_text_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="adhoc-text")
        self._background = (
            load_background(config.background_bank, vision_engine.model_id, vision_engine.embedding_dim)
            if config.background_bank else None
        )
        if config.feedback_file and self._background is None:
            raise ValueError("Feedback requires a background bank")
        self._feedback = (
            Feedback.load(config.feedback_file, vision_engine.model_id, vision_engine.embedding_dim)
            if config.feedback_file else None
        )
        self._hints = load_hints(config.auto_description_file) if config.auto_descriptions else None
        self._calibration = _load_calibration(config.compact_calibration)
        self._label_aliases: dict[str, tuple[str, ...]] = {}
        self._last_labels: tuple[Any, ...] | None = None
        self._last_compiled: CompiledTaxonomy | None = None
        self._compact_decoder = copy(decoder)
        self._compact_preprocessor = copy(preprocessor)
        self._compact_decoder.target_size = 192
        self._compact_preprocessor.target_size = 192
        self._fixed_roots_model = fixed_roots_model
        self._fixed_roots: FixedRootsClassifier | None = None
        self._file_results: OrderedDict[FileReuseKey, ClassificationResult] = OrderedDict()
        self._vision_revision = 0
        self._vision_switching = False

    @property
    def fixed_roots_available(self) -> bool:
        return (
            self.vision_engine.backend_name == BACKEND
            and self.vision_engine.model_id == MODEL_ID
            and self._fixed_roots_model is not None
            and (self._fixed_roots is not None or self._fixed_roots_model.is_file())
        )

    def set_vision_switching(self, switching: bool) -> None:
        self._vision_switching = switching
        self._vision_revision += 1
        self._file_results.clear()

    def _check_upload_runtime(self, revision: int, expected_backend: str | None) -> None:
        if (
            self._vision_switching
            or revision != self._vision_revision
            or self.vision_engine is not self.scheduler.vision_engine
            or (expected_backend is not None and self.vision_engine.backend_name != expected_backend)
        ):
            raise ModelNotReadyError(
                "评测期间推理后端发生变化，请重新开始评测。",
                error_code="ERR_EVALUATION_RUNTIME_CHANGED",
            )

    def _embedding_cache_key(self, url: str, compact: bool = False) -> str:
        size = self._compact_preprocessor.target_size if compact else self.preprocessor.target_size
        return _sha256_hex(
            f"{self.vision_engine.model_id}:{self.vision_engine.backend_name}:{size}:{url.strip()}"
        )

    def _label_cache_key(self, label: str) -> str:
        return _sha256_hex(f"{self.vision_engine.model_id}:v1:{label.strip()}")

    def _resolve_compiled_taxonomy(
        self,
        taxonomy_id: str | None,
        labels: list[str] | None,
    ) -> tuple[CompiledTaxonomy | None, list[str]]:
        """Resolve either cached taxonomy or prepare ad-hoc labels list."""
        if taxonomy_id:
            compiled = self.cache.get_taxonomy(taxonomy_id)
            if compiled is None:
                raise TaxonomyNotFoundError(f"Taxonomy '{taxonomy_id}' not found")
            return compiled, []
        if labels:
            clean = [lb.strip() for lb in labels if lb and lb.strip()]
            if not clean:
                raise ValidationError("labels must contain at least one non-empty label")
            if len(clean) > 500:
                raise ValidationError("Ad-hoc labels limited to 500 per request; use /v1/taxonomies")
            return None, clean
        raise ValidationError("Either 'taxonomy_id' or non-empty 'labels' must be provided")

    def set_label_aliases(self, categories: list[CategoryItem]) -> None:
        """Load text-only hints on startup, preserving full-path disambiguation."""
        self._label_aliases = {
            " / ".join(filter(None, [item.parent_name, item.name])): tuple(item.aliases)
            for item in categories if item.aliases
        }
        self._last_compiled = None

    def _use_adaptive_labels(self, labels: list[str], multi_label: bool, threshold: float | None) -> bool:
        return (
            self.config.adaptive_multilabel and multi_label and threshold is None
            and bool(labels) and self.vision_engine.model_id == MODEL_ID
            and self.vision_engine.scoring_mode == "sigmoid"
        )

    @property
    def reference_digest(self) -> str:
        if self._background is None:
            raise ValueError("Versioned trees require a reference bank")
        return hashlib.sha256(self._background.tobytes()).hexdigest()

    async def compile_tree(
        self, labels: list[str], descriptions: dict[str, str]
    ) -> CompiledTaxonomy:
        compiled, _ = await asyncio.get_running_loop().run_in_executor(
            self._adhoc_text_executor, self._compile_adhoc_labels_sync,
            labels, 0.5, False, descriptions,
        )
        return compiled

    async def encode_tree_image(self, content: bytes) -> np.ndarray:
        revision = self._vision_revision
        self._check_upload_runtime(revision, None)
        tensor, *_ = await asyncio.get_running_loop().run_in_executor(
            self._decode_executor, self._decode_and_preprocess_sync, content
        )
        vector, _ = await self.scheduler.infer_single(tensor)
        self._check_upload_runtime(revision, None)
        return l2_normalize(vector)

    async def prepare_labels(
        self, labels: list[str], threshold: float | None, descriptions: dict[str, str] | None = None
    ) -> float:
        _, clean = self._resolve_compiled_taxonomy(None, labels)
        _, elapsed = await asyncio.get_running_loop().run_in_executor(
            self._adhoc_text_executor, self._compile_adhoc_labels_sync, clean,
            self.config.default_threshold if threshold is None else threshold,
            self._use_adaptive_labels(clean, True, threshold), descriptions,
        )
        return elapsed

    def _compile_adhoc_labels_sync(
        self, labels: list[str], default_threshold: float, adaptive: bool = False,
        descriptions: dict[str, str] | None = None,
    ) -> tuple[CompiledTaxonomy, float]:
        """Resolve ad-hoc labels via L1/L2 cache, encoding only missing subset."""
        t0 = time.perf_counter()
        # All label compilation runs on the single text worker. Concurrent callers
        # for a newly edited tree share the first encoding and immutable matrix.
        compact = adaptive and getattr(self.vision_engine, "compact_size", 0) == 192
        descriptions = descriptions or {}
        if descriptions.keys() - set(labels):
            raise ValidationError("描述必须对应候选标签的完整路径。")
        if self._hints is not None:
            descriptions = resolve_hints(labels, self._hints, descriptions)
        identity = (tuple(labels), default_threshold, adaptive, self.vision_engine.model_id,
                    self.vision_engine.backend_name if self._feedback is not None else None,
                    compact, tuple(sorted(descriptions.items())))
        if identity == self._last_labels and self._last_compiled is not None:
            return self._last_compiled, (time.perf_counter() - t0) * 1000.0
        # Small trees have no reliable background classes. Only opt in an exact
        # set of paths and keep the generic fallback without calibration.
        small_tree = self.config.compact_small_tree
        use_small_tree = (
            compact and 0 < default_threshold < 1
            and len(labels) == len(small_tree) and set(labels) == small_tree
            and small_tree.issubset(self.config.adaptive_labels)
            and not small_tree.isdisjoint(self._calibration)
        )
        use_profiles = adaptive and (len(labels) >= 8 or use_small_tree)
        profiles = self.config.adaptive_labels if use_profiles else {}
        if self._background is not None:
            profiles = {}
        elif descriptions:
            profiles = {key: value for key, value in profiles.items() if key not in descriptions}
        generic = [name for name in labels if name not in profiles]
        use_leaves = adaptive or self._background is not None
        leaves = [name.rsplit(" / ", 1)[-1] for name in generic] if use_leaves else []
        keys = {name: self._label_cache_key(name) for name in generic + leaves}
        profile_keys = {
            name: _sha256_hex(f"{self.vision_engine.model_id}:prompts:{profiles[name].prompts!r}")
            for name in labels if name in profiles
        }
        alias_keys = {
            name: _sha256_hex(f"{self.vision_engine.model_id}:aliases:{self._label_aliases[name]!r}")
            for name in generic if adaptive and name in self._label_aliases
        }
        desc_keys = {
            name: _sha256_hex(f"{self.vision_engine.model_id}:description:{text}")
            for name, text in descriptions.items()
        }
        cached = self.cache.get_label_embeddings([
            *keys.values(), *alias_keys.values(), *profile_keys.values(), *desc_keys.values()
        ])
        missing = {
            key: build_label_prompts(name, self.config.zh_prompt_templates, self.config.en_prompt_templates)
            for name, key in keys.items() if key not in cached
        }
        for name, key in profile_keys.items():
            if key not in cached:
                missing[key] = profiles[name].prompts
        for name, key in alias_keys.items():
            if key not in cached:
                missing[key] = list(self._label_aliases[name])
        for name, key in desc_keys.items():
            if key not in cached:
                missing[key] = [descriptions[name]]
        if missing:
            prompts = [text for group in missing.values() for text in group]
            vectors = self.text_engine.encode_texts(prompts)
            start = 0
            for key, group in missing.items():
                end = start + len(group)
                cached[key] = l2_normalize(vectors[start:end].mean(axis=0))
                start = end
            self.cache.set_label_embeddings({key: cached[key] for key in missing})

        # Generic leaves retain their own text even if a root shares the same name.
        vectors_by_name = {name: cached[keys[name]] for name in generic}
        for name, leaf in zip(generic, leaves, strict=False):
            vector = l2_normalize(cached[keys[name]] + cached[keys[leaf]])
            if name in alias_keys:
                vector = l2_normalize(vector + cached[alias_keys[name]])
            vectors_by_name[name] = vector
        for name, key in desc_keys.items():
            vectors_by_name[name] = l2_normalize(vectors_by_name[name] + cached[key])
        vectors_by_name.update({name: cached[key] for name, key in profile_keys.items()})
        matrix = np.stack([vectors_by_name[name] for name in labels]).astype(np.float32, copy=False)
        offsets = None
        weights = None
        if profile_keys:
            offsets = np.array(
                [profiles[name].cutoff_offset if name in profiles else 0.0 for name in labels],
                dtype=np.float32,
            )
            if compact and self._calibration.keys() & profile_keys.keys():
                weights = np.zeros_like(matrix)
                for index, name in enumerate(labels):
                    if name in profile_keys and name in self._calibration:
                        row, bias = self._calibration[name]
                        weights[index] = row
                        offsets[index] += bias
        thresholds = np.full(len(labels), float(default_threshold), dtype=np.float32)
        compiled = CompiledTaxonomy(
            taxonomy_id="_adhoc",
            name="Ad-Hoc Labels",
            version=0,
            model_id=self.vision_engine.model_id,
            default_threshold=float(default_threshold),
            category_ids=tuple(f"lbl_{i}" for i in range(len(labels))),
            category_names=tuple(labels),
            parent_ids=tuple(None for _ in labels),
            parent_names=tuple(None for _ in labels),
            thresholds=thresholds,
            matrix=matrix,
            cutoff_offsets=offsets,
            cutoff_weights=weights,
            background_stats=(background_stats(self._background, matrix)
                              if self._background is not None else None),
            background_z=self.config.background_z,
            feedback=(self._feedback.bind(
                labels, matrix, self.vision_engine.backend_name,
                192 if compact else self.preprocessor.target_size,
            ) if self._feedback is not None else None),
        )
        text_ms = (time.perf_counter() - t0) * 1000.0
        self._last_labels, self._last_compiled = identity, compiled
        return compiled, text_ms

    def _decode_and_preprocess_sync(
        self, raw_bytes: bytes, compact: bool = False
    ) -> tuple[np.ndarray, ImageMeta, float, float]:
        t_dec0 = time.perf_counter()
        decoder = self._compact_decoder if compact else self.decoder
        rgb, meta = decoder.decode(raw_bytes)
        decode_ms = (time.perf_counter() - t_dec0) * 1000.0

        t_pre0 = time.perf_counter()
        preprocessor = self._compact_preprocessor if compact else self.preprocessor
        tensor = preprocessor.preprocess(rgb)
        preprocess_ms = (time.perf_counter() - t_pre0) * 1000.0

        IMAGE_FORMAT_TOTAL.labels(format=meta.format, decoder_tier=meta.decoder_tier).inc()
        return tensor, meta, decode_ms, preprocess_ms

    def _record_metrics(
        self,
        endpoint: str,
        latency: LatencyBreakdown,
        cache_hit: bool,
        status: str = "ok",
    ) -> None:
        backend = self.vision_engine.backend_name
        CLASSIFY_REQUESTS_TOTAL.labels(
            endpoint=endpoint,
            status=status,
            backend=backend,
            cache_hit=str(cache_hit).lower(),
        ).inc()
        STAGE_LATENCY_MS.labels(stage="fetch", backend=backend).observe(latency.fetch_ms)
        STAGE_LATENCY_MS.labels(stage="decode", backend=backend).observe(latency.decode_ms)
        STAGE_LATENCY_MS.labels(stage="preprocess", backend=backend).observe(latency.preprocess_ms)
        STAGE_LATENCY_MS.labels(stage="vision", backend=backend).observe(latency.vision_ms)
        STAGE_LATENCY_MS.labels(stage="text", backend=backend).observe(latency.text_ms)
        STAGE_LATENCY_MS.labels(stage="match", backend=backend).observe(latency.match_ms)
        STAGE_LATENCY_MS.labels(stage="total", backend=backend).observe(latency.total_ms)

    async def classify_url(
        self,
        *,
        image_url: str,
        taxonomy_id: str | None = None,
        labels: list[str] | None = None,
        descriptions: dict[str, str] | None = None,
        top_k: int | None = None,
        threshold: float | None = None,
        multi_label: bool = False,
        use_embedding_cache: bool = True,
        request_id: str | None = None,
    ) -> ClassificationResult:
        """Primary hot-path API: classify an image from local-DB URL within <=50ms SLA."""
        t_start = time.perf_counter()
        req_id = request_id or f"req_{uuid.uuid4().hex[:12]}"
        latency = LatencyBreakdown()
        effective_top_k = top_k or self.config.default_top_k
        if descriptions and taxonomy_id:
            raise ValidationError("动态描述仅适用于自定义候选标签。")
        compiled, adhoc_labels = self._resolve_compiled_taxonomy(taxonomy_id, labels)
        adaptive = self._use_adaptive_labels(adhoc_labels, multi_label, threshold)
        compact = adaptive and getattr(self.vision_engine, "compact_size", 0) == 192

        loop = asyncio.get_running_loop()
        emb_key = self._embedding_cache_key(image_url, compact)
        cached_vec = self.cache.get_image_embedding(emb_key) if use_embedding_cache else None

        image_meta: ImageMeta | None = None
        cache_hit = cached_vec is not None

        if cache_hit and cached_vec is not None:
            img_vec = cached_vec
            if compiled is None:
                compiled, latency.text_ms = await loop.run_in_executor(
                    self._adhoc_text_executor,
                    self._compile_adhoc_labels_sync,
                    adhoc_labels,
                    threshold if threshold is not None else self.config.default_threshold,
                    adaptive, descriptions,
                )
        else:
            # If ad-hoc labels need encoding, run text tower CONCURRENTLY with image fetch+vision!
            text_future: asyncio.Future[tuple[CompiledTaxonomy, float]] | None = None
            if compiled is None:
                text_future = loop.run_in_executor(
                    self._adhoc_text_executor,
                    self._compile_adhoc_labels_sync,
                    adhoc_labels,
                    threshold if threshold is not None else self.config.default_threshold,
                    adaptive, descriptions,
                )

            t_fetch0 = time.perf_counter()
            raw_bytes, _ = await self.fetcher.fetch(image_url)
            latency.fetch_ms = (time.perf_counter() - t_fetch0) * 1000.0

            tensor, image_meta, latency.decode_ms, latency.preprocess_ms = (
                await loop.run_in_executor(
                    self._decode_executor, self._decode_and_preprocess_sync, raw_bytes, compact
                )
            )
            img_vec, latency.vision_ms = await self.scheduler.infer_single(tensor)
            if use_embedding_cache:
                self.cache.set_image_embedding(emb_key, img_vec)

            if text_future is not None:
                compiled, latency.text_ms = await text_future

        assert compiled is not None
        t_match0 = time.perf_counter()
        predictions, is_unknown = score_and_rank(
            img_vec,
            compiled,
            logit_scale=self.vision_engine.logit_scale,
            logit_bias=self.vision_engine.logit_bias,
            scoring_mode=self.vision_engine.scoring_mode,
            top_k=effective_top_k,
            threshold_override=threshold,
            multi_label=multi_label,
            adaptive_multilabel=adaptive,
        )
        latency.match_ms = (time.perf_counter() - t_match0) * 1000.0
        latency.total_ms = (time.perf_counter() - t_start) * 1000.0

        self._record_metrics("classify_url", latency, cache_hit=cache_hit)
        return ClassificationResult(
            request_id=req_id,
            model_id=self.vision_engine.model_id,
            runtime_backend=self.vision_engine.backend_name,
            taxonomy_id=None if compiled.taxonomy_id == "_adhoc" else compiled.taxonomy_id,
            taxonomy_version=None if compiled.taxonomy_id == "_adhoc" else compiled.version,
            is_unknown=is_unknown,
            predictions=predictions,
            latency=latency,
            embedding_cache_hit=cache_hit,
            image_meta=image_meta,
        )

    async def classify_bytes(
        self,
        *,
        raw_bytes: bytes,
        taxonomy_id: str | None = None,
        labels: list[str] | None = None,
        descriptions: dict[str, str] | None = None,
        top_k: int | None = None,
        threshold: float | None = None,
        multi_label: bool = False,
        request_id: str | None = None,
        reuse_scope: str | None = None,
        fixed_roots: bool = False,
        expected_backend: str | None = None,
    ) -> ClassificationResult:
        """Direct binary upload classification path (/v1/classify/file)."""
        t_start = time.perf_counter()
        req_id = request_id or f"req_{uuid.uuid4().hex[:12]}"
        latency = LatencyBreakdown()
        effective_top_k = top_k or self.config.default_top_k
        if descriptions and taxonomy_id:
            raise ValidationError("动态描述仅适用于自定义候选标签。")
        compiled, adhoc_labels = self._resolve_compiled_taxonomy(taxonomy_id, labels)
        adaptive = self._use_adaptive_labels(adhoc_labels, multi_label, threshold)
        compact = adaptive and getattr(self.vision_engine, "compact_size", 0) == 192

        revision = self._vision_revision
        check_runtime = bool(expected_backend or reuse_scope or fixed_roots)
        if check_runtime:
            self._check_upload_runtime(revision, expected_backend)

        roots: tuple[str, ...] = ()
        if fixed_roots:
            roots = tuple(label.split(" / ", 1)[0] for label in adhoc_labels)
            if set(roots) != ROOTS or effective_top_k != 1 or multi_label:
                raise ValidationError("固定类目试验仅支持「其他」「涉黄」两个一级类别的单标签评测。")
            if not self.fixed_roots_available:
                raise ModelNotReadyError(
                    "固定类目模型需要兼容的 SigLIP2 OpenVINO INT8 CPU 后端。",
                    error_code="ERR_FIXED_ROOTS_UNAVAILABLE",
                )
            if self._fixed_roots is None:
                assert self._fixed_roots_model is not None
                try:
                    self._fixed_roots = FixedRootsClassifier.load(self._fixed_roots_model)
                except (OSError, KeyError, ValueError) as exc:
                    raise ModelNotReadyError(
                        "无法加载固定类目模型文件。",
                        error_code="ERR_FIXED_ROOTS_UNAVAILABLE",
                    ) from exc

        reuse_key: FileReuseKey | None = None
        if (
            reuse_scope
            and adhoc_labels and not descriptions
            and self.vision_engine.backend_name == BACKEND
            and sum(map(len, adhoc_labels)) <= MAX_REUSABLE_LABEL_CHARS
        ):
            reuse_key = (
                reuse_scope, hashlib.sha256(raw_bytes).digest(),
                tuple(adhoc_labels), threshold, fixed_roots, effective_top_k, multi_label,
            )
            cached = self._file_results.get(reuse_key)
            if cached is not None:
                self._file_results.move_to_end(reuse_key)
                latency.total_ms = (time.perf_counter() - t_start) * 1000.0
                self._record_metrics("classify_file", latency, cache_hit=False)
                FILE_RESULTS_REUSED_TOTAL.labels(backend=cached.runtime_backend).inc()
                return replace(
                    cached, request_id=req_id, latency=latency,
                    extra={"file_result_reused": True},
                )

        loop = asyncio.get_running_loop()
        text_future: asyncio.Future[tuple[CompiledTaxonomy, float]] | None = None
        if compiled is None:
            text_future = loop.run_in_executor(
                self._adhoc_text_executor,
                self._compile_adhoc_labels_sync,
                adhoc_labels,
                threshold if threshold is not None else self.config.default_threshold,
                adaptive, descriptions,
            )

        tensor, image_meta, latency.decode_ms, latency.preprocess_ms = await loop.run_in_executor(
            self._decode_executor, self._decode_and_preprocess_sync, raw_bytes, compact
        )
        img_vec, latency.vision_ms = await self.scheduler.infer_single(tensor)

        if text_future is not None:
            compiled, latency.text_ms = await text_future

        if check_runtime:
            self._check_upload_runtime(revision, expected_backend)

        assert compiled is not None
        t_match0 = time.perf_counter()
        candidate_mask = None
        if fixed_roots:
            assert self._fixed_roots is not None
            winning_root = self._fixed_roots.predict(img_vec)
            candidate_mask = np.fromiter((root == winning_root for root in roots), dtype=bool)
        predictions, is_unknown = score_and_rank(
            img_vec,
            compiled,
            logit_scale=self.vision_engine.logit_scale,
            logit_bias=self.vision_engine.logit_bias,
            scoring_mode=self.vision_engine.scoring_mode,
            top_k=effective_top_k,
            threshold_override=threshold,
            multi_label=multi_label,
            adaptive_multilabel=adaptive,
            candidate_mask=candidate_mask,
        )
        latency.match_ms = (time.perf_counter() - t_match0) * 1000.0
        latency.total_ms = (time.perf_counter() - t_start) * 1000.0

        self._record_metrics("classify_file", latency, cache_hit=False)
        result = ClassificationResult(
            request_id=req_id,
            model_id=self.vision_engine.model_id,
            runtime_backend=self.vision_engine.backend_name,
            taxonomy_id=None if compiled.taxonomy_id == "_adhoc" else compiled.taxonomy_id,
            taxonomy_version=None if compiled.taxonomy_id == "_adhoc" else compiled.version,
            is_unknown=is_unknown,
            predictions=predictions,
            latency=latency,
            embedding_cache_hit=False,
            image_meta=image_meta,
        )
        if reuse_key is not None:
            self._file_results[reuse_key] = result
            self._file_results.move_to_end(reuse_key)
            if len(self._file_results) > FILE_REUSE_CAPACITY:
                self._file_results.popitem(last=False)
        return result

    async def classify_batch_urls(
        self,
        *,
        items: list[dict[str, Any]],
        taxonomy_id: str | None = None,
        labels: list[str] | None = None,
        descriptions: dict[str, str] | None = None,
        top_k: int | None = None,
        threshold: float | None = None,
        multi_label: bool = False,
        use_embedding_cache: bool = True,
    ) -> tuple[list[dict[str, Any]], float]:
        """Producer-consumer concurrent URL prefetch + batched vision inference with error isolation."""
        if not items:
            raise ValidationError("items must not be empty")
        if len(items) > 64:
            raise ValidationError("Maximum 64 URLs per batch request")

        t_batch0 = time.perf_counter()
        effective_top_k = top_k or self.config.default_top_k
        if descriptions and taxonomy_id:
            raise ValidationError("动态描述仅适用于自定义候选标签。")
        compiled, adhoc_labels = self._resolve_compiled_taxonomy(taxonomy_id, labels)
        adaptive = self._use_adaptive_labels(adhoc_labels, multi_label, threshold)
        compact = adaptive and getattr(self.vision_engine, "compact_size", 0) == 192
        loop = asyncio.get_running_loop()
        if compiled is None:
            compiled, _ = await loop.run_in_executor(
                self._adhoc_text_executor,
                self._compile_adhoc_labels_sync,
                adhoc_labels,
                threshold if threshold is not None else self.config.default_threshold,
                adaptive, descriptions,
            )

        sem = asyncio.Semaphore(self.prefetch_concurrency)

        async def _prepare_one(idx: int, item: dict[str, Any]) -> dict[str, Any]:
            url = str(item["image_url"])
            rec_id = item.get("record_id", str(idx))
            emb_key = self._embedding_cache_key(url, compact)
            if use_embedding_cache:
                cached_vec = self.cache.get_image_embedding(emb_key)
                if cached_vec is not None:
                    return {
                        "idx": idx,
                        "record_id": rec_id,
                        "image_url": url,
                        "status": "cached",
                        "embedding": cached_vec,
                        "meta": None,
                        "fetch_ms": 0.0,
                        "decode_ms": 0.0,
                        "preprocess_ms": 0.0,
                    }
            async with sem:
                try:
                    tf0 = time.perf_counter()
                    raw_bytes, _ = await self.fetcher.fetch(url)
                    fetch_ms = (time.perf_counter() - tf0) * 1000.0
                    tensor, meta, dec_ms, pre_ms = await loop.run_in_executor(
                        self._decode_executor, self._decode_and_preprocess_sync, raw_bytes, compact
                    )
                    return {
                        "idx": idx,
                        "record_id": rec_id,
                        "image_url": url,
                        "emb_key": emb_key,
                        "status": "ready",
                        "tensor": tensor,
                        "meta": meta,
                        "fetch_ms": fetch_ms,
                        "decode_ms": dec_ms,
                        "preprocess_ms": pre_ms,
                    }
                except Exception as exc:
                    return {
                        "idx": idx,
                        "record_id": rec_id,
                        "image_url": url,
                        "status": "error",
                        "error": str(exc),
                    }

        prepared = await asyncio.gather(*(_prepare_one(i, it) for i, it in enumerate(items)))

        # Batch all cache-miss decoded tensors into unified vision forward chunks
        to_infer = [p for p in prepared if p["status"] == "ready"]
        vision_ms_per_item = 0.0
        if to_infer:
            chunk_bs = max(1, min(16, self.scheduler.max_batch_size if self.scheduler.max_batch_size > 1 else 8))
            for start in range(0, len(to_infer), chunk_bs):
                sub = to_infer[start : start + chunk_bs]
                batch_tensor = np.concatenate([s["tensor"] for s in sub], axis=0)
                embs, batch_ms = await self.scheduler.infer_batch_direct(batch_tensor)
                per_ms = batch_ms / len(sub)
                vision_ms_per_item = per_ms
                for s, emb in zip(sub, embs, strict=True):
                    s["embedding"] = emb
                    s["vision_ms"] = per_ms
                    if use_embedding_cache:
                        self.cache.set_image_embedding(s["emb_key"], emb)

        results: list[dict[str, Any]] = []
        for p in prepared:
            if p["status"] == "error":
                results.append(
                    {
                        "record_id": p["record_id"],
                        "image_url": p["image_url"],
                        "ok": False,
                        "error": p["error"],
                    }
                )
                continue

            tm0 = time.perf_counter()
            preds, is_unknown = score_and_rank(
                p["embedding"],
                compiled,
                logit_scale=self.vision_engine.logit_scale,
                logit_bias=self.vision_engine.logit_bias,
                scoring_mode=self.vision_engine.scoring_mode,
                top_k=effective_top_k,
                threshold_override=threshold,
                multi_label=multi_label,
                adaptive_multilabel=adaptive,
            )
            match_ms = (time.perf_counter() - tm0) * 1000.0
            meta: ImageMeta | None = p.get("meta")
            v_ms = float(p.get("vision_ms", 0.0))
            total_item_ms = p["fetch_ms"] + p["decode_ms"] + p["preprocess_ms"] + v_ms + match_ms
            results.append(
                {
                    "record_id": p["record_id"],
                    "image_url": p["image_url"],
                    "ok": True,
                    "embedding_cache_hit": p["status"] == "cached",
                    "is_unknown": is_unknown,
                    "image_meta": {
                        "format": meta.format,
                        "width": meta.width,
                        "height": meta.height,
                        "decoder_tier": meta.decoder_tier,
                    }
                    if meta
                    else None,
                    "predictions": [
                        {
                            "category_id": pr.category_id,
                            "name": pr.name,
                            "parent_name": pr.parent_name,
                            "score": pr.score,
                            "raw_cosine": pr.raw_cosine,
                        }
                        for pr in preds
                    ],
                    "latency_ms": {
                        "fetch": round(p["fetch_ms"], 3),
                        "decode": round(p["decode_ms"], 3),
                        "preprocess": round(p["preprocess_ms"], 3),
                        "vision": round(v_ms, 3),
                        "match": round(match_ms, 3),
                        "total": round(total_item_ms, 3),
                    },
                }
            )

        batch_total_ms = (time.perf_counter() - t_batch0) * 1000.0
        _ = vision_ms_per_item
        return results, batch_total_ms

    def close(self) -> None:
        self._decode_executor.shutdown(wait=False)
        self._adhoc_text_executor.shutdown(wait=False)
