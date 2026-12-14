"""Core domain entities (zero inference/web framework dependencies)."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import numpy as np


@dataclass(slots=True)
class CategoryItem:
    """Single customizable category definition inside a taxonomy."""

    id: str
    name: str
    parent_id: str | None = None
    parent_name: str | None = None
    aliases: list[str] = field(default_factory=list)
    description: str = ""
    negative_prompts: list[str] = field(default_factory=list)
    threshold: float | None = None
    few_shot_count: int = 0
    # Stored as float32 unit vector when calibrated via sample images
    visual_prototype: np.ndarray | None = None
    # Final compiled unit vector (text + optional few-shot visual fusion)
    prototype: np.ndarray | None = None


@dataclass(slots=True)
class Taxonomy:
    """Versioned managed custom classification taxonomy."""

    taxonomy_id: str
    name: str
    categories: list[CategoryItem]
    version: int = 1
    default_threshold: float = 0.10
    model_id: str = "siglip2-base-patch32-256"
    description: str = ""
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


@dataclass(frozen=True, slots=True)
class CompiledTaxonomy:
    """Immutable, lock-free L1-resident compiled prototype matrix for <0.1ms GEMV."""

    taxonomy_id: str
    name: str
    version: int
    model_id: str
    default_threshold: float
    category_ids: tuple[str, ...]
    category_names: tuple[str, ...]
    parent_ids: tuple[str | None, ...]
    parent_names: tuple[str | None, ...]
    thresholds: np.ndarray  # shape (K,), float32
    matrix: np.ndarray  # shape (K, D), float32, C-contiguous, L2-normalized (text prototypes)
    visual_matrix: np.ndarray | None = None  # optional shape (K, D) for modality-gap-safe few-shot
    has_visual_mask: np.ndarray | None = None  # optional shape (K,) bool mask
    few_shot_alpha: float = 0.35
    cutoff_offsets: np.ndarray | None = None
    cutoff_weights: np.ndarray | None = None
    background_stats: tuple[np.ndarray, np.ndarray] | None = None
    background_z: float = 2.0
    feedback: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None


@dataclass(slots=True)
class ImageMeta:
    """Decoded image inspection metadata."""

    format: str
    width: int
    height: int
    decoded_width: int
    decoded_height: int
    bytes_size: int
    decoder_tier: str


@dataclass(slots=True)
class LatencyBreakdown:
    """Millisecond stage-level latency breakdown for SLA verification."""

    fetch_ms: float = 0.0
    decode_ms: float = 0.0
    preprocess_ms: float = 0.0
    vision_ms: float = 0.0
    text_ms: float = 0.0
    match_ms: float = 0.0
    total_ms: float = 0.0

    @property
    def compute_ms(self) -> float:
        return round(
            self.decode_ms + self.preprocess_ms + self.vision_ms + self.text_ms + self.match_ms,
            3,
        )

    def to_dict(self) -> dict[str, float]:
        return {
            "fetch": round(self.fetch_ms, 3),
            "decode": round(self.decode_ms, 3),
            "preprocess": round(self.preprocess_ms, 3),
            "vision": round(self.vision_ms, 3),
            "text": round(self.text_ms, 3),
            "match": round(self.match_ms, 3),
            "compute": self.compute_ms,
            "total": round(self.total_ms, 3),
        }


@dataclass(slots=True)
class Prediction:
    """Single predicted category with calibrated score and optional parent group."""

    category_id: str
    name: str
    score: float
    parent_id: str | None = None
    parent_name: str | None = None
    raw_cosine: float = 0.0


@dataclass(slots=True)
class ClassificationResult:
    """End-to-end classification result returned by ClassificationService."""

    request_id: str
    model_id: str
    runtime_backend: str
    taxonomy_id: str | None
    taxonomy_version: int | None
    is_unknown: bool
    predictions: list[Prediction]
    latency: LatencyBreakdown
    embedding_cache_hit: bool = False
    image_meta: ImageMeta | None = None
    extra: dict[str, Any] = field(default_factory=dict)
