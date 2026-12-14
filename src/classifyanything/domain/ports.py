"""Hexagonal architecture port interfaces (Protocols)."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np

from classifyanything.domain.entities import CompiledTaxonomy, Taxonomy


@runtime_checkable
class VisionEnginePort(Protocol):
    """Abstract vision encoder runtime (OpenVINO CPU / ORT-CUDA GPU / Mock)."""

    @property
    def backend_name(self) -> str: ...

    @property
    def model_id(self) -> str: ...

    @property
    def embedding_dim(self) -> int: ...

    @property
    def logit_scale(self) -> float: ...

    @property
    def logit_bias(self) -> float: ...

    @property
    def scoring_mode(self) -> str: ...  # "sigmoid" | "softmax"

    @property
    def is_ready(self) -> bool: ...

    def encode_images(self, batch_tensor: np.ndarray) -> np.ndarray:
        """Encode float32 NCHW batch (B, 3, H, W) -> L2-normalized float32 (B, D)."""
        ...

    def warmup(self, batch_sizes: list[int], image_size: int) -> float:
        """Run warmup passes and return elapsed ms."""
        ...

    def close(self) -> None: ...


@runtime_checkable
class TextEnginePort(Protocol):
    """Abstract text encoder runtime used on control plane / cold ad-hoc labels."""

    @property
    def backend_name(self) -> str: ...

    @property
    def embedding_dim(self) -> int: ...

    def encode_texts(self, texts: list[str]) -> np.ndarray:
        """Encode text strings -> L2-normalized float32 (N, D)."""
        ...

    def close(self) -> None: ...


@runtime_checkable
class ImageFetcherPort(Protocol):
    """Fetch raw image bytes from HTTP/HTTPS URL or rewritten local path."""

    async def fetch(self, url: str) -> tuple[bytes, str]:
        """Return (raw_bytes, resolved_source_type: 'http' | 'local_file')."""
        ...

    async def close(self) -> None: ...


@runtime_checkable
class TaxonomyRepositoryPort(Protocol):
    """Persistent storage contract for managed taxonomies (SQLite / PostgreSQL)."""

    async def init(self) -> None: ...

    async def save(self, taxonomy: Taxonomy) -> None: ...

    async def get(self, taxonomy_id: str) -> Taxonomy | None: ...

    async def list_all(self) -> list[Taxonomy]: ...

    async def delete(self, taxonomy_id: str) -> bool: ...

    async def close(self) -> None: ...


@runtime_checkable
class CachePort(Protocol):
    """L1/L2 cache contract for compiled taxonomies, 3KB image vectors, and label vectors."""

    def get_taxonomy(self, taxonomy_id: str) -> CompiledTaxonomy | None: ...

    def set_taxonomy(self, compiled: CompiledTaxonomy) -> None: ...

    def delete_taxonomy(self, taxonomy_id: str) -> None: ...

    def list_taxonomy_ids(self) -> list[str]: ...

    def get_image_embedding(self, key: str) -> np.ndarray | None: ...

    def set_image_embedding(self, key: str, embedding: np.ndarray) -> None: ...

    def get_label_embeddings(self, keys: list[str]) -> dict[str, np.ndarray]: ...

    def set_label_embeddings(self, mapping: dict[str, np.ndarray]) -> None: ...

    def stats(self) -> dict[str, int | float]: ...
