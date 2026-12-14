"""Thread-safe in-process L1 cache for compiled taxonomies, 3KB image vectors, and label vectors."""

from __future__ import annotations

import threading
import time
from collections import OrderedDict

import numpy as np

from classifyanything.core.metrics import EMBEDDING_CACHE_SIZE, TAXONOMY_CACHE_COUNT
from classifyanything.domain.entities import CompiledTaxonomy


class _TTLLRUCache:
    """Minimal, zero-dependency thread-safe LRU cache with TTL expiry."""

    def __init__(self, max_size: int, ttl_sec: float) -> None:
        self.max_size = max(1, max_size)
        self.ttl_sec = max(1.0, ttl_sec)
        self._lock = threading.RLock()
        self._store: OrderedDict[str, tuple[float, np.ndarray]] = OrderedDict()
        self.hits = 0
        self.misses = 0

    def get(self, key: str) -> np.ndarray | None:
        now = time.monotonic()
        with self._lock:
            entry = self._store.get(key)
            if entry is None:
                self.misses += 1
                return None
            ts, vec = entry
            if now - ts > self.ttl_sec:
                del self._store[key]
                self.misses += 1
                return None
            self._store.move_to_end(key)
            self.hits += 1
            return vec

    def set(self, key: str, value: np.ndarray) -> None:
        now = time.monotonic()
        arr = np.asarray(value, dtype=np.float32)
        with self._lock:
            self._store[key] = (now, arr)
            self._store.move_to_end(key)
            while len(self._store) > self.max_size:
                self._store.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._store.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._store)


class InMemoryCache:
    """L1 process-local cache supporting lock-free taxonomy reads and 3KB image vector reuse."""

    def __init__(
        self,
        *,
        embedding_max_size: int = 100_000,
        embedding_ttl_sec: float = 86_400.0,
        label_max_size: int = 50_000,
    ) -> None:
        self._taxonomies: dict[str, CompiledTaxonomy] = {}
        self._tax_lock = threading.RLock()
        self._embeddings = _TTLLRUCache(embedding_max_size, embedding_ttl_sec)
        self._labels = _TTLLRUCache(label_max_size, 86_400.0 * 7)

    def get_taxonomy(self, taxonomy_id: str) -> CompiledTaxonomy | None:
        # Dict lookup is atomic in CPython; CompiledTaxonomy is frozen/immutable
        return self._taxonomies.get(taxonomy_id)

    def set_taxonomy(self, compiled: CompiledTaxonomy) -> None:
        with self._tax_lock:
            self._taxonomies[compiled.taxonomy_id] = compiled
            TAXONOMY_CACHE_COUNT.set(len(self._taxonomies))

    def delete_taxonomy(self, taxonomy_id: str) -> None:
        with self._tax_lock:
            self._taxonomies.pop(taxonomy_id, None)
            TAXONOMY_CACHE_COUNT.set(len(self._taxonomies))

    def list_taxonomy_ids(self) -> list[str]:
        return list(self._taxonomies.keys())

    def get_image_embedding(self, key: str) -> np.ndarray | None:
        return self._embeddings.get(key)

    def set_image_embedding(self, key: str, embedding: np.ndarray) -> None:
        self._embeddings.set(key, embedding)
        EMBEDDING_CACHE_SIZE.set(len(self._embeddings))

    def get_label_embeddings(self, keys: list[str]) -> dict[str, np.ndarray]:
        found: dict[str, np.ndarray] = {}
        for k in keys:
            vec = self._labels.get(k)
            if vec is not None:
                found[k] = vec
        return found

    def set_label_embeddings(self, mapping: dict[str, np.ndarray]) -> None:
        for k, v in mapping.items():
            self._labels.set(k, v)

    def clear_image_embeddings(self) -> None:
        self._embeddings.clear()
        EMBEDDING_CACHE_SIZE.set(0)

    def stats(self) -> dict[str, int | float]:
        emb_total = self._embeddings.hits + self._embeddings.misses
        lbl_total = self._labels.hits + self._labels.misses
        return {
            "taxonomies_loaded": len(self._taxonomies),
            "embedding_cache_entries": len(self._embeddings),
            "embedding_cache_hits": self._embeddings.hits,
            "embedding_cache_misses": self._embeddings.misses,
            "embedding_cache_hit_rate": round(
                self._embeddings.hits / emb_total, 4
            )
            if emb_total > 0
            else 0.0,
            "label_cache_entries": len(self._labels),
            "label_cache_hits": self._labels.hits,
            "label_cache_misses": self._labels.misses,
            "label_cache_hit_rate": round(self._labels.hits / lbl_total, 4)
            if lbl_total > 0
            else 0.0,
        }
