"""Optional L2 Redis distributed cache + Pub/Sub invalidation adapter wrapping L1 InMemoryCache."""

from __future__ import annotations

from typing import Any

import numpy as np

from classifyanything.core.logging import get_logger
from classifyanything.domain.entities import CompiledTaxonomy
from classifyanything.infrastructure.cache.memory_cache import InMemoryCache

logger = get_logger(__name__)


class RedisBackedCache:
    """Two-tier L1 (RAM) + L2 (Redis) cache for multi-replica enterprise clusters.

    Falls back gracefully to pure L1 if redis package is absent or unreachable.
    """

    def __init__(
        self,
        l1: InMemoryCache,
        redis_url: str,
        channel: str = "classifyanything:taxonomy_updates",
        embedding_ttl_sec: int = 86_400,
    ) -> None:
        self.l1 = l1
        self.channel = channel
        self.embedding_ttl_sec = embedding_ttl_sec
        self._redis: Any = None
        if redis_url:
            try:
                import redis

                self._redis = redis.Redis.from_url(
                    redis_url, socket_connect_timeout=1.0, socket_timeout=0.5
                )
                self._redis.ping()
                logger.info("redis_l2_connected", url=redis_url)
            except Exception as exc:
                logger.warning("redis_l2_unavailable_falling_back_to_l1", error=str(exc))
                self._redis = None

    def get_taxonomy(self, taxonomy_id: str) -> CompiledTaxonomy | None:
        return self.l1.get_taxonomy(taxonomy_id)

    def set_taxonomy(self, compiled: CompiledTaxonomy) -> None:
        self.l1.set_taxonomy(compiled)
        if self._redis is not None:
            try:
                self._redis.publish(self.channel, f"refresh:{compiled.taxonomy_id}:{compiled.version}")
            except Exception:
                pass

    def delete_taxonomy(self, taxonomy_id: str) -> None:
        self.l1.delete_taxonomy(taxonomy_id)
        if self._redis is not None:
            try:
                self._redis.publish(self.channel, f"delete:{taxonomy_id}")
            except Exception:
                pass

    def list_taxonomy_ids(self) -> list[str]:
        return self.l1.list_taxonomy_ids()

    def get_image_embedding(self, key: str) -> np.ndarray | None:
        vec = self.l1.get_image_embedding(key)
        if vec is not None:
            return vec
        if self._redis is not None:
            try:
                raw = self._redis.get(f"ca:emb:{key}")
                if raw:
                    arr = np.frombuffer(raw, dtype=np.float32).copy()
                    self.l1.set_image_embedding(key, arr)
                    return arr
            except Exception:
                pass
        return None

    def set_image_embedding(self, key: str, embedding: np.ndarray) -> None:
        self.l1.set_image_embedding(key, embedding)
        if self._redis is not None:
            try:
                arr = np.asarray(embedding, dtype=np.float32)
                self._redis.setex(f"ca:emb:{key}", self.embedding_ttl_sec, arr.tobytes())
            except Exception:
                pass

    def get_label_embeddings(self, keys: list[str]) -> dict[str, np.ndarray]:
        found = self.l1.get_label_embeddings(keys)
        if self._redis is None or len(found) == len(keys):
            return found
        missing = [k for k in keys if k not in found]
        try:
            raws = self._redis.mget([f"ca:lbl:{k}" for k in missing])
            to_l1: dict[str, np.ndarray] = {}
            for k, raw in zip(missing, raws, strict=False):
                if raw:
                    arr = np.frombuffer(raw, dtype=np.float32).copy()
                    found[k] = arr
                    to_l1[k] = arr
            if to_l1:
                self.l1.set_label_embeddings(to_l1)
        except Exception:
            pass
        return found

    def set_label_embeddings(self, mapping: dict[str, np.ndarray]) -> None:
        self.l1.set_label_embeddings(mapping)
        if self._redis is not None and mapping:
            try:
                pipe = self._redis.pipeline()
                for k, v in mapping.items():
                    pipe.setex(
                        f"ca:lbl:{k}",
                        self.embedding_ttl_sec * 7,
                        np.asarray(v, dtype=np.float32).tobytes(),
                    )
                pipe.execute()
            except Exception:
                pass

    def clear_image_embeddings(self) -> None:
        self.l1.clear_image_embeddings()

    def stats(self) -> dict[str, int | float]:
        s = self.l1.stats()
        s["redis_enabled"] = int(self._redis is not None)
        return s
