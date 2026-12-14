"""Deterministic lightweight mock engines for unit/integration tests without model weights."""

from __future__ import annotations

import hashlib

import numpy as np

from classifyanything.domain.math_ops import l2_normalize


class MockVisionEngine:
    """Fast deterministic vision encoder for automated CI tests."""

    def __init__(self, embedding_dim: int = 768) -> None:
        self._embedding_dim = embedding_dim
        self._ready = False

    @property
    def backend_name(self) -> str:
        return "mock-cpu"

    @property
    def model_id(self) -> str:
        return "mock-siglip2-b32-256"

    @property
    def embedding_dim(self) -> int:
        return self._embedding_dim

    @property
    def logit_scale(self) -> float:
        return 4.60517  # exp(4.60517) ~= 100

    @property
    def logit_bias(self) -> float:
        return -10.0

    @property
    def scoring_mode(self) -> str:
        return "sigmoid"

    @property
    def is_ready(self) -> bool:
        return self._ready

    def encode_images(self, batch_tensor: np.ndarray) -> np.ndarray:
        bs = batch_tensor.shape[0]
        vecs = np.empty((bs, self._embedding_dim), dtype=np.float32)
        for i in range(bs):
            # Deterministic vector derived from mean RGB channels + spatial summary
            digest = hashlib.sha256(batch_tensor[i, :, ::16, ::16].tobytes()).digest()
            seed = int.from_bytes(digest[:4], "little")
            rng = np.random.default_rng(seed)
            vecs[i] = rng.standard_normal(self._embedding_dim).astype(np.float32)
        return l2_normalize(vecs)

    def warmup(self, batch_sizes: list[int], image_size: int) -> float:
        self._ready = True
        return 0.1

    def close(self) -> None:
        self._ready = False


class MockTextEngine:
    """Fast deterministic text encoder for automated CI tests."""

    def __init__(self, embedding_dim: int = 768) -> None:
        self._embedding_dim = embedding_dim

    @property
    def backend_name(self) -> str:
        return "mock-text-cpu"

    @property
    def embedding_dim(self) -> int:
        return self._embedding_dim

    def encode_texts(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, self._embedding_dim), dtype=np.float32)
        vecs = np.empty((len(texts), self._embedding_dim), dtype=np.float32)
        for i, txt in enumerate(texts):
            digest = hashlib.sha256(txt.encode("utf-8")).digest()
            seed = int.from_bytes(digest[:4], "little")
            rng = np.random.default_rng(seed)
            vecs[i] = rng.standard_normal(self._embedding_dim).astype(np.float32)
        return l2_normalize(vecs)

    def close(self) -> None:
        return None
