"""Estimate per-label cosine baselines from a frozen, unlabeled reference bank."""

from pathlib import Path

import numpy as np


def load_background(path: Path, model_id: str, dimension: int) -> np.ndarray:
    with np.load(path, allow_pickle=False) as data:
        if data["model_id"].item() != model_id:
            raise ValueError("Background and runtime model differ")
        bank = data["vectors"].astype(np.float32)
    if bank.ndim != 2 or bank.shape[1] != dimension or len(bank) < 32:
        raise ValueError("Unexpected background shape")
    if not np.allclose(np.linalg.norm(bank, axis=1), 1, atol=1e-4):
        raise ValueError("Expected normalized background vectors")
    return bank


def background_stats(bank: np.ndarray, texts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    similarities = bank @ texts.T
    return similarities.mean(axis=0), similarities.std(axis=0).clip(min=1e-4)
