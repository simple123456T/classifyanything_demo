"""Common multilabel protocol: independent scores, ancestor expansion, empty-set rejection."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def expand(paths: list[str], mask: np.ndarray) -> np.ndarray:
    out = mask.copy()
    columns = {name: i for i, name in enumerate(paths)}
    if len(columns) != len(paths) or mask.ndim != 2 or mask.shape[1] != len(paths):
        raise ValueError("Expected one unique path per score column")
    for i, path in enumerate(paths):
        while " / " in path:
            path = path.rsplit(" / ", 1)[0]
            if path in columns:
                out[:, columns[path]] |= mask[:, i]
    return out


def counts(actual: np.ndarray, predicted: np.ndarray) -> dict:
    tp, fp, fn = (
        int(x.sum()) for x in (predicted & actual, predicted & ~actual, ~predicted & actual)
    )
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
    }


@dataclass(frozen=True)
class Trial:
    paths: list[str]
    truth: np.ndarray
    test: np.ndarray

    def evaluate(self, scores: np.ndarray, threshold: float = 0.5) -> dict:
        if scores.shape != self.truth.shape or not np.isfinite(scores).all():
            raise ValueError("Invalid score matrix")
        if self.test.dtype != bool or self.test.shape != (len(scores),) or not self.test.any():
            raise ValueError("Empty or invalid evaluation split")
        actual = expand(self.paths, self.truth[self.test])
        selected = expand(self.paths, scores[self.test] >= threshold)
        off_topic = ~actual.any(1)
        return {
            **counts(actual, selected),
            "images": len(actual),
            "exact": int((selected == actual).all(1).sum()),
            "negatives": int(off_topic.sum()),
            "false_accepts": int(selected[off_topic].any(1).sum()),
            "by_path": {p: counts(actual[:, i], selected[:, i]) for i, p in enumerate(self.paths)},
        }


def diverse_bank(
    vectors: np.ndarray,
    hashes: list[str],
    *,
    excluded: set[str],
    limit: int,
    max_cosine: float = 0.95,
) -> np.ndarray:
    """Deterministic farthest-first coverage; never choose from the evaluation split."""
    if len(hashes) != len(vectors) or limit < 1 or not np.isfinite(vectors).all():
        raise ValueError("Invalid reference input")
    unique = {h: i for i, h in enumerate(hashes) if h not in excluded}
    if not unique:
        raise ValueError("No eligible background images")
    ids = np.array([unique[h] for h in sorted(unique)])
    features = vectors[ids]
    if not np.allclose(np.linalg.norm(features, axis=1), 1, atol=1e-4):
        raise ValueError("Background requires unit vectors")
    i = int(np.argmax(features @ features.mean(0)))
    nearest = np.full(len(ids), -np.inf)
    selected = []
    for _ in range(min(limit, len(ids))):
        selected.append(ids[i])
        nearest = np.maximum(nearest, features @ features[i])
        nearest[i] = np.inf
        i = int(np.argmin(nearest))
        if nearest[i] >= max_cosine:
            break
    return np.asarray(selected)
