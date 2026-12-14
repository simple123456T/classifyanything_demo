"""Class-specific linear heads from fully reviewed multilabel examples."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from classifyanything.domain.evaluation import expand


def annotations(paths, items, hashes, *, path_hashes=None, excluded=frozenset()):
    """Only completed annotations count. Missing labels in a reviewed row are negative."""
    index = {str(h): i for i, h in enumerate(hashes)}
    if len(index) != len(hashes) or not paths or len(paths) != len(set(paths)):
        raise ValueError("Expected unique hashes and paths")
    seen = {}
    for row in items:
        labels = row["labels"]
        if labels is None:
            continue
        digest = row.get("sha256") or (path_hashes or {}).get(row.get("path"))
        if digest not in index or not isinstance(labels, list) or set(labels) - set(paths):
            raise ValueError("Unknown image hash or label in reviewed row")
        if digest in excluded:
            continue
        value = tuple(p in labels for p in paths)
        if digest in seen and seen[digest] != value:
            raise ValueError("Conflicting feedback")
        seen[digest] = value
    if not seen:
        raise ValueError("No usable feedback")
    return np.array([index[h] for h in seen]), expand(
        paths, np.array(list(seen.values()), dtype=bool)
    )


def fit(vectors: np.ndarray, truth: np.ndarray, *, min_precision: float = 0.5):
    """Leave-one-out ridge scores via the diagonal of the inverse regularized Gram matrix."""
    if not 0.5 <= min_precision <= 1:
        raise ValueError("Expected a precision floor between 0.5 and 1")
    x = np.asarray(vectors, dtype=np.float64)
    if (
        x.ndim != 2
        or truth.ndim != 2
        or truth.dtype != bool
        or len(x) != len(truth)
        or not 1 <= len(x) <= 3000
        or not np.allclose(np.linalg.norm(x, axis=1), 1, atol=1e-4)
    ):
        raise ValueError("Expected 1..3000 normalized examples with complete boolean labels")
    support = truth.sum(0)
    selected = np.flatnonzero((support >= 6) & (len(x) - support >= 10))
    if not len(selected):
        return selected, np.empty((0, x.shape[1]), "f"), np.empty(0, "f")
    y = truth[:, selected].astype(float)
    inverse = np.linalg.inv(x @ x.T + np.eye(len(x)) * 0.25)
    alpha = inverse @ y
    loo = y - alpha / inverse.diagonal()[:, None]
    keep = []
    threshold = []
    for j in range(len(selected)):
        order = np.argsort(-loo[:, j], kind="stable")
        ranked = loo[order, j]
        tp = y[order, j].cumsum()
        total = tp[-1]
        n = np.arange(1, len(x) + 1)
        f1 = 2 * tp / (total + n)
        f1[:-1][ranked[:-1] == ranked[1:]] = -1
        if min_precision > 0.5:
            f1[tp / n < min_precision] = -1
        i = int(f1.argmax())
        if f1[i] < 0.5 or tp[i] / n[i] < min_precision or i + 1 == len(x):
            continue
        keep.append(j)
        threshold.append((ranked[i] + ranked[i + 1]) / 2)
    return selected[keep], (alpha[:, keep].T @ x).astype("f"), np.array(threshold, "f")


@dataclass(frozen=True)
class Feedback:
    paths: list[str]
    texts: np.ndarray
    weights: np.ndarray
    cutoffs: np.ndarray
    backend: str
    size: int

    @classmethod
    def load(cls, path: Path, model_id: str, dimension: int):
        with np.load(path, allow_pickle=False) as data:
            if data["model_id"].item() != model_id or data["version"].item() != 1:
                raise ValueError("Feedback model or format mismatch")
            obj = cls(
                data["paths"].tolist(),
                data["texts"],
                data["weights"],
                data["cutoffs"],
                data["backend"].item(),
                data["size"].item(),
            )
        n = len(obj.paths)
        if (
            n != len(set(obj.paths))
            or obj.texts.shape != (n, dimension)
            or obj.weights.shape != (n, dimension)
            or obj.cutoffs.shape != (n,)
            or not all(np.isfinite(a).all() for a in (obj.texts, obj.weights, obj.cutoffs))
        ):
            raise ValueError("Invalid feedback artifact")
        return obj

    def bind(self, labels, texts, backend, size):
        if backend != self.backend or size != self.size:
            return None
        lookup = {p: i for i, p in enumerate(self.paths)}
        pairs = [
            (j, lookup[p])
            for j, p in enumerate(labels)
            if p in lookup and np.allclose(texts[j], self.texts[lookup[p]], atol=1e-5)
        ]
        if not pairs:
            return None
        columns, rows = np.asarray(pairs).T
        return columns, self.weights[rows], self.cutoffs[rows]


def feedback_logits(images, weights, cutoffs):
    # Scale margins for ranking, not a calibrated posterior.
    return (images @ weights.T - cutoffs) * 6
