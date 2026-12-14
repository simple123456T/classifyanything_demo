"""Experimental two-root RBF scoring on OpenVINO INT8 SigLIP2 embeddings."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

MODEL_ID = "siglip2-base-patch32-256"
BACKEND = "openvino-int8-cpu"
ROOTS = frozenset(("其他", "涉黄"))
ARTIFACT = "fixed_roots_rbf.npz"


@dataclass(frozen=True)
class FixedRootsClassifier:
    support: np.ndarray
    support_norm: np.ndarray
    coefficients: np.ndarray
    intercept: float
    gamma: float
    threshold: float

    @classmethod
    def load(cls, path: Path) -> FixedRootsClassifier:
        with np.load(path, allow_pickle=False) as artifact:
            if artifact["version"].item() != 1:
                raise ValueError("Unsupported RBF artifact version")
            support = np.ascontiguousarray(artifact["support"], dtype=np.float64)
            coefficients = np.asarray(artifact["coefficients"], dtype=np.float64)
            intercept = float(artifact["intercept"].item())
            gamma = float(artifact["gamma"].item())
            threshold = float(artifact["threshold"].item())
        if (
            support.ndim != 2
            or support.shape[1] != 768
            or not 0 < len(support) <= 4096
            or coefficients.shape != (len(support),)
            or not np.isfinite(support).all()
            or not np.isfinite(coefficients).all()
            or not np.isfinite([intercept, gamma, threshold]).all()
            or gamma <= 0
        ):
            raise ValueError("Invalid RBF parameters")
        support_norm = np.einsum("ij,ij->i", support, support)
        return cls(support, support_norm, coefficients, intercept, gamma, threshold)

    def decision(self, embedding: np.ndarray) -> float:
        vector = np.asarray(embedding, dtype=np.float64).reshape(-1)
        dots = np.einsum("ij,j->i", self.support, vector)
        squared_distances = np.maximum(self.support_norm + (vector @ vector) - 2 * dots, 0)
        kernels = np.exp(-self.gamma * squared_distances)
        return float(kernels @ self.coefficients + self.intercept)

    def predict(self, embedding: np.ndarray) -> str:
        return "涉黄" if self.decision(embedding) >= self.threshold else "其他"
