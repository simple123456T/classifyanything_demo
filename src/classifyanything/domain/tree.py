"""Versioned, calibrated tree. The same decision function serves online and release checks."""

from __future__ import annotations

import hashlib
import io
import json
from dataclasses import dataclass, replace

import numpy as np

from classifyanything.core.exceptions import ValidationError
from classifyanything.domain.entities import CompiledTaxonomy
from classifyanything.domain.evaluation import expand
from classifyanything.domain.feedback import feedback_logits


def fingerprint(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


def validate_paths(paths: list[str], descriptions: dict[str, str]) -> None:
    if len(set(paths)) != len(paths) or not 1 <= len(paths) <= 500:
        raise ValidationError("请输入 1 至 500 个不重复的分类路径。")
    known = set(paths)
    for path in paths:
        parts = path.split(" / ")
        if (
            len(parts) > 12
            or not path.isprintable()
            or any(not part or part.strip() != part for part in parts)
        ):
            raise ValidationError("分类名称不能为空，最多支持 12 层。")
        if len(parts) > 1 and " / ".join(parts[:-1]) not in known:
            raise ValidationError(f"请同时提供上级分类：{path}")
    if descriptions.keys() - known:
        raise ValidationError("补充描述必须对应完整分类路径。")


@dataclass(frozen=True)
class Tree:
    version: int
    runtime: str
    paths: list[str]
    descriptions: dict[str, str]
    matrix: np.ndarray
    mean: np.ndarray
    std: np.ndarray
    z: float
    learned: np.ndarray
    weights: np.ndarray
    cutoffs: np.ndarray

    @classmethod
    def compile(
        cls,
        compiled: CompiledTaxonomy,
        descriptions: dict[str, str],
        runtime: str,
        previous: Tree | None,
    ):
        if compiled.background_stats is None or compiled.feedback is not None:
            raise ValueError("Tree compilation requires a clean background model")
        paths = list(compiled.category_names)
        tree = cls(
            (previous.version if previous else 0) + 1,
            runtime,
            paths,
            descriptions,
            compiled.matrix,
            *compiled.background_stats,
            compiled.background_z,
            np.zeros(len(paths), bool),
            np.zeros_like(compiled.matrix),
            np.zeros(len(paths), "f"),
        )
        if previous and previous.runtime == runtime:
            old = {key: i for i, key in enumerate(previous.keys())}
            for i, key in enumerate(tree.keys()):
                if key in old and previous.learned[old[key]]:
                    j = old[key]
                    tree.learned[i] = True
                    tree.weights[i] = previous.weights[j]
                    tree.cutoffs[i] = previous.cutoffs[j]
        return tree

    def keys(self) -> list[str]:
        return [fingerprint([self.runtime, p, self.descriptions.get(p, "")]) for p in self.paths]

    def with_head(self, index: int, weight: np.ndarray, cutoff: float) -> Tree:
        candidate = replace(
            self,
            learned=self.learned.copy(),
            weights=self.weights.copy(),
            cutoffs=self.cutoffs.copy(),
        )
        candidate.learned[index] = True
        candidate.weights[index] = weight
        candidate.cutoffs[index] = cutoff
        return candidate

    def logits(self, x: np.ndarray) -> np.ndarray:
        values = (x @ self.matrix.T - self.mean) / self.std - self.z
        if self.learned.any():
            values[..., self.learned] = feedback_logits(
                x, self.weights[self.learned], self.cutoffs[self.learned]
            )
        return values

    def decide(self, x: np.ndarray) -> dict:
        logits = self.logits(x)
        direct = logits >= 0
        matched = expand(self.paths, direct[None, :])[0]
        scores = 1 / (1 + np.exp(-logits.clip(-40, 40)))
        rows = []
        for i, p in enumerate(self.paths):
            source = "feedback" if self.learned[i] else "reference"
            rows.append(
                {
                    "path": p,
                    "score": round(float(scores[i]), 6),
                    "source": source,
                    "decision": "direct"
                    if direct[i]
                    else "inherited"
                    if matched[i]
                    else "rejected",
                }
            )
        return {
            "version": self.version,
            "matches": [p for p, m in zip(self.paths, matched, strict=True) if m],
            "is_unknown": not bool(matched.any()),
            "details": rows,
        }

    def manifest(self) -> dict:
        return {
            "version": self.version,
            "labels": self.paths,
            "descriptions": self.descriptions,
            "runtime": self.runtime,
            "learned": [p for p, m in zip(self.paths, self.learned, strict=True) if m],
        }

    def dump(self) -> bytes:
        buf = io.BytesIO()
        np.savez(
            buf,
            format=1,
            matrix=self.matrix,
            mean=self.mean,
            std=self.std,
            z=self.z,
            learned=self.learned,
            weights=self.weights,
            cutoffs=self.cutoffs,
        )
        return buf.getvalue()

    @classmethod
    def restore(cls, manifest: str, blob: bytes) -> Tree:
        meta = json.loads(manifest)
        with np.load(io.BytesIO(blob), allow_pickle=False) as d:
            if d["format"].item() != 1:
                raise ValueError("Incompatible tree format")
            tree = cls(
                meta["version"],
                meta["runtime"],
                meta["labels"],
                meta["descriptions"],
                d["matrix"],
                d["mean"],
                d["std"],
                float(d["z"]),
                d["learned"],
                d["weights"],
                d["cutoffs"],
            )
        n = len(tree.paths)
        if (
            tree.matrix.ndim != 2
            or tree.matrix.shape[0] != n
            or tree.weights.shape != tree.matrix.shape
            or tree.learned.dtype != bool
            or any(a.shape != (n,) for a in (tree.mean, tree.std, tree.learned, tree.cutoffs))
            or (tree.std <= 0).any()
            or not all(
                np.isfinite(a).all()
                for a in (tree.matrix, tree.mean, tree.std, tree.z, tree.weights, tree.cutoffs)
            )
        ):
            raise ValueError("Invalid tree artifact")
        return tree
