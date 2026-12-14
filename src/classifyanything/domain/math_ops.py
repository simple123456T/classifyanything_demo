"""Pure NumPy mathematical kernels for open-vocabulary classification.

All hot-path operations run in <0.15 ms for K <= 1000 categories on CPU.
"""

from __future__ import annotations

import math
import re

import numpy as np

from classifyanything.domain.entities import (
    CategoryItem,
    CompiledTaxonomy,
    Prediction,
    Taxonomy,
)
from classifyanything.domain.feedback import feedback_logits

_CJK_RE = re.compile(r"[\u4e00-\u9fff]")


def l2_normalize(vectors: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """L2-normalize 1D (D,) or 2D (N, D) float32 arrays safely."""
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        norm = float(np.linalg.norm(arr))
        return arr / max(norm, eps)
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    return arr / np.maximum(norms, eps)


def build_category_prompts(
    category: CategoryItem,
    zh_templates: list[str],
    en_templates: list[str],
) -> list[str]:
    """Generate Chinese-primary + English-auxiliary prompt ensemble for a category.

    Note: All prompts are averaged offline into ONE vector -> +0.00ms online latency.
    """
    prompts: list[str] = []
    # Include parent context softly when present for hierarchical disambiguation
    names = [category.name]
    if category.parent_name and category.parent_name not in category.name:
        names.append(f"{category.parent_name}-{category.name}")

    for name in names:
        templates = zh_templates if _CJK_RE.search(name) else en_templates
        for tmpl in templates:
            prompts.append(tmpl.format(label=name))

    if category.description:
        prompts.append(category.description.strip())

    for alias in category.aliases:
        alias_clean = alias.strip()
        if not alias_clean:
            continue
        templates = zh_templates if _CJK_RE.search(alias_clean) else en_templates
        for tmpl in templates[:2]:
            prompts.append(tmpl.format(label=alias_clean))

    # Deduplicate while preserving deterministic order
    seen: set[str] = set()
    unique: list[str] = []
    for p in prompts:
        if p and p not in seen:
            seen.add(p)
            unique.append(p)
    return unique or [category.name]


def build_label_prompts(
    label: str,
    zh_templates: list[str],
    en_templates: list[str],
) -> list[str]:
    """Prompt ensemble for ad-hoc inline label strings."""
    templates = zh_templates if _CJK_RE.search(label) else en_templates
    return [tmpl.format(label=label) for tmpl in templates]


def fuse_prototypes(
    text_vec: np.ndarray,
    visual_vecs: np.ndarray | None = None,
    alpha: float = 0.35,
) -> np.ndarray:
    """Spherical linear blend of text prototype and optional few-shot visual prototype.

    w_c = norm((1 - alpha) * t_c + alpha * v_bar_c)
    """
    t = l2_normalize(text_vec)
    if visual_vecs is None or visual_vecs.size == 0:
        return t
    v_arr = np.asarray(visual_vecs, dtype=np.float32)
    if v_arr.ndim == 2:
        v_mean = l2_normalize(v_arr.mean(axis=0))
    else:
        v_mean = l2_normalize(v_arr)
    clamped_alpha = float(np.clip(alpha, 0.0, 1.0))
    return l2_normalize((1.0 - clamped_alpha) * t + clamped_alpha * v_mean)


def compile_taxonomy(taxonomy: Taxonomy, few_shot_alpha: float = 0.35) -> CompiledTaxonomy:
    """Pack a Taxonomy into an immutable C-contiguous matrix ready for L1 caching."""
    if not taxonomy.categories:
        raise ValueError(f"Taxonomy '{taxonomy.taxonomy_id}' has no categories")

    vectors: list[np.ndarray] = []
    vis_vectors: list[np.ndarray] = []
    has_vis: list[bool] = []
    thresholds: list[float] = []
    cat_ids: list[str] = []
    cat_names: list[str] = []
    parent_ids: list[str | None] = []
    parent_names: list[str | None] = []

    any_visual = any(c.visual_prototype is not None for c in taxonomy.categories)
    dim = 0
    for cat in taxonomy.categories:
        if cat.prototype is None:
            raise ValueError(f"Category '{cat.id}' is missing a compiled prototype vector")
        norm_p = l2_normalize(cat.prototype)
        dim = norm_p.shape[0]
        vectors.append(norm_p)
        thresholds.append(
            float(cat.threshold)
            if cat.threshold is not None
            else float(taxonomy.default_threshold)
        )
        cat_ids.append(cat.id)
        cat_names.append(cat.name)
        parent_ids.append(cat.parent_id)
        parent_names.append(cat.parent_name)

    if any_visual:
        for cat in taxonomy.categories:
            if cat.visual_prototype is not None:
                vis_vectors.append(l2_normalize(cat.visual_prototype))
                has_vis.append(True)
            else:
                vis_vectors.append(np.zeros(dim, dtype=np.float32))
                has_vis.append(False)

    matrix = np.ascontiguousarray(np.vstack(vectors), dtype=np.float32)
    visual_matrix = (
        np.ascontiguousarray(np.vstack(vis_vectors), dtype=np.float32) if any_visual else None
    )
    has_visual_mask = np.asarray(has_vis, dtype=bool) if any_visual else None
    thresh_arr = np.asarray(thresholds, dtype=np.float32)

    return CompiledTaxonomy(
        taxonomy_id=taxonomy.taxonomy_id,
        name=taxonomy.name,
        version=taxonomy.version,
        model_id=taxonomy.model_id,
        default_threshold=float(taxonomy.default_threshold),
        category_ids=tuple(cat_ids),
        category_names=tuple(cat_names),
        parent_ids=tuple(parent_ids),
        parent_names=tuple(parent_names),
        thresholds=thresh_arr,
        matrix=matrix,
        visual_matrix=visual_matrix,
        has_visual_mask=has_visual_mask,
        few_shot_alpha=float(few_shot_alpha),
    )


def score_and_rank(
    image_embedding: np.ndarray,
    compiled: CompiledTaxonomy,
    *,
    logit_scale: float,
    logit_bias: float,
    scoring_mode: str = "sigmoid",
    top_k: int = 5,
    threshold_override: float | None = None,
    multi_label: bool = False,
    candidate_mask: np.ndarray | None = None,
    adaptive_multilabel: bool = False,
) -> tuple[list[Prediction], bool]:
    """Compute calibrated probabilities, apply threshold/unknown rejection, and rank Top-K.

    Uses modality-gap-safe score-level fusion when few-shot visual prototypes are present,
    and ranks strictly on unclipped logits to guarantee zero tie saturation.
    """
    img_vec = l2_normalize(image_embedding)
    # Single BLAS SGEMV: (K, D) @ (D,) -> (K,)
    cosines = compiled.matrix @ img_vec

    # Modality-gap-safe few-shot calibration: rescale image-image cosine (~0.5-0.85)
    # onto the image-text cosine manifold (~0.08-0.25) before blending so Sigmoid bias stays calibrated!
    effective_cosines = cosines
    if compiled.visual_matrix is not None and compiled.has_visual_mask is not None:
        vis_cos = compiled.visual_matrix @ img_vec
        # Map visual cosine [0.25, 0.90] -> text-equivalent cosine [0.0, 0.26]
        vis_aligned = np.clip((vis_cos - 0.25) * 0.40, -0.05, 0.30)
        alpha = float(np.clip(compiled.few_shot_alpha, 0.0, 1.0))
        blended = (1.0 - alpha) * cosines + alpha * vis_aligned
        effective_cosines = np.where(compiled.has_visual_mask, blended, cosines)

    scale = math.exp(logit_scale) if logit_scale < 20.0 else logit_scale
    if scoring_mode == "sigmoid":
        logits = effective_cosines * scale + logit_bias
        if compiled.background_stats is not None:
            mean, std = compiled.background_stats
            logits = (effective_cosines - mean) / std - compiled.background_z
            if compiled.feedback is not None:
                columns, weights, cutoffs = compiled.feedback
                logits[columns] = feedback_logits(img_vec, weights, cutoffs)
        logits_clipped = np.clip(logits, -40.0, 40.0)
        scores = 1.0 / (1.0 + np.exp(-logits_clipped))
    else:
        logits = effective_cosines * scale
        shifted = logits - float(np.max(logits))
        exps = np.exp(shifted)
        scores = exps / float(np.sum(exps))

    num_classes = len(compiled.category_ids)
    k = max(1, min(top_k, num_classes))

    if threshold_override is not None:
        thresholds = np.full(num_classes, float(threshold_override), dtype=np.float32)
    elif compiled.background_stats is not None:
        thresholds = compiled.thresholds
    elif adaptive_multilabel and multi_label and scoring_mode == "sigmoid" and (
        num_classes >= 8 or (compiled.cutoff_offsets is not None and 0 < compiled.default_threshold < 1)
    ):
        if num_classes >= 8:
            # A high background raises many unrelated scores together.
            background = float(logits.mean())
            peak = float(logits.max())
            cutoff = np.clip(0.65 * peak + 0.35 * (background + 2.5), -9.0, -1.0)
        else:
            # For a profiled small tree, anchor offsets to the fixed threshold.
            t = compiled.default_threshold
            cutoff = math.log(t / (1.0 - t))
        # Adjust each logit cutoff before converting it to a score threshold.
        boundaries = cutoff + compiled.cutoff_offsets if compiled.cutoff_offsets is not None else cutoff
        if compiled.cutoff_weights is not None:
            boundaries = boundaries + compiled.cutoff_weights @ img_vec
        thresholds = 1.0 / (1.0 + np.exp(-np.clip(boundaries, -40.0, 40.0)))
    else:
        thresholds = compiled.thresholds

    # Always rank on unclipped logits so saturated scores near 1.0 never tie falsely
    if candidate_mask is not None:
        # Keep scores calibrated across all candidates before ranking the selected branch.
        eligible = np.flatnonzero(candidate_mask)
        top_indices = eligible[np.argsort(-logits[eligible])[:k]]
    elif num_classes <= 64 or k >= num_classes:
        top_indices = np.argsort(-logits)[:k]
    else:
        part = np.argpartition(-logits, k - 1)[:k]
        top_indices = part[np.argsort(-logits[part])]

    passed_mask = scores >= thresholds
    if candidate_mask is not None:
        passed_mask &= candidate_mask
    is_unknown = not bool(np.any(passed_mask))

    if multi_label:
        passed_indices = np.flatnonzero(passed_mask)
        if passed_indices.size > 0:
            ordered = passed_indices[np.argsort(-logits[passed_indices])][:k]
            chosen_indices = ordered
        else:
            chosen_indices = top_indices
    else:
        chosen_indices = top_indices

    predictions = [
        Prediction(
            category_id=compiled.category_ids[idx],
            name=compiled.category_names[idx],
            score=round(float(scores[idx]), 6),
            parent_id=compiled.parent_ids[idx],
            parent_name=compiled.parent_names[idx],
            raw_cosine=round(float(effective_cosines[idx]), 6),
        )
        for idx in chosen_indices
    ]
    return predictions, is_unknown
