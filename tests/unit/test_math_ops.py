"""Unit tests for domain math kernels: normalization, prompt ensembling, few-shot fusion, Sigmoid scoring."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from classifyanything.domain.entities import CategoryItem, Taxonomy
from classifyanything.domain.math_ops import (
    build_category_prompts,
    compile_taxonomy,
    fuse_prototypes,
    l2_normalize,
    score_and_rank,
)


def test_l2_normalize_1d_and_2d() -> None:
    v1 = l2_normalize(np.array([3.0, 4.0], dtype=np.float32))
    assert np.allclose(v1, [0.6, 0.8], atol=1e-6)

    v2 = l2_normalize(np.array([[3.0, 4.0], [0.0, 0.0]], dtype=np.float32))
    assert np.allclose(np.linalg.norm(v2[0]), 1.0, atol=1e-6)
    assert np.allclose(v2[1], [0.0, 0.0], atol=1e-6)


def test_build_category_prompts_chinese_primary_and_aliases() -> None:
    cat = CategoryItem(
        id="c1",
        name="微信收付款码",
        parent_name="二维码",
        aliases=["WeChat Pay QR"],
        description="绿色微信二维码收款页面",
    )
    prompts = build_category_prompts(
        cat,
        zh_templates=["{label}", "一张关于{label}的图片"],
        en_templates=["a photo of {label}"],
    )
    assert "微信收付款码" in prompts
    assert "一张关于微信收付款码的图片" in prompts
    assert "二维码-微信收付款码" in prompts
    assert "a photo of WeChat Pay QR" in prompts
    assert "绿色微信二维码收款页面" in prompts


def test_few_shot_prototype_fusion() -> None:
    t = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    vs = np.array([[0.0, 1.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    fused = fuse_prototypes(t, vs, alpha=0.5)
    assert np.isclose(np.linalg.norm(fused), 1.0, atol=1e-6)
    assert fused[0] > 0.6 and fused[1] > 0.6


def test_sigmoid_independent_scoring_and_unknown_rejection() -> None:
    c1 = CategoryItem(
        id="c1",
        name="猫",
        parent_name="动物",
        prototype=np.array([1.0, 0.0, 0.0], dtype=np.float32),
        threshold=0.5,
    )
    c2 = CategoryItem(
        id="c2",
        name="狗",
        parent_name="动物",
        prototype=np.array([0.0, 1.0, 0.0], dtype=np.float32),
        threshold=0.5,
    )
    compiled = compile_taxonomy(Taxonomy(taxonomy_id="t1", name="t1", categories=[c1, c2]))

    # High cosine match to '猫' -> score near 1.0, not unknown
    preds, is_unknown = score_and_rank(
        np.array([1.0, 0.0, 0.0], dtype=np.float32),
        compiled,
        logit_scale=4.60517,  # exp ~= 100
        logit_bias=-10.0,
        scoring_mode="sigmoid",
        top_k=2,
    )
    assert not is_unknown
    assert preds[0].name == "猫"
    assert preds[0].parent_name == "动物"
    assert preds[0].score > 0.99
    assert preds[1].score < 0.01

    # Orthogonal unrelated image -> both scores < 0.01 -> triggers unknown rejection!
    preds_unk, is_unknown_unk = score_and_rank(
        np.array([0.0, 0.0, 1.0], dtype=np.float32),
        compiled,
        logit_scale=4.60517,
        logit_bias=-10.0,
        scoring_mode="sigmoid",
        top_k=2,
    )
    assert is_unknown_unk is True
    assert preds_unk[0].score < 0.01


def test_adaptive_multilabel_keeps_strong_secondary_and_respects_manual_threshold() -> None:
    # The weaker six would all pass the old fixed threshold on this image.
    cosines = [0.09, 0.089] + [0.05] * 6
    categories = [
        CategoryItem(
            id=str(index), name=f"branch / {index}",
            prototype=np.array([cosine, np.sqrt(1 - cosine**2)], dtype=np.float32),
        )
        for index, cosine in enumerate(cosines)
    ]
    compiled = compile_taxonomy(Taxonomy(taxonomy_id="tree", name="tree", categories=categories))
    image = np.array([1, 0], dtype=np.float32)
    options = dict(logit_scale=100.0, logit_bias=-10.0, multi_label=True, top_k=8,
                   adaptive_multilabel=True)
    predictions, unknown = score_and_rank(image, compiled, **options)
    assert not unknown
    assert [item.category_id for item in predictions] == ["0", "1"]
    offsets = np.array([0.0, 2.0, -4.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    weights = np.zeros_like(compiled.matrix)
    weights[3, 0] = -4.0
    compiled = replace(compiled, cutoff_offsets=offsets, cutoff_weights=weights)
    predictions, unknown = score_and_rank(image, compiled, **options)
    assert not unknown and [item.category_id for item in predictions] == ["0", "2", "3"]
    predictions, unknown = score_and_rank(image, compiled, threshold_override=0.003, **options)
    assert not unknown and len(predictions) == 8
    _, unknown = score_and_rank(-image, compiled, **options)
    assert unknown

