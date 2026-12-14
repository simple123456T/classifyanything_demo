"""Regression tests for calibrated, opt-in small trees."""

from contextlib import closing
from types import SimpleNamespace

import numpy as np

from classifyanything.application.classification_svc import ClassificationService
from classifyanything.core.config import AdaptiveLabel, ClassificationConfig
from classifyanything.domain.math_ops import score_and_rank
from classifyanything.infrastructure.cache.memory_cache import InMemoryCache
from classifyanything.infrastructure.inference.mock_engine import MockTextEngine


def test_small_tree_requires_exact_profiles_compact_mode_and_calibration(tmp_path):
    labels = ["人物", "人物 / 成年人", "人物 / 未成年", "人物 / 多人合影"]
    artifact = tmp_path / "calibration.npz"
    np.savez(artifact, names=[labels[0]], weights=np.ones((1, 768)), bias=[2.0])
    config = ClassificationConfig(
        compact_calibration=artifact,
        adaptive_labels={
            name: AdaptiveLabel(prompts=[name + "照片"], cutoff_offset=0.5) for name in labels
        },
    )

    def service(size=192):
        return ClassificationService(
            vision_engine=SimpleNamespace(model_id="siglip2-base-patch32-256", compact_size=size),
            text_engine=MockTextEngine(),
            cache=InMemoryCache(),
            config=config,
            decoder=SimpleNamespace(),
            preprocessor=SimpleNamespace(),
            scheduler=None,
            fetcher=None,
        )

    with closing(service()) as svc:
        baseline, _ = svc._compile_adhoc_labels_sync(labels, 0.003, True)
        assert baseline.cutoff_offsets is None
    config.compact_small_tree = set(labels)
    with closing(service()) as svc:
        for names, auto in [(labels[:-1], True), (labels + ["其他"], True), (labels, False)]:
            tree, _ = svc._compile_adhoc_labels_sync(names, 0.003, auto)
            assert tree.cutoff_offsets is None
        tree, _ = svc._compile_adhoc_labels_sync(labels[::-1], 0.003, True)
        assert not np.allclose(tree.matrix[::-1], baseline.matrix)
        np.testing.assert_allclose(tree.cutoff_offsets, [0.5, 0.5, 0.5, 2.5])
        assert np.all(tree.cutoff_weights[-1] == 1) and not tree.cutoff_weights[:-1].any()
    with closing(service(256)) as svc:
        assert svc._compile_adhoc_labels_sync(labels, 0.003, True)[0].cutoff_offsets is None
    config.compact_calibration = None
    with closing(service()) as svc:
        fallback, _ = svc._compile_adhoc_labels_sync(labels, 0.003, True)
        np.testing.assert_array_equal(fallback.matrix, baseline.matrix)


def test_small_tree_uses_fixed_anchor_with_offsets_and_respects_overrides():
    from classifyanything.domain.entities import CompiledTaxonomy

    # All raw scores are sigmoid(-6) = 0.00247, just below the fixed threshold.
    tree = CompiledTaxonomy(
        taxonomy_id="_adhoc",
        name="test",
        version=0,
        model_id="test",
        default_threshold=0.003,
        category_ids=("a", "b", "c"),
        category_names=("a", "b", "c"),
        parent_ids=(None,) * 3,
        parent_names=(None,) * 3,
        thresholds=np.full(3, 0.003),
        matrix=np.array([[0, 1]] * 3, dtype=np.float32),
        cutoff_offsets=np.array([0, -1, 0]),
        cutoff_weights=np.array([[0, 0], [0, 0], [-1, 0]]),
    )
    options = {
        "logit_scale": 100,
        "logit_bias": -6,
        "multi_label": True,
        "adaptive_multilabel": True,
    }
    image = np.array([1, 0], dtype=np.float32)
    predictions, unknown = score_and_rank(image, tree, **options)
    assert not unknown and {p.name for p in predictions} == {"b", "c"}
    predictions, unknown = score_and_rank(-image, tree, **options)
    assert not unknown and [p.name for p in predictions] == ["b"]
    _, unknown = score_and_rank(image, tree, threshold_override=0.003, **options)
    assert unknown
