"""Check name-only normalization, description isolation and unknown rejection."""

from contextlib import closing
from types import SimpleNamespace

import numpy as np
import pytest
from pydantic import ValidationError as SchemaError

from classifyanything.api.schemas import PrepareLabelsRequest
from classifyanything.application.classification_svc import ClassificationService
from classifyanything.core.config import ClassificationConfig
from classifyanything.core.exceptions import ValidationError
from classifyanything.domain.background import load_background
from classifyanything.domain.math_ops import l2_normalize, score_and_rank
from classifyanything.infrastructure.cache.memory_cache import InMemoryCache
from classifyanything.infrastructure.inference.mock_engine import MockTextEngine, MockVisionEngine


def test_background_id_and_shape_are_checked(tmp_path):
    data = tmp_path / "bank.npz"
    np.savez(data, model_id="a", vectors=np.eye(32))
    assert load_background(data, "a", 32).shape == (32, 32)
    with pytest.raises(ValueError):
        load_background(data, "b", 32)
    with pytest.raises(ValueError):
        load_background(data, "a", 512)


def test_name_only_bank_uses_stable_thresholds_and_invalidates_hints(tmp_path):
    data = tmp_path / "bank.npz"
    vision = MockVisionEngine(64)
    vectors = l2_normalize(np.random.default_rng(42).normal(size=(100, 64)))
    np.savez(data, model_id=vision.model_id, vectors=vectors)
    config = ClassificationConfig(background_bank=data, default_threshold=0.5)
    with closing(
        ClassificationService(
            vision_engine=vision,
            text_engine=MockTextEngine(64),
            scheduler=None,
            decoder=SimpleNamespace(),
            preprocessor=SimpleNamespace(),
            fetcher=None,
            config=config,
            cache=InMemoryCache(),
        )
    ) as svc:
        compile_names = svc._compile_adhoc_labels_sync
        label = "人物 / 多人合影"
        original, _ = compile_names([label], 0.5)
        labels = [label] + [f"对象{i}" for i in range(9)]
        many, _ = compile_names(labels, 0.5)
        for a, b in zip(original.background_stats, many.background_stats, strict=True):
            np.testing.assert_allclose(a[0], b[0], atol=1e-6)
        revised, _ = compile_names(labels, 0.5, descriptions={label: "多个人面向镜头合照"})
        assert not np.allclose(revised.matrix[0], many.matrix[0])
        np.testing.assert_allclose(revised.matrix[1:], many.matrix[1:])
        restored, _ = compile_names(labels, 0.5)
        np.testing.assert_allclose(restored.matrix, many.matrix)
        with pytest.raises(ValidationError):
            compile_names(labels, 0.5, descriptions={"不存在": "合照"})
        for tree in (original, many):
            kwargs = {
                "logit_scale": 4,
                "logit_bias": 0,
                "multi_label": True,
                "adaptive_multilabel": True,
            }
            ranked, unknown = score_and_rank(original.matrix[0], tree, **kwargs)
            assert not unknown and ranked[0].name == label
            assert ranked[0].score > 0.5
        _, unknown = score_and_rank(-original.matrix[0], original, **kwargs)
        assert unknown


@pytest.mark.parametrize("invalid", ["  ", "字" * 121, 123])
def test_description_schema(invalid):
    with pytest.raises(SchemaError):
        PrepareLabelsRequest(labels=["类别"], descriptions={"类别": invalid})
