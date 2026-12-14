"""Regression tests for open-set evaluation, class hints and correction artifacts."""

import json
from contextlib import closing
from types import SimpleNamespace

import numpy as np
import pytest

from classifyanything.application.classification_svc import ClassificationService
from classifyanything.core.config import ClassificationConfig
from classifyanything.domain.evaluation import Trial, diverse_bank, expand
from classifyanything.domain.feedback import Feedback, annotations, feedback_logits, fit
from classifyanything.domain.math_ops import score_and_rank
from classifyanything.domain.semantics import load_hints, resolve_hints
from classifyanything.infrastructure.cache.memory_cache import InMemoryCache
from classifyanything.infrastructure.inference.mock_engine import MockTextEngine, MockVisionEngine


def test_protocol_expands_both_sides_and_keeps_rejections():
    paths = ["A", "A / B", "A / B / C"]
    trial = Trial(
        paths,
        np.array([[0, 0, 1], [0, 0, 0], [0, 0, 0], [1, 1, 1]], bool),
        np.array([1, 1, 1, 0], bool),
    )
    metrics = trial.evaluate(np.array([[0, 0, 0.5], [0, 0, 0.49], [0.5, 0, 0], [0, 0, 0]]))
    assert (metrics["tp"], metrics["fp"], metrics["fn"]) == (3, 1, 0)
    assert metrics["exact"] == 2 and metrics["negatives"] == 2 and metrics["false_accepts"] == 1
    with pytest.raises(ValueError):
        trial.evaluate(np.full((4, 3), np.nan))
    with pytest.raises(ValueError):
        expand(["A", "A"], np.zeros((1, 2), bool))


def test_diverse_bank_never_uses_excluded_or_duplicate_content():
    x = np.eye(4)[[0, 1, 1, 2, 2, 3]]
    hashes = ["held", "a", "b", "c", "c", "d"]
    selected = diverse_bank(x, hashes, excluded={"held"}, limit=10)
    assert len(selected) == 3 and 0 not in selected
    assert len(set(np.array(hashes)[selected])) == 3
    with pytest.raises(ValueError):
        diverse_bank(x, hashes, excluded=set(hashes), limit=5)


def test_hints_prioritize_explicit_description_and_handle_missing_entries(tmp_path):
    dest = tmp_path / "hints.json"
    assert not load_hints(dest)
    dest.write_text(
        json.dumps({"A": " text ", "B": "<|im_start|>", "C": 4, "D": "x" * 121}), encoding="utf8"
    )
    hints = load_hints(dest)
    assert hints == {"A": "text"}
    result = resolve_hints(["A", "B / 合影"], hints, {"A": "my hint"})
    assert result["A"] == "my hint" and "多人" in result["B / 合影"]


def test_feedback_null_is_unknown_empty_is_negative_and_holdout_is_protected():
    items = [
        {"path": "one", "labels": ["X / Y"]},
        {"sha256": "b", "labels": []},
        {"sha256": "c", "labels": None},
        {"sha256": "d", "labels": ["X"]},
    ]
    ids, y = annotations(
        ["X", "X / Y"], items, ["a", "b", "c", "d"], path_hashes={"one": "a"}, excluded={"d"}
    )
    assert ids.tolist() == [0, 1] and y.tolist() == [[True, True], [False, False]]
    with pytest.raises(ValueError):
        annotations(["X"], [{"sha256": "a", "labels": ["X"]}, {"sha256": "a", "labels": []}], ["a"])
    with pytest.raises(ValueError):
        annotations(["X"], [{"sha256": "a", "labels": ["Y"]}], ["a"])


def test_learn_only_supported_classes_and_skip_nonseparable_data():
    x = np.eye(2)[[0] * 8 + [1] * 12]
    y = np.zeros((20, 2), bool)
    y[:8, 0] = True
    y[:3, 1] = True
    cols, w, c = fit(x, y)
    assert cols.tolist() == [0]
    assert np.array_equal(feedback_logits(x, w, c) >= 0, y[:, [0]])
    assert not len(fit(x, y[:, 1:])[0])
    assert not len(fit(np.tile([1.0, 0.0], (20, 1)), y)[0])


def service(config):
    return ClassificationService(
        vision_engine=MockVisionEngine(32),
        text_engine=MockTextEngine(32),
        cache=InMemoryCache(),
        config=config,
        decoder=SimpleNamespace(),
        preprocessor=SimpleNamespace(target_size=224),
        scheduler=None,
        fetcher=None,
    )


def test_auto_cues_are_opt_in_and_user_edits_invalidate_only_their_path(tmp_path):
    hints = tmp_path / "hints.json"
    hints.write_text(json.dumps({"父 / 子": "自动描述"}), encoding="utf8")
    labels = ["父 / 子", "另一个"]
    cfg = ClassificationConfig(auto_description_file=hints)
    with closing(service(cfg)) as svc:
        ref, _ = svc._compile_adhoc_labels_sync(labels, 0.5)
        manual, _ = svc._compile_adhoc_labels_sync(
            labels, 0.5, descriptions={labels[0]: "用户描述"}
        )
    cfg.auto_descriptions = True
    with closing(service(cfg)) as svc:
        auto, _ = svc._compile_adhoc_labels_sync(labels, 0.5)
        edited, _ = svc._compile_adhoc_labels_sync(
            labels, 0.5, descriptions={labels[0]: "用户描述"}
        )
        assert not np.allclose(auto.matrix[0], ref.matrix[0])
        np.testing.assert_allclose(edited.matrix[0], manual.matrix[0])
        np.testing.assert_allclose(edited.matrix[1], auto.matrix[1])
        np.testing.assert_allclose(
            svc._compile_adhoc_labels_sync(labels, 0.5)[0].matrix, auto.matrix
        )


def test_runtime_binds_only_matching_feedback_and_respects_overrides(tmp_path):
    bank = tmp_path / "bank.npz"
    artifact = tmp_path / "model.npz"
    model = MockVisionEngine(32).model_id
    np.savez(bank, model_id=model, vectors=np.eye(32))
    cfg = ClassificationConfig(background_bank=bank, default_threshold=0.5)
    with closing(service(cfg)) as svc:
        ref, _ = svc._compile_adhoc_labels_sync(["猫"], 0.5)
    np.savez(
        artifact,
        model_id=model,
        version=1,
        paths=["猫"],
        texts=ref.matrix,
        weights=-ref.matrix,
        cutoffs=[0.0],
        size=224,
        backend="mock-cpu",
    )
    with pytest.raises(ValueError):
        Feedback.load(artifact, "other", 32)
    with pytest.raises(ValueError):
        Feedback.load(artifact, model, 64)
    cfg.feedback_file = artifact
    with closing(service(cfg)) as svc:
        compiled, _ = svc._compile_adhoc_labels_sync(["猫"], 0.5)
        assert compiled.feedback is not None
        assert svc._feedback.bind(["猫"], ref.matrix, "mock-cpu", 256) is None
        assert svc._feedback.bind(["猫"], ref.matrix, "other", 224) is None
        opts = {"logit_scale": 4.0, "logit_bias": 0.0, "multi_label": True}
        assert not score_and_rank(-ref.matrix[0], compiled, **opts)[1]
        assert score_and_rank(-ref.matrix[0], compiled, threshold_override=1.0, **opts)[1]
        assert (
            svc._compile_adhoc_labels_sync(["猫"], 0.5, descriptions={"猫": "白猫"})[0].feedback
            is None
        )
        assert svc._compile_adhoc_labels_sync(["宠物 / 猫"], 0.5)[0].feedback is None
