"""V1 integration checks: real SQLite, mocked towers, incremental feedback and safe publication."""

import io

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from classifyanything.api.app import create_app
from classifyanything.application.tree_worker import process_one, train
from classifyanything.core.config import Settings
from classifyanything.domain.tree import Tree
from classifyanything.infrastructure.inference.mock_engine import MockVisionEngine
from classifyanything.infrastructure.persistence.tree_store import TreeStore

BASE = "/v1/trees/default"
HEADERS = {"X-Workspace-Key": "a" * 64}
BODY = {"version": 0, "labels": ["人物", "人物 / 合影", "人物 / 合影 / 团队", "宠物"]}


@pytest.fixture
def cfg(tmp_path):
    settings = Settings()
    settings.model.device = "mock"
    settings.app.demo_enabled = False
    settings.storage.sqlite_path = str(tmp_path / "legacy.db")
    settings.storage.tree_db = tmp_path / "trees.db"
    settings.classification.background_bank = tmp_path / "ref.npz"
    np.savez(
        settings.classification.background_bank,
        model_id=MockVisionEngine().model_id,
        vectors=np.eye(32, 768),
    )
    return settings


def upload(client, version=1, color="grey"):
    buf = io.BytesIO()
    Image.new("RGB", (96, 96), color).save(buf, format="PNG")
    return client.post(
        BASE + "/classify", data={"version": version}, files={"file": ("image.png", buf.getvalue())}
    )


def test_package_lifecycle_and_isolation(cfg):
    with TestClient(create_app(cfg), headers=HEADERS) as c:
        assert c.get("/ui/v1/").status_code == 200
        assert c.get(BASE).status_code == 404
        assert c.put(BASE, json=BODY).json()["version"] == 1
        assert c.put(BASE, json=BODY).status_code == 409
        assert c.get(BASE, headers={"X-Workspace-Key": "b" * 64}).status_code == 404
        assert c.get("/v1/trees/other").status_code == 404
        r = upload(c)
        assert r.status_code == 200
        original = r.json()
        assert original["is_unknown"] == (not original["matches"])
        assert len(original["details"]) == 4
        assert (
            c.put(BASE, json={**BODY, "version": 1, "descriptions": {"宠物": "家里的小狗"}}).json()[
                "version"
            ]
            == 2
        )
        assert upload(c).status_code == 409
        assert (
            c.post(
                BASE + "/feedback",
                json={"feedback_token": original["feedback_token"], "answers": {"宠物": True}},
            ).status_code
            == 409
        )
        assert c.post(BASE + "/restore", json={"version": 2, "target": 1}).json()["version"] == 3
        assert [v["version"] for v in c.get(BASE).json()["history"]] == [3, 2, 1]
    with TestClient(create_app(cfg), headers=HEADERS) as c:

        def fail(*args):
            raise AssertionError("Must not re-encode labels")

        c.app.state.container.text_engine.encode_texts = fail
        assert upload(c, 3).json()["details"] == original["details"]
    cfg.classification.background_z = 3
    with TestClient(create_app(cfg), headers=HEADERS) as c:
        assert not c.get(BASE).json()["compatible"]
        assert upload(c, 3).status_code == 503
        assert c.put(BASE, json={**BODY, "version": 3}).json()["version"] == 4
        assert upload(c, 4).status_code == 200


def test_partial_and_complete_review(cfg):
    with TestClient(create_app(cfg), headers=HEADERS) as c:
        c.put(BASE, json=BODY).raise_for_status()
        token = upload(c).json()["feedback_token"]
        data = {"feedback_token": token, "answers": {"人物 / 合影": True}}
        assert (
            c.post(BASE + "/feedback", json=data, headers={"X-Workspace-Key": "b" * 64}).status_code
            == 404
        )
        assert c.post(BASE + "/feedback", json={**data, "validation": True}).status_code == 400
        assert c.post(BASE + "/feedback", json=data).json()["recorded"] == 1
        assert (
            c.post(BASE + "/feedback", json={**data, "answers": {"人物": False}}).status_code == 400
        )
        assert (
            c.post(BASE + "/feedback", json={**data, "answers": {"宠物": False}}).status_code == 200
        )
        full = {
            "feedback_token": token,
            "validation": True,
            "answers": dict.fromkeys(BODY["labels"], False),
        }
        assert c.post(BASE + "/feedback", json=full).status_code == 400
        full["feedback_token"] = upload(c, color="blue").json()["feedback_token"]
        assert c.post(BASE + "/feedback", json=full).status_code == 200
        assert c.get(BASE).json()["pending"]
        store = TreeStore(cfg.storage.tree_db)
        assert process_one(store) and not process_one(store)
        status = c.get(BASE).json()
        assert status["training_images"] == status["validation_images"] == 1
        counts = status["report"]["classes"]
        assert counts["人物"]["positive"] == counts["人物"]["negative"] == 0
        assert counts["宠物"]["negative"] == counts["人物 / 合影"]["positive"] == 1
        assert status["version"] == 1 and not status["pending"]


@pytest.mark.parametrize(
    "labels", [["A", "A"], ["A / B"], ["  "], ["A", "A /  B"], ["A", "A / B / C"]]
)
def test_invalid_tree(cfg, labels):
    with TestClient(create_app(cfg), headers=HEADERS) as c:
        assert c.put(BASE, json={"labels": labels, "version": 0}).status_code == 400


def target():
    return Tree(
        1,
        "r",
        ["A", "A / B", "A / B / C"],
        {},
        np.tile([0.0, 1.0], (3, 1)),
        np.zeros(3),
        np.ones(3),
        2,
        np.zeros(3, bool),
        np.zeros((3, 2)),
        np.zeros(3),
    )


def test_hierarchy_rejection_and_direct_evidence():
    t = target()
    x = np.array([1.0, 0.0])
    assert t.decide(x)["is_unknown"]
    assert t.with_head(0, x, 0.5).decide(x)["matches"] == ["A"]
    data = t.with_head(2, x, 0.5).decide(x)
    assert data["matches"] == t.paths
    assert [r["decision"] for r in data["details"]] == ["inherited", "inherited", "direct"]
    assert data["details"][2]["source"] == "feedback"


def test_learning_worker_and_stale_job(tmp_path):
    t = target()
    key = ("owner", "name")
    db = TreeStore(tmp_path / "trees.db")
    db.publish(key, t, "create")
    for i in range(40):
        label = i % 2 == 0
        vector = np.array([1.0, 0.0] if label else [-1.0, 0.0])
        answers = dict.fromkeys(t.paths, label) if i >= 20 else {t.paths[-1]: label}
        db.review(key, t, str(i), vector, answers, i >= 20)
    _, ticket, _, rows = db.next_job()
    candidate, report = train(t, rows)
    assert candidate.version == 2 and report["published"] == [t.paths[-1]]
    assert train(t, rows[:0])[0] is None
    assert train(candidate, rows)[0] is None
    db.review(key, t, "41", np.array([1.0, 0.0]), {t.paths[-1]: True}, False)
    assert not db.finish(key, ticket, 1, candidate, report)
    assert db.read(key).version == 1
    assert process_one(db)
    new = db.read(key)
    assert new.version == 2 and new.learned.tolist() == [False, False, True]
    assert new.decide(np.array([1.0, 0.0]))["matches"] == t.paths
    assert not new.decide(np.array([-1.0, 0.0]))["matches"]
    assert db.read(key, 1).version == 1


def test_old_api_does_not_enable_v1_by_default(cfg):
    cfg.storage.tree_db = None
    with TestClient(create_app(cfg)) as c:
        assert c.get(BASE).status_code == 404


def test_review_is_nonbinding_and_private(cfg, monkeypatch):
    from classifyanything.application.second_opinion import Reviewer

    cfg.classification.review_model_dir = cfg.storage.tree_db.parent
    monkeypatch.setattr(
        Reviewer,
        "submit",
        lambda self, content, details: {"state": "complete", "root": "人物", "suggestion": "yes"},
    )
    with TestClient(create_app(cfg), headers=HEADERS) as c:
        c.put(BASE, json=BODY).raise_for_status()
        initial = upload(c).json()
        receipt = {"feedback_token": initial["feedback_token"]}
        assert c.post(BASE + "/opinion", json=receipt).json() == initial["review"]
        assert (
            c.post(
                BASE + "/opinion", json=receipt, headers={"X-Workspace-Key": "c" * 64}
            ).status_code
            == 404
        )
        assert not c.get(BASE).json()["training_images"]
        assert c.get(BASE).json()["version"] == 1
        c.put(BASE, json={**BODY, "version": 1}).raise_for_status()
        assert c.post(BASE + "/opinion", json=receipt).status_code == 409


async def test_opinion_limits_and_timeout(tmp_path):
    import asyncio

    from classifyanything.application.second_opinion import Reviewer, ambiguous_root

    items = [
        {"path": "人物", "score": 0.49},
        {"path": "人物 / 合影", "score": 0.79},
        {"path": "动物", "score": 0.51},
    ]
    assert ambiguous_root(items) == "动物" and ambiguous_root(items[:2]) is None
    reviewer = Reviewer(tmp_path, timeout=0.001)
    future = asyncio.get_running_loop().create_future()
    reviewer.running = future
    assert reviewer.submit(b"", items)["state"] == "busy"
    status = {"state": "pending"}
    task = asyncio.create_task(reviewer.finish(future, status))
    await asyncio.sleep(0.02)
    assert status["state"] == "timeout"
    future.set_result(1)
    await task
    assert status["state"] == "timeout"
    future = asyncio.get_running_loop().create_future()
    future.set_result(0.1)
    status = {"state": "pending"}
    await reviewer.finish(future, status)
    assert status == {"state": "complete", "suggestion": "no"}


def test_candidate_cannot_add_parent_false_accepts():
    t = target()
    keys = t.keys()
    rows = []
    for i in range(20):
        pos = i % 2 == 0
        rows.append((False, np.array([1.0, 0.0] if pos else [-1.0, 0.0]), {keys[-1]: pos}))
    for i in range(21):
        pos = i < 10
        rows.append(
            (True, np.array([1.0, 0.0] if i <= 10 else [-1.0, 0.0]), dict.fromkeys(keys, pos))
        )
    candidate, report = train(t, rows)
    assert candidate is None
    entry = report["classes"][t.paths[-1]]
    assert entry["after"]["precision"] > 0.9 and entry["status"] == "rejected"


def test_edit_invalidation_is_per_path(cfg):
    with TestClient(create_app(cfg), headers=HEADERS) as c:
        c.put(BASE, json=BODY).raise_for_status()
        store = c.app.state.trees.store
        import hashlib

        key = (hashlib.sha256(HEADERS["X-Workspace-Key"].encode()).hexdigest(), "default")
        from dataclasses import replace

        tree = store.read(key)
        tree = tree.with_head(0, tree.matrix[0], 0).with_head(3, tree.matrix[3], 0)
        store.publish(key, replace(tree, version=2), "learning")
        updated = c.put(BASE, json={**BODY, "version": 2, "descriptions": {"宠物": "猫狗"}}).json()
        assert updated["learned"] == ["人物"]
        assert c.post(BASE + "/restore", json={"version": 3, "target": 2}).json()["learned"] == [
            "人物",
            "宠物",
        ]
