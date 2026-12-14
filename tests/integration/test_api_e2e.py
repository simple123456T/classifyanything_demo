"""End-to-end FastAPI integration tests using mock engines and an embedded real HTTP image server."""

from __future__ import annotations

import io
import json
import socket
import threading
import time
from pathlib import Path

import uvicorn
from fastapi import FastAPI, Response
from fastapi.testclient import TestClient
from PIL import Image

from classifyanything.api.app import create_app
from classifyanything.application.fixed_roots import BACKEND
from classifyanything.core.config import Settings
from classifyanything.infrastructure.inference.mock_engine import MockVisionEngine


def _make_sample_jpeg() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (640, 480), (20, 180, 90)).save(buf, format="JPEG")
    return buf.getvalue()


def _start_tiny_http_image_host(jpeg_bytes: bytes) -> tuple[uvicorn.Server, threading.Thread, str]:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = int(s.getsockname()[1])

    img_app = FastAPI()

    @img_app.get("/pic/sample.pic")
    async def get_sample() -> Response:
        # Deliberately serve JPEG bytes behind a .pic extension to test magic-byte sniffing!
        return Response(content=jpeg_bytes, media_type="application/octet-stream")

    cfg = uvicorn.Config(img_app, host="127.0.0.1", port=port, log_level="error", access_log=False)
    srv = uvicorn.Server(cfg)
    th = threading.Thread(target=srv.run, daemon=True)
    th.start()
    deadline = time.monotonic() + 5.0
    while not srv.started and time.monotonic() < deadline:
        time.sleep(0.02)
    return srv, th, f"http://127.0.0.1:{port}/pic/sample.pic"


def test_full_api_lifecycle_taxonomies_url_batch_file_and_ui(tmp_path: Path) -> None:
    jpeg_bytes = _make_sample_jpeg()
    srv, th, img_url = _start_tiny_http_image_host(jpeg_bytes)

    settings = Settings()
    settings.model.device = "mock"
    settings.storage.sqlite_path = str(tmp_path / "test.db")
    settings.app.demo_enabled = True
    settings.app.local_dataset_dir = str(tmp_path / "empty_ds")

    app = create_app(settings)
    try:
        with TestClient(app) as client:
            # 1. Health, Ready, Metrics, and Web UI
            assert client.get("/healthz").status_code == 200
            r_ready = client.get("/readyz")
            assert r_ready.status_code == 200
            ready_body = r_ready.json()
            assert ready_body["status"] == "ready"
            assert ready_body["active_device"] == "mock"
            assert "mock" in ready_body["available_devices"]
            assert client.get("/metrics").status_code == 200
            r_rt = client.get("/v1/runtime/status")
            assert r_rt.status_code == 200
            assert r_rt.json()["active_device"] == "mock"
            # Idempotent switch to current device succeeds; unavailable device fails 400
            assert client.post("/v1/runtime/device", json={"device": "mock"}).status_code == 200
            assert client.post("/v1/runtime/device", json={"device": "cuda"}).status_code == 400
            r_ui = client.get("/ui/")
            assert r_ui.status_code == 200
            assert "ClassifyAnything" in r_ui.text
            assert "deviceSwitch" in r_ui.text

            # 2. Create Managed Taxonomy
            r_tax = client.post(
                "/v1/taxonomies",
                json={
                    "taxonomy_id": "biz_v1",
                    "name": "业务测试体系",
                    "default_threshold": 0.01,
                    "categories": [
                        {"id": "c1", "name": "宠物猫", "parent_name": "动物", "aliases": ["cat"]},
                        {"id": "c2", "name": "发票", "parent_name": "文档", "aliases": ["invoice"]},
                        {"id": "c3", "name": "麻将", "parent_name": "赌博", "aliases": ["mahjong"]},
                    ],
                },
            )
            assert r_tax.status_code == 200
            assert r_tax.json()["version"] == 1
            assert r_tax.json()["category_count"] == 3

            # 3. Cold URL Classification (magic-byte decode of .pic URL)
            r_cold = client.post(
                "/v1/classify/url",
                json={
                    "image_url": img_url,
                    "taxonomy_id": "biz_v1",
                    "top_k": 3,
                    "use_embedding_cache": True,
                },
            )
            assert r_cold.status_code == 200
            body_cold = r_cold.json()
            assert body_cold["embedding_cache_hit"] is False
            assert body_cold["image_meta"]["format"] == "JPEG"
            assert len(body_cold["predictions"]) == 3
            assert "X-Latency-Total-Ms" in r_cold.headers

            # Gallery evaluations need every matching path, even past the old top-100 limit.
            labels = ["动物", "动物 / 宠物", "动物 / 宠物 / 猫", "场所"]
            labels.extend(f"场所 / 地点{i}" for i in range(100))
            all_hits = client.post(
                "/v1/classify/url",
                json={
                    "image_url": img_url,
                    "labels": labels,
                    "multi_label": True,
                    "threshold": 0,
                    "top_k": len(labels),
                },
            )
            assert all_hits.status_code == 200
            assert {item["name"] for item in all_hits.json()["predictions"]} == set(labels)

            # 4. Warm 3KB Embedding Cache Hit on second call
            r_warm = client.post(
                "/v1/classify/url",
                json={
                    "image_url": img_url,
                    "taxonomy_id": "biz_v1",
                    "top_k": 3,
                    "use_embedding_cache": True,
                },
            )
            assert r_warm.status_code == 200
            assert r_warm.json()["embedding_cache_hit"] is True
            assert r_warm.json()["latency_ms"]["fetch"] == 0.0

            # 5. Ad-Hoc Labels Mode (reuses cached 3KB visual embedding!)
            r_adhoc = client.post(
                "/v1/classify/url",
                json={
                    "image_url": img_url,
                    "labels": ["绿色的画", "汽车", "身份证"],
                    "top_k": 2,
                    "use_embedding_cache": True,
                },
            )
            assert r_adhoc.status_code == 200
            assert r_adhoc.json()["embedding_cache_hit"] is True
            assert len(r_adhoc.json()["predictions"]) == 2

            # 6. Batch URL Prefetch Classify (with one bad URL isolated)
            r_batch = client.post(
                "/v1/classify/batch-urls",
                json={
                    "taxonomy_id": "biz_v1",
                    "items": [
                        {"record_id": "ok1", "image_url": img_url},
                        {"record_id": "bad1", "image_url": img_url + "_404"},
                    ],
                    "use_embedding_cache": False,
                },
            )
            assert r_batch.status_code == 200
            bdata = r_batch.json()
            assert bdata["succeeded"] == 1
            assert bdata["failed"] == 1

            # 7. Few-Shot Calibration via URL
            r_cal = client.post(
                "/v1/taxonomies/biz_v1/categories/c1/calibrate-urls",
                json={"image_urls": [img_url], "alpha": 0.4},
            )
            assert r_cal.status_code == 200
            assert r_cal.json()["version"] == 2
            assert r_cal.json()["categories"][0]["few_shot_count"] == 1

            # 8. Direct File Upload Classify
            r_file = client.post(
                "/v1/classify/file",
                data={"taxonomy_id": "biz_v1", "top_k": "2"},
                files={"file": ("weird_name.pic", jpeg_bytes, "application/octet-stream")},
            )
            assert r_file.status_code == 200
            assert r_file.json()["image_meta"]["format"] == "JPEG"
    finally:
        srv.should_exit = True
        th.join(timeout=3.0)


def test_api_key_auth_middleware(tmp_path: Path) -> None:
    settings = Settings()
    settings.model.device = "mock"
    settings.security.api_key = "secret-enterprise-key"
    settings.storage.sqlite_path = str(tmp_path / "auth.db")
    settings.app.demo_enabled = False

    with TestClient(create_app(settings)) as client:
        # Public probes still accessible without API key
        assert client.get("/healthz").status_code == 200
        # Protected route blocked without key
        assert client.get("/v1/taxonomies").status_code == 401
        # Allowed with valid X-API-Key or Bearer token
        assert client.get("/v1/taxonomies", headers={"X-API-Key": "secret-enterprise-key"}).status_code == 200
        assert client.get(
            "/v1/taxonomies", headers={"Authorization": "Bearer secret-enterprise-key"}
        ).status_code == 200


def test_upload_reuse_checks_bytes_scope_and_labels(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(MockVisionEngine, "backend_name", BACKEND)
    settings = Settings()
    settings.model.device = "mock"
    settings.storage.sqlite_path = str(tmp_path / "reuse.db")
    settings.app.demo_enabled = False
    jpeg = _make_sample_jpeg()
    # JPEG decoders ignore trailing data. Equal length should still require byte identity.
    first_content = jpeg + b"A"
    other_content = jpeg + b"B"
    labels = ["动物 / 海鱼", "动物 / 鸟"]

    with TestClient(create_app(settings)) as client:
        def classify(content, scope="a" * 32, candidates=labels, backend=BACKEND, **options):
            return client.post(
                "/v1/classify/file",
                data={
                    "labels": json.dumps(candidates),
                    "top_k": "1",
                    "reuse_scope": scope,
                    "expected_backend": backend,
                    **options,
                },
                files={"file": ("sample.jpg", content)},
            )

        original = classify(first_content)
        repeated = classify(first_content)
        assert original.status_code == repeated.status_code == 200
        assert "X-File-Result-Reused" not in original.headers
        assert repeated.headers["X-File-Result-Reused"] == "true"
        fresh, reused = original.json(), repeated.json()
        assert fresh["request_id"] != reused["request_id"]
        assert reused["latency_ms"]["vision"] == 0
        for field in ("predictions", "is_unknown", "image_meta", "embedding_cache_hit"):
            assert fresh[field] == reused[field]

        params = {"multi_label": "true", "top_k": "2", "threshold": "0"}
        multi = classify(first_content, **params)
        assert "X-File-Result-Reused" not in multi.headers
        assert len(multi.json()["predictions"]) == 2
        assert classify(first_content, **params).headers["X-File-Result-Reused"] == "true"
        for response in (
            classify(first_content, **{**params, "top_k": "1"}),
            classify(first_content, **{**params, "multi_label": "false"}),
            classify(first_content, **{**params, "threshold": "1"}),
            classify(other_content),
            classify(first_content, scope="b" * 32),
            classify(first_content, candidates=list(reversed(labels))),
        ):
            assert response.status_code == 200
            assert "X-File-Result-Reused" not in response.headers
        assert classify(b"invalid image").status_code == classify(b"invalid image").status_code == 422
        switched = classify(first_content, backend="ort-cuda-fp16")
        assert switched.status_code == 503
        assert switched.json()["error_code"] == "ERR_EVALUATION_RUNTIME_CHANGED"
