"""Tests for FastAPI dashboard REST and SSE endpoints."""

from __future__ import annotations

import tempfile
from pathlib import Path

import yaml
from fastapi.testclient import TestClient

from core.config import NeuroRouteConfig
from core.storage import RunStore
from dashboard.app import create_app
from executor.clients import ClientRegistry
from tests.conftest import FakeModelClient, FakeRetriever


def test_dashboard_endpoints_and_sse(test_config: NeuroRouteConfig, tmp_path: Path) -> None:
    cfg_path = tmp_path / "test_config.yaml"

    cfg_path.write_text(yaml.safe_dump(test_config.model_dump(mode="json")), encoding="utf-8")

    small = FakeModelClient(["Paris", "Paris"], model_name="llama3.2:3b")
    large = FakeModelClient(["Paris", "Paris"], model_name="gemini-3.8-flash")
    ver = FakeModelClient(['{"verdict": "PASS", "score": 0.95}'], model_name="llama3.2:3b")
    reg = ClientRegistry(test_config, overrides={"small": small, "large": large, "verifier": ver})
    ret = FakeRetriever()
    store = RunStore(test_config.learning.run_log_db)

    app = create_app(cfg_path, clients=reg, retriever=ret, store=store)
    client = TestClient(app)

    r_html = client.get("/")
    assert r_html.status_code == 200
    assert "NeuroRoute" in r_html.text

    r_cfg = client.get("/api/config")
    assert r_cfg.status_code == 200
    assert r_cfg.json()["config_hash"] == test_config.config_hash

    r_query = client.post(
        "/api/query",
        json={"text": "What is the capital of France?", "compare_baseline": True},
    )
    assert r_query.status_code == 200
    payload = r_query.json()
    assert payload["trace"]["answer"] == "Paris"
    assert payload["baseline"]["system"] == "always_large_rag"
    assert payload["savings"]["has_baseline"] is True

    r_runs = client.get("/api/runs")
    assert r_runs.status_code == 200
    assert len(r_runs.json()["runs"]) == 2

    run_id = payload["trace"]["run_id"]
    r_one = client.get(f"/api/runs/{run_id}")
    assert r_one.status_code == 200
    assert r_one.json()["run_id"] == run_id

    with client.stream(
        "GET", "/api/query/stream", params={"text": "What is 15% of 840 minus 26?"}
    ) as sse:
        body = "".join(sse.iter_text())
    assert "event: estimate" in body
    assert "event: plan" in body
    assert "event: node_done" in body
    assert "event: done" in body


def test_dashboard_multipart_image_upload_validation_and_cleanup(
    test_config: NeuroRouteConfig, tmp_path: Path, monkeypatch
) -> None:
    test_config.dashboard.max_upload_bytes = 64
    cfg_path = tmp_path / "upload_config.yaml"
    cfg_path.write_text(yaml.safe_dump(test_config.model_dump(mode="json")), encoding="utf-8")

    small = FakeModelClient(["Blue circle", "Blue circle"], model_name="llama3.2:3b")
    large = FakeModelClient(["Blue circle", "Blue circle"], model_name="gemini-3.5-flash-lite")
    vision = FakeModelClient(["A blue circle."], model_name="gemini-3.5-flash-lite")
    ver = FakeModelClient(['{"verdict": "PASS", "score": 0.95}'], model_name="llama3.2:3b")
    reg = ClientRegistry(
        test_config, overrides={"small": small, "large": large, "vision": vision, "verifier": ver}
    )
    app = create_app(
        cfg_path,
        clients=reg,
        retriever=FakeRetriever(),
        store=RunStore(test_config.learning.run_log_db),
    )
    client = TestClient(app)

    upload_root = tmp_path / "temp_uploads"
    upload_root.mkdir()
    real_tmpdir = tempfile.TemporaryDirectory

    def _tracked_tmpdir(*args, **kwargs):
        kwargs["dir"] = str(upload_root)
        return real_tmpdir(*args, **kwargs)

    monkeypatch.setattr(tempfile, "TemporaryDirectory", _tracked_tmpdir)

    valid_png = b"\x89PNG\r\n\x1a\n" + b"\x00" * 16
    r_ok = client.post(
        "/api/query",
        data={"text": "What shape is in this image?"},
        files={"image": ("shape.png", valid_png, "image/png")},
    )
    assert r_ok.status_code == 200
    payload = r_ok.json()
    assert payload["trace"]["answer"] == "Blue circle"
    assert any(n["type"] == "vision" for n in payload["trace"]["nodes"])
    assert list(upload_root.iterdir()) == []

    # Unsupported file type rejected
    r_bad_type = client.post(
        "/api/query",
        data={"text": "Inspect this file"},
        files={"image": ("note.txt", b"hello", "text/plain")},
    )
    assert r_bad_type.status_code == 415

    # Oversized upload rejected
    r_too_big = client.post(
        "/api/query",
        data={"text": "Too large image"},
        files={"image": ("huge.png", b"\x89PNG\r\n\x1a\n" + b"x" * 100, "image/png")},
    )
    assert r_too_big.status_code == 413
