from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.main import create_app

from .conftest import FakeDetector, make_settings

P = "/api/v1"


def test_health_no_auth_and_request_id(client):
    r = client.get(f"{P}/health", headers={"X-Request-ID": "abc123"})
    assert r.status_code == 200 and r.json()["status"] == "ok"
    assert r.headers["x-request-id"] == "abc123"
    assert len(client.get(f"{P}/health").headers["x-request-id"]) == 32  # generated


def test_ready_model_metrics(client):
    assert client.get(f"{P}/ready").json() == {"ready": True, "provider": "cpu", "precision": "fp32", "warmup_ms": 1.0}
    m = client.get(f"{P}/model").json()
    assert m["classes"] == ["Person", "Car", "Bicycle", "OtherVehicle"] and m["alert_classes"] == ["Person"]
    assert m["defaults"] == {"conf_threshold": 0.25, "alert": {"n": 5, "m": 10, "threshold": 0.4}}
    met = client.get(f"{P}/metrics").json()
    assert met["requests_total"] >= 2 and met["gpu_memory_mb"] is None


def test_error_shape_404(client):
    r = client.get(f"{P}/nope", headers={"X-Request-ID": "rid"})
    assert r.status_code == 404
    assert r.json()["error"]["code"] == "not_found" and r.json()["error"]["request_id"] == "rid"


def test_api_key(tmp_path):
    s = make_settings(tmp_path, api_key="s3cret")
    with TestClient(create_app(s, detector=FakeDetector())) as c:
        assert c.get(f"{P}/health").status_code == 200  # never needs a key
        r = c.get(f"{P}/model")
        assert r.status_code == 401 and r.json()["error"]["code"] == "unauthorized"
        assert c.get(f"{P}/model", headers={"X-API-Key": "wrong"}).status_code == 401
        assert c.get(f"{P}/model", params={"api_key": "s3cret"}).status_code == 401  # query only on stream endpoints
        assert c.get(f"{P}/model", headers={"X-API-Key": "s3cret"}).status_code == 200


def test_docs_toggle(tmp_path):
    with TestClient(create_app(make_settings(tmp_path), detector=FakeDetector())) as c:
        assert c.get("/docs").status_code == 200 and c.get("/openapi.json").status_code == 200
    s = make_settings(tmp_path, app_env="production", api_key="k")
    with TestClient(create_app(s, detector=FakeDetector())) as c:
        assert c.get("/docs").status_code == 404


def test_cors(tmp_path):
    s = make_settings(tmp_path, cors_origins="http://localhost:5173")
    with TestClient(create_app(s, detector=FakeDetector())) as c:
        r = c.options(f"{P}/model", headers={"Origin": "http://localhost:5173", "Access-Control-Request-Method": "GET"})
        assert r.headers["access-control-allow-origin"] == "http://localhost:5173"
        r = c.options(f"{P}/model", headers={"Origin": "http://evil.example", "Access-Control-Request-Method": "GET"})
        assert "access-control-allow-origin" not in r.headers
        for method in {m for r in c.app.routes for m in getattr(r, "methods", None) or ()} - {"HEAD"}:
            r = c.options(f"{P}/model", headers={"Origin": "http://localhost:5173",
                                                 "Access-Control-Request-Method": method})
            assert r.status_code == 200, method  # every method the API uses must pass a browser's preflight


@pytest.mark.parametrize("kw, msg", [
    ({"alert_n": 6, "alert_m": 5}, "ALERT_N"),
    ({"alert_m": 400}, "ALERT_M"),
    ({"app_env": "production"}, "API_KEY"),
    ({"alert_classes": "Person,Tank"}, "ALERT_CLASSES"),
    ({"provider": "tpu"}, "provider"),
    ({"conf_threshold": 0}, "conf_threshold"),
    ({"track_low_thresh": 0.5, "track_high_thresh": 0.3}, "TRACK_LOW_THRESH"),
    ({"model_classes": ""}, "MODEL_CLASSES"),
])
def test_bad_settings_fail_with_a_named_reason(tmp_path, kw, msg):
    with pytest.raises(ValidationError, match=msg):
        make_settings(tmp_path, **kw)


def test_env_parsing(tmp_path, monkeypatch):
    monkeypatch.setenv("CORS_ORIGINS", "http://a, http://b")
    monkeypatch.setenv("ALLOWED_VIDEO_EXT", ".MP4,avi")
    monkeypatch.setenv("API_PREFIX", "api/v2/")
    monkeypatch.setenv("PROVIDER", "tensorrt")
    s = make_settings(tmp_path)
    assert s.cors_origins == ["http://a", "http://b"] and s.allowed_video_ext == ["mp4", "avi"]
    assert s.api_prefix == "/api/v2" and s.provider == "tensorrt"
    assert s.model_path.is_absolute() and "secret" not in repr(make_settings(tmp_path, api_key="secret"))


def test_frontend_served_and_api_404_stays_json(tmp_path):
    from app.config import BACKEND_DIR

    s = make_settings(tmp_path, frontend_enabled=True, frontend_dir=BACKEND_DIR.parent / "frontend")
    with TestClient(create_app(s, detector=FakeDetector())) as c:
        r = c.get("/")
        assert r.status_code == 200 and "Thermal UAV detection" in r.text
        assert c.get("/app.js").status_code == 200
        r = c.get(f"{P}/does-not-exist")
        assert r.status_code == 404 and r.json()["error"]["code"] == "not_found"


def test_prometheus_metrics(client):
    import cv2
    import numpy as np

    img = cv2.imencode(".png", np.zeros((8, 8), np.uint8))[1].tobytes()
    assert client.post(f"{P}/detect", files={"file": ("a.png", img, "image/png")}).status_code == 200
    r = client.get(f"{P}/metrics/prometheus")
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/plain")
    lines = r.text.splitlines()
    assert "# TYPE thermal_requests_total counter" in lines and "thermal_sessions_active 0" in lines
    assert "# TYPE thermal_detect_latency_ms summary" in lines and "thermal_detect_latency_ms_count 1" in lines
    assert any(ln.startswith('thermal_detect_latency_ms{quantile="0.5"} ') for ln in lines)
    assert not any(ln.startswith("thermal_gpu_memory_used_mb ") for ln in lines)  # unknown on CPU: no sample
    types = [ln.split()[2] for ln in lines if ln.startswith("# TYPE")]
    assert len(types) == len(set(types))  # one TYPE line per metric family


def test_uvicorn_entry_point_builds_the_app():
    """`uvicorn app.main:app` reads the attribute `app`; it is built on first access, not at import."""
    from fastapi import FastAPI

    import app.main as m

    assert isinstance(m.app, FastAPI)
    with pytest.raises(AttributeError):
        m.no_such_name  # noqa: B018
