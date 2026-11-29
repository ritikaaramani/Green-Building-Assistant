"""Demo route security and fallback contracts; no DVC data or registry access."""
import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from src.green_building.api import demo


@pytest.fixture
def client():
    app = FastAPI()
    app.include_router(demo.router)
    with TestClient(app) as c:
        yield c


@pytest.mark.parametrize("method,route", [
    ("GET", "predict"), ("POST", "whatif"), ("GET", "anomaly"), ("GET", "changepoint"),
])
@pytest.mark.parametrize("configured,supplied,status", [
    ("test-key", None, 401), ("test-key", "wrong", 401),
    ("test-key", "test-key", 422), (None, None, 503), (" ", "test-key", 503),
])
def test_demo_auth(client, monkeypatch, method, route, configured, supplied, status):
    if configured is None:
        monkeypatch.delenv("GBA_API_KEY", raising=False)
    else:
        monkeypatch.setenv("GBA_API_KEY", configured)
    headers = {} if supplied is None else {"X-API-Key": supplied}
    # Missing required building_id: valid credentials reach validation, not inference.
    kwargs = {"json": {}} if method == "POST" else {}
    assert client.request(method, f"/api/demo/{route}", headers=headers, **kwargs).status_code == status


@pytest.mark.parametrize("route,method", [("predict", "GET"), ("whatif", "POST")])
def test_unknown_building_not_reconstructed(client, monkeypatch, route, method):
    monkeypatch.setenv("GBA_API_KEY", "test-key")

    def missing(_):
        raise HTTPException(404, "Unknown building")

    monkeypatch.setattr(demo, "_meta", missing)
    kwargs = {"params": {"building_id": "unknown"}} if method == "GET" else {"json": {"building_id": "unknown"}}
    assert client.request(method, f"/api/demo/{route}", headers={"X-API-Key": "test-key"}, **kwargs).status_code == 404


def test_whatif_failure_is_reported_never_synthesized(client, monkeypatch, tmp_path):
    monkeypatch.setenv("GBA_API_KEY", "test-key")
    monkeypatch.setattr(demo, "_meta", lambda _: None)
    monkeypatch.setattr(demo, "REPORTS", tmp_path)
    calls = []
    monkeypatch.setattr(demo, "record_counterfactual", lambda success: calls.append(success))

    def unavailable(*args):
        raise FileNotFoundError("model unavailable")

    monkeypatch.setattr(demo, "_row", unavailable)
    response = client.post("/api/demo/whatif", headers={"X-API-Key": "test-key"}, json={"building_id": "example"})
    assert response.status_code == 503                       # an honest error, never made-up numbers
    assert "No numbers are shown" in response.json()["detail"]
    assert calls == [False]


def test_predict_failure_is_reported_never_synthesized(client, monkeypatch, tmp_path):
    monkeypatch.setenv("GBA_API_KEY", "test-key")
    monkeypatch.setattr(demo, "_meta", lambda _: None)
    calls = []
    monkeypatch.setattr(demo, "record_ml_prediction", lambda *a, **k: calls.append(k.get("success")))

    def unavailable(*args):
        raise FileNotFoundError("model unavailable")

    monkeypatch.setattr(demo, "_row", unavailable)
    r = client.get("/api/demo/predict", headers={"X-API-Key": "test-key"}, params={"building_id": "example"})
    assert r.status_code == 503 and "prediction_kwh" not in r.json()
    assert calls == [False]


def test_public_demo_config(client, monkeypatch):
    monkeypatch.delenv("GBA_API_KEY", raising=False)
    assert client.get("/api/demo/config").status_code == 200
