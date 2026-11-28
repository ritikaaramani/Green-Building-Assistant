"""/api/v1 endpoints without models or data: 422 for bad requests, 404/503 with clear messages otherwise.
Model loading and the building table are stubbed, so these run the same in CI and locally."""
from __future__ import annotations

from datetime import datetime, timedelta

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.green_building.serving import inference, registry

import re

T = datetime(2017, 7, 1, 13)
_ABS_PATH = re.compile(r"[A-Za-z]:\\|/home/|/Users/|artifacts/models")
H = timedelta(hours=1)
BID = "Test_office_Alpha"


def _fake_buildings(has_electricity=True) -> pd.DataFrame:
    return pd.DataFrame({"building_id": [BID, "Test_office_Beta"], "site_id": ["Test", "Test"], "primaryspaceusage": ["Office", None],
                         "sqm": [1000.0, 500.0], "yearbuilt": [1990.0, 2001.0], "numberoffloors": [3.0, 1.0], "lat": [51.0, 51.0],
                         "has_electricity": [has_electricity, True]})


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setenv("WANDB_MODE", "disabled")
    registry.reset()
    monkeypatch.setattr(registry, "_local_root", lambda c: tmp_path / "no-models" / c)
    inference.buildings_table.cache_clear()
    monkeypatch.setattr(inference, "buildings_table", lambda: _fake_buildings())
    from src.green_building.api.app import app
    monkeypatch.setenv("GBA_API_KEY", "gba-test-only-not-a-secret")
    yield TestClient(app, headers={"X-API-Key": "gba-test-only-not-a-secret"})
    registry.reset()
    inference.buildings_table.cache_clear() if hasattr(inference.buildings_table, "cache_clear") else None


def predict_body(**over):
    body = {"building_id": BID, "horizon_hours": 1, "target_timestamp": T.isoformat(),
            "readings": [{"timestamp": (T - H - i * H).isoformat(), "kwh": 10.0} for i in range(200)],
            "weather": [{"timestamp": (T - i * H).isoformat(), "airTemperature": 20.0} for i in range(24)]}
    body.update(over)
    return body


def test_models_endpoint_reports_local_fallback(client):
    r = client.get("/api/v1/models")
    assert r.status_code == 200
    body = r.json()
    assert body["alias"] == "production"
    pred = body["models"]["prediction"]
    assert pred == {"name": "gba-prediction", "version": None, "source": "local", "gates": pred["gates"]}
    assert pred["gates"]["status"] == "pass" and pred["gates"]["total"] == 2 and pred["gates"]["failed"] == []
    assert body["models"]["anomaly"]["name"] == "gba-anomaly" and body["models"]["anomaly"]["gates"]["total"] == 2
    # no filesystem paths or environment details leave the service (audit finding F7)
    assert not _ABS_PATH.search(r.text), r.text
    assert "fallback_reason" not in r.text and "root" not in body["models"]["prediction"]


def test_predict_rejects_bad_request_with_422_and_message(client):
    r = client.post("/api/v1/predict/energy", json=predict_body(readings=[{"timestamp": T.isoformat(), "kwh": 5.0}] + predict_body()["readings"]))
    assert r.status_code == 422
    assert "after the issue time" in r.text
    r = client.post("/api/v1/predict/energy", json={"building_id": BID})
    assert r.status_code == 422 and "target_timestamp" in r.text


def test_predict_unknown_building_is_404(client):
    r = client.post("/api/v1/predict/energy", json=predict_body(building_id="Nope_x_y"))
    assert r.status_code == 404 and "unknown building_id" in r.json()["detail"]


def test_predict_without_model_files_is_503(client):
    r = client.post("/api/v1/predict/energy", json=predict_body())
    assert r.status_code == 503
    assert "Model 2 is not available" in r.json()["detail"] and "xgb_h1.json" in r.json()["detail"]
    assert not _ABS_PATH.search(r.text), r.text  # no server paths in error details


def test_predict_building_without_electricity_is_422(client, monkeypatch):
    monkeypatch.setattr(inference, "buildings_table", lambda: _fake_buildings(has_electricity=False))
    r = client.post("/api/v1/predict/energy", json=predict_body())
    assert r.status_code == 422 and "no electricity meter" in r.json()["detail"]


def test_anomaly_without_detectors_is_503(client):
    start = datetime(2017, 9, 10)
    end = start + 47 * H
    body = {"building_id": BID, "window_start": start.isoformat(), "window_end": end.isoformat(),
            "readings": [{"timestamp": (end - i * H).isoformat(), "kwh": 10.0} for i in range(48 + 192)],
            "weather": [{"timestamp": (end - i * H).isoformat(), "airTemperature": 20.0} for i in range(48 + 47)]}
    r = client.post("/api/v1/score/anomaly", json=body)
    assert r.status_code == 503 and "Model 3 is not available" in r.json()["detail"]
    assert "detectors/index.json" in r.json()["detail"] and not _ABS_PATH.search(r.text), r.text
    r = client.post("/api/v1/score/anomaly", json={**body, "weather": None})
    assert r.status_code == 422 and "weather is required" in r.text


def test_existing_read_only_endpoints_still_registered(client):
    paths = {route.path for route in client.app.routes}
    for p in ("/api/health", "/api/overview", "/api/buildings", "/api/phase1/summary", "/api/demo/predict", "/present"):
        assert p in paths
