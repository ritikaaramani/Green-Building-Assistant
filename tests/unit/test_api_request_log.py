"""Structured JSON log line per /api/v1 request (stdout): fields present, no request bodies or secrets (no DVC data)."""
from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from src.green_building.serving import inference


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setenv("GBA_ROOT", str(tmp_path))
    monkeypatch.setenv("GBA_REMOTE_DATA", "0")
    from src.green_building.api.app import app
    monkeypatch.setenv("GBA_API_KEY", "gba-test-only-not-a-secret")
    return TestClient(app, headers={"X-API-Key": "gba-test-only-not-a-secret"})


def _lines(out: str) -> list[dict]:
    return [json.loads(x) for x in out.splitlines() if x.startswith("{") and '"api_v1_request"' in x]


def _fake_prediction(building_id, horizon, target, readings, weather, meter="electricity", other=None):
    return {"building_id": building_id, "meter": meter, "unit": "kWh", "horizon_hours": horizon,
            "target_timestamp": target.to_pydatetime(), "issued_at": target.to_pydatetime(), "prediction_kwh": 123.456789,
            "scale_kwh": 100.0, "baselines": {}, "features": {}, "missing_inputs": [],
            "model": {"name": "gba-prediction", "version": "v7", "source": "registry",
                      "gates": {"status": "pass", "passed": 2, "total": 2, "failed": []}}}


def _request(token: str = "") -> dict:
    hours = [f"2017-06-{d:02d}T{h:02d}:00:00" for d in range(24, 31) for h in range(24)] + \
            [f"2017-07-01T{h:02d}:00:00" for h in range(13)]
    return {"building_id": "Bear_assembly_Jose" + token, "horizon_hours": 1, "target_timestamp": "2017-07-01T13:00:00",
            "readings": [{"timestamp": t, "kwh": 200.0} for t in hours],
            "weather": [{"timestamp": "2017-07-01T13:00:00", "airTemperature": 18.9}]}


def test_prediction_request_logged_with_model_and_latency(client, capsys, monkeypatch):
    monkeypatch.setattr(inference, "predict_energy", _fake_prediction)
    r = client.post("/api/v1/predict/energy", json=_request())
    assert r.status_code == 200
    (line,) = _lines(capsys.readouterr().out)
    assert line["endpoint"] == "/api/v1/predict/energy" and line["method"] == "POST" and line["status"] == 200
    assert line["building_id"] == "Bear_assembly_Jose" and line["meter"] == "electricity" and line["horizon"] == 1
    assert line["model"] == "gba-prediction" and line["model_version"] == "v7" and line["prediction"] == 123.4568
    assert line["latency_ms"] >= 0 and line["ts"].endswith("+00:00")


def test_error_status_logged_without_bodies_or_secrets(client, capsys):
    secret = "Bearer sk-not-a-real-token-123"
    r = client.post("/api/v1/predict/energy", json={**_request(), "readings": [{"timestamp": "2017-07-01T13:30:00", "kwh": 1}],
                                                    "note": secret}, headers={"Authorization": secret}, params={"token": secret})
    assert r.status_code == 422
    out = capsys.readouterr().out
    (line,) = _lines(out)
    assert line["status"] == 422 and line["endpoint"] == "/api/v1/predict/energy"
    assert "gba-test-only-not-a-secret" not in out
    assert secret not in out and "readings" not in out and "token" not in out
    assert set(line) <= {"event", "ts", "method", "endpoint", "status", "latency_ms", "building_id", "meter", "horizon",
                         "model", "model_version", "prediction", "unit", "scenario", "flagged_hours", "alerts", "error"}


def test_monitoring_get_logged_and_other_paths_not(client, capsys):
    client.get("/api/v1/monitoring", params={"scenario": "none", "meter": "steam"})
    client.get("/")
    lines = _lines(capsys.readouterr().out)
    assert len(lines) == 1 and lines[0]["scenario"] == "none" and lines[0]["meter"] == "steam"
    assert lines[0]["status"] == 503     # no results file under the empty GBA_ROOT


def test_rejected_api_key_not_logged(client, capsys):
    bad = "invalid-test-key-not-a-secret"
    r = client.post("/api/v1/predict/energy", json={}, headers={"X-API-Key": bad})
    assert r.status_code == 401
    out = capsys.readouterr().out
    assert bad not in out
    assert _lines(out)[0]["status"] == 401
