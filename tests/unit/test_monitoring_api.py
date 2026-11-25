"""GET /api/v1/monitoring on a small synthetic drift_results.json (no DVC data needed)."""
from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from src.green_building.api.v1 import monitoring as mon

THRESHOLDS = {"psi_moderate": 0.1, "psi_significant": 0.25, "ks_stat": 0.3, "ks_stat_by_feature": {"airTemperature": 0.3},
              "prediction_psi": 0.5, "error_ratio": 1.4, "stuck_hours": 5, "zero_run_hours": 2, "missing_run_hours": 9,
              "data_quality_per_building": True}


def _window(week: str, meter: str, alerts: list) -> dict:
    return {"week_start": week, "meter": meter,
            "features": [{"name": "airTemperature", "psi": 0.04, "ks_stat": 0.03, "ks_p": 0.21, "status": "ok", "ks_threshold": 0.3}],
            "prediction_psi": 0.02, "error_ratio": 1.05, "data_quality": [], "alerts": alerts}


def _scenario(name: str, start, alerts: list) -> dict:
    summary = {"detected": bool(alerts), "first_alert_week": "2017-07-17" if alerts else None, "delay_days": 0 if alerts else None,
               "detectors_fired": [a["type"] for a in alerts], "max_error_ratio": 1.05}
    return {"reference": "2016 train, same calendar weeks ±2", "scenario": name, "drift_start": start,
            "windows": [_window("2017-07-17", "electricity", alerts), _window("2017-07-17", "steam", [])],
            "by_meter": {m: {"summary": summary, "thresholds": THRESHOLDS} for m in ("electricity", "steam")}}


@pytest.fixture
def client(monkeypatch, tmp_path):
    f = tmp_path / "data" / "monitoring" / "drift_results.json"
    f.parent.mkdir(parents=True)
    alert = {"type": "data_drift", "feature": "airTemperature", "severity": "moderate", "message": "Air temperature has shifted."}
    f.write_text(json.dumps({"scenarios": {"none": _scenario("none", None, []),
                                           "heatwave": _scenario("heatwave", "2017-07-17", [alert])}}), encoding="utf-8")
    monkeypatch.setenv("GBA_ROOT", str(tmp_path))
    monkeypatch.setenv("GBA_REMOTE_DATA", "0")
    mon._cache.update(key=None, data=None)
    from src.green_building.api.app import app
    return TestClient(app)


def test_contract_shape(client):
    r = client.get("/api/v1/monitoring", params={"scenario": "heatwave", "meter": "electricity"})
    assert r.status_code == 200
    body = r.json()
    assert list(body) == ["reference", "scenario", "drift_start", "windows", "summary", "thresholds"]
    assert body["scenario"] == "heatwave" and body["drift_start"] == "2017-07-17"
    assert [w["meter"] for w in body["windows"]] == ["electricity"]          # filtered to the meter
    w = body["windows"][0]
    for k in ("week_start", "meter", "features", "prediction_psi", "error_ratio", "data_quality", "alerts"):
        assert k in w
    assert {"name", "psi", "ks_stat", "ks_p", "status"} <= set(w["features"][0])
    assert w["alerts"][0]["type"] in {"data_drift", "prediction_drift", "performance_drift", "data_quality"}
    assert set(body["summary"]) >= {"detected", "first_alert_week", "delay_days", "detectors_fired", "max_error_ratio"}
    for k in ("psi_moderate", "psi_significant", "ks_stat", "error_ratio", "stuck_hours", "zero_run_hours", "missing_run_hours"):
        assert isinstance(body["thresholds"][k], (int, float))


def test_defaults_none_electricity(client):
    body = client.get("/api/v1/monitoring").json()
    assert body["scenario"] == "none" and body["drift_start"] is None and body["summary"]["detected"] is False


def test_unknown_scenario_and_meter(client):
    assert client.get("/api/v1/monitoring", params={"scenario": "flood"}).status_code == 404
    r = client.get("/api/v1/monitoring", params={"meter": "gas"})
    assert r.status_code == 404 and "electricity" in r.json()["detail"]


def test_missing_file_is_503(client, tmp_path):
    (tmp_path / "data" / "monitoring" / "drift_results.json").unlink()
    mon._cache.update(key=None, data=None)
    r = client.get("/api/v1/monitoring")
    assert r.status_code == 503 and str(tmp_path) not in r.json()["detail"]   # no server paths in errors


def test_file_change_is_picked_up(client, tmp_path):
    assert client.get("/api/v1/monitoring", params={"meter": "steam"}).status_code == 200
    f = tmp_path / "data" / "monitoring" / "drift_results.json"
    d = json.loads(f.read_text(encoding="utf-8"))
    del d["scenarios"]["none"]["by_meter"]["steam"]
    f.write_text(json.dumps(d), encoding="utf-8")
    import os
    st = f.stat()
    os.utime(f, ns=(st.st_atime_ns, st.st_mtime_ns + 10_000_000))
    assert client.get("/api/v1/monitoring", params={"meter": "steam"}).status_code == 404


def test_gzipped_file_is_served(client, tmp_path):
    """Vercel stores the results gzipped (deployment/vercel/fetch_data.py GZIP); same response as the plain file."""
    import gzip
    f = tmp_path / "data" / "monitoring" / "drift_results.json"
    plain = client.get("/api/v1/monitoring", params={"scenario": "heatwave"}).json()
    with gzip.open(f.with_name(f.name + ".gz"), "wb") as fh:
        fh.write(f.read_bytes())
    f.unlink()
    mon._cache.update(key=None, data=None)
    assert client.get("/api/v1/monitoring", params={"scenario": "heatwave"}).json() == plain
