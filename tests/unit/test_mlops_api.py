"""Unit tests for the Phase 3 Part C truthful MLOps API endpoints."""
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.green_building.api.v1.mlops import router


@pytest.fixture
def client():
    app = FastAPI()
    app.include_router(router)
    return TestClient(app)



def _m2_production() -> str:
    """gba-prediction's production label in the committed history (v0, or a later full retrain)."""
    from src.green_building import versioning
    return versioning.production(versioning.load(), "gba-prediction")["label"]

def test_mlops_overview(client):
    r = client.get("/api/v1/mlops/overview")
    assert r.status_code == 200
    data = r.json()
    assert data["status"] == "operational"
    assert data["pipeline_health"] == "healthy"
    assert data["models_in_production"] >= 1
    assert data["production_prediction_version"] == _m2_production()
    assert data["production_efficiency_version"] == "v1"
    assert data["process_memory_mb"] is None or data["process_memory_mb"] > 0


def test_mlops_pipeline(client):
    r = client.get("/api/v1/mlops/pipeline")
    assert r.status_code == 200
    data = r.json()
    assert "stages" in data
    assert data["total_stages"] == 15
    stage_ids = [s["id"] for s in data["stages"]]
    assert "ingest" in stage_ids
    assert "validate" in stage_ids
    assert "prediction" in stage_ids
    assert "drift" in stage_ids


def test_mlops_drift_genuine_summary(client):
    r = client.get("/api/v1/mlops/drift?scenario=heatwave&meter=electricity")
    assert r.status_code == 200
    data = r.json()
    assert data["scenario"] == "heatwave"
    assert data["summary"]["detected"] is True
    assert data["summary"]["first_alert_week"] == "2017-07-17"
    assert data["summary"]["delay_days"] == 0
    assert "data_drift" in data["summary"]["detectors_fired"]
    assert data["time_series_status"] == "weekly_windows_at_/api/v1/monitoring"


def test_mlops_versioning_integration(client):
    r = client.get("/api/v1/mlops/versioning")
    assert r.status_code == 200
    data = r.json()
    assert data["active_production"]["gba-prediction"] == _m2_production()
    assert data["active_production"]["gba-efficiency"] == "v1"
    from src.green_building import versioning
    assert len(data["versions"]) == len(versioning.load()["versions"]) >= 25   # every registered version (retrains add more)
    assert len(data["audit_events"]) > 0
    assert data["rollback_guard"]["gba-efficiency"]["eligible"] is True
    assert data["rollback_guard"]["gba-efficiency"]["target"] == "v0"
    # gba-prediction on v0: nothing to roll back to; on a later version (a full retrain): eligible
    assert data["rollback_guard"]["gba-prediction"]["eligible"] is (_m2_production() != "v0")


def test_mlops_safe_dry_run_rollback(client, monkeypatch):
    # Needs the API key like every other POST route; dry run only, the committed history never changes
    monkeypatch.setenv("GBA_API_KEY", "test-key")
    client.headers["X-API-Key"] = "test-key"
    history = Path("reports/phase3/model_versions.json")
    before = history.read_bytes()
    payload = {
        "model": "gba-efficiency",
        "reason": "Test safe dry-run rollback",
        "by": "PyTest Harness",
        "dry_run": True
    }
    r = client.post("/api/v1/mlops/rollback", json=payload)
    assert r.status_code == 200
    data = r.json()
    assert data["status"] == "success"
    assert data["dry_run"] is True
    assert data["rolled_back_version"] == "v1"
    assert data["restored_version"] == "v0"

    # gba-prediction: already on v0 -> safeguard; on a later version -> a dry-run rollback (history unchanged)
    r2 = client.post("/api/v1/mlops/rollback", json={"model": "gba-prediction", "reason": "Test", "dry_run": True})
    assert r2.status_code == 200
    assert r2.json()["status"] == ("already_restored" if _m2_production() == "v0" else "success")
    assert history.read_bytes() == before
    assert "demo copy" in data["saved_to"] and "/" not in data["saved_to"] and "\\" not in data["saved_to"]


def test_mlops_rollback_requires_api_key(client, monkeypatch):
    body = {"model": "gba-efficiency", "reason": "t", "dry_run": True}
    monkeypatch.delenv("GBA_API_KEY", raising=False)
    assert client.post("/api/v1/mlops/rollback", json=body).status_code == 503
    monkeypatch.setenv("GBA_API_KEY", "test-key")
    assert client.post("/api/v1/mlops/rollback", json=body).status_code == 401
    assert client.post("/api/v1/mlops/rollback", json=body, headers={"X-API-Key": "wrong"}).status_code == 401


def test_mlops_lifecycle_lists_every_stage(client):
    r = client.get("/api/v1/mlops/lifecycle")
    assert r.status_code == 200
    stages = r.json()["stages"]
    assert [s["id"] for s in stages] == ["data", "validation", "training", "quality_gates", "registry", "cicd",
                                         "deployment", "serving", "drift", "retraining", "governance"]
    for s in stages:
        assert s["status"] in ("ok", "partial", "fail", "missing", "unavailable") and s["facts"] and s["files"]
    gates = next(s for s in stages if s["id"] == "quality_gates")
    assert gates["status"] == "ok" and " gates pass on the committed metrics" in gates["facts"][0]
    reg = next(s for s in stages if s["id"] == "registry")
    assert f"gba-prediction {_m2_production()}" in reg["facts"][1] and "gba-efficiency v1" in reg["facts"][1]


def test_mlops_drift_start_comes_from_the_results(client):
    from src.green_building.api.v1 import monitoring
    try:
        starts = {k: v.get("drift_start") for k, v in monitoring._load()["scenarios"].items()}
    except Exception:
        pytest.skip("drift results not available")
    for sc in ("heatwave", "sensor_fault"):
        assert client.get(f"/api/v1/mlops/drift?scenario={sc}").json()["drift_start"] == starts[sc]


def test_mlops_system_does_not_claim_grafana(client, monkeypatch):
    monkeypatch.delenv("GBA_GRAFANA_URL", raising=False)
    monkeypatch.delenv("GBA_PROMETHEUS_URL", raising=False)
    data = client.get("/api/v1/mlops/system").json()
    assert data["grafana"]["status"] == "not_deployed" and data["grafana"]["url"] is None
    assert data["prometheus"]["status"] == "not_deployed"


def test_cors_allows_only_configured_origins(monkeypatch):
    from fastapi.middleware.cors import CORSMiddleware

    from src.green_building.api import app as app_module
    monkeypatch.setenv("GBA_CORS_ORIGINS", "https://mlops.example.app/, *")
    monkeypatch.setenv("VERCEL", "1")
    origins = app_module.cors_origins()
    assert origins == ["https://mlops.example.app"]          # no wildcard, no dev origins on Vercel
    monkeypatch.delenv("VERCEL")
    assert "http://localhost:5173" in app_module.cors_origins()
    a = FastAPI()
    a.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=["GET", "POST"],
                     allow_headers=["Content-Type", "X-API-Key"])
    a.include_router(router)
    c = TestClient(a)
    ok = c.get("/api/v1/mlops/governance", headers={"Origin": "https://mlops.example.app"})
    assert ok.headers.get("access-control-allow-origin") == "https://mlops.example.app"
    other = c.get("/api/v1/mlops/governance", headers={"Origin": "https://other.example"})
    assert "access-control-allow-origin" not in other.headers
    pre = c.options("/api/v1/mlops/rollback", headers={"Origin": "https://mlops.example.app",
                                                       "Access-Control-Request-Method": "POST",
                                                       "Access-Control-Request-Headers": "content-type,x-api-key"})
    assert pre.status_code == 200


def test_mlops_performance_genuine_metrics(client):
    r = client.get("/api/v1/mlops/performance")
    assert r.status_code == 200
    data = r.json()
    assert "M1_Efficiency" in data["models"]
    assert "M2_Prediction" in data["models"]
    # Check that t+1h and t+24h exist and NO t+6h
    m2 = data["models"]["M2_Prediction"]
    assert "t+1h" in m2["horizons"]
    assert "t+24h" in m2["horizons"]
    assert "t+6h" not in m2["horizons"]
    assert m2["horizons"]["t+1h"]["mae"] == 5.766
    assert m2["horizons"]["t+24h"]["mae"] == 11.879
    assert m2["horizons"]["t+1h"]["improvement_pct"] == "18.52%"
    assert m2["horizons"]["t+24h"]["improvement_pct"] == "21.46%"
    # Check Model 4 NMBE
    m4 = data["models"]["M4_Performance"]
    assert "nmbe_metric" in m4
    assert m4["nmbe_metric"]["compliance"] == "not_assessed"
    assert m4["nmbe_metric"]["median_nmbe"] == "Unavailable"
    assert m4["median_test_cvrmse"] == "18.64%"
    assert m4["share_beats_baseline_test"] == "61.90%"


def test_m4_detail_does_not_claim_unreported_bias(client):
    data = client.get("/api/v1/mlops/models/m4").json()
    bias = next(m for m in data["metrics"] if m["name"] == "Normalized Mean Bias Error (NMBE)")
    assert bias["value"] == "Unavailable"
    assert "does not publish" in bias["explanation"]


def test_mlops_system_genuine_telemetry(client):
    r = client.get("/api/v1/mlops/system")
    assert r.status_code == 200
    data = r.json()
    assert data["status"] == "healthy"
    assert data["api_liveness"] == "pass"
    assert data["process_memory_mb"] is None or data["process_memory_mb"] > 0
    assert data["cpu_count"] >= 1
    assert data["measured_api_latency_ms"] is None or data["measured_api_latency_ms"] >= 0


def test_mlops_governance(client):
    r = client.get("/api/v1/mlops/governance")
    assert r.status_code == 200
    data = r.json()
    assert "data_card" in data
    assert len(data["model_cards"]) == 4
    assert "evaluation_standards" in data
    assert "nmbe" in data["evaluation_standards"]


def test_mlops_model_detail_endpoints(client):
    for m in ["m1", "m2", "m3", "m4"]:
        r = client.get(f"/api/v1/mlops/models/{m}")
        assert r.status_code == 200
        data = r.json()
        assert data["model_id"] == m.upper()
        assert "kpis" in data and len(data["kpis"]) >= 3
        assert "metrics" in data and len(data["metrics"]) >= 3
        for metric in data["metrics"]:
            assert "name" in metric
            assert "value" in metric
            assert "measures" in metric
            assert "formula" in metric
            assert "data_source" in metric
            assert "dataset_split" in metric
            assert "model_method" in metric
            assert "explanation" in metric



def test_missing_drift_result_is_unavailable(client, monkeypatch):
    from src.green_building.api.v1 import mlops
    monkeypatch.setattr(mlops, "_read_json", lambda path: {})
    summary = client.get("/api/v1/mlops/drift?scenario=heatwave").json()["summary"]
    assert summary["detected"] is None
    assert summary["first_alert_week"] is None
    assert summary["delay_days"] is None
    assert summary["max_error_ratio"] is None


def test_memory_unavailable(monkeypatch):
    import sys
    from src.green_building.api.v1.mlops import _get_process_memory_mb

    monkeypatch.setitem(sys.modules, "psutil", None)
    assert _get_process_memory_mb() is None


def test_m3_report_metrics(client):
    data = client.get("/api/v1/mlops/performance").json()["models"]["M3_Anomaly"]
    assert data["f1_score"] == pytest.approx(0.303500336073626)
    assert data["baseline_f1"] == pytest.approx(0.18469051859047)
    assert data["recall"] == "38.66%"
    assert data["precision"] == "24.98%"
    assert data["real_flag_rate"] == "3.49%"
    assert data["synthetic_non_injected_flag_rate"] == "2.90%"
    assert "Unavailable" in data["false_alarm_rate"]
    detail = client.get("/api/v1/mlops/models/m3").json()
    spike = next(row for row in detail["window_detection_by_type"] if row["type"] == "spike")
    assert spike["caught_rate"] == "93.33%"
    assert spike["benchmark_n"] == 150


def test_m3_missing_report(client, monkeypatch):
    from src.green_building.api.v1 import mlops
    original = mlops._read_json
    monkeypatch.setattr(mlops, "_read_json", lambda path: {} if path == mlops.ANOMALY_METRICS else original(path))
    data = client.get("/api/v1/mlops/performance").json()["models"]["M3_Anomaly"]
    assert data["f1_score"] is None
    assert data["baseline_f1"] is None
    assert data["recall"] == "Unavailable"
    detail = client.get("/api/v1/mlops/models/m3").json()
    assert detail["window_detection_by_type"] == []
    assert detail["episodes_breakdown"] == {}
