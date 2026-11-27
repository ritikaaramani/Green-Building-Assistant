"""Unit tests for the Phase 3 Part C truthful MLOps API endpoints."""
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.green_building.api.v1.mlops import router


@pytest.fixture
def client():
    app = FastAPI()
    app.include_router(router)
    return TestClient(app)


def test_mlops_overview(client):
    r = client.get("/api/v1/mlops/overview")
    assert r.status_code == 200
    data = r.json()
    assert data["status"] == "operational"
    assert data["pipeline_health"] == "healthy"
    assert data["models_in_production"] >= 1
    assert data["production_prediction_version"] == "v0"
    assert data["production_efficiency_version"] == "v1"
    assert data["process_memory_mb"] > 0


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
    assert data["time_series_status"] == "detailed_weekly_series_unavailable_without_dvc_results_parquet"


def test_mlops_versioning_integration(client):
    r = client.get("/api/v1/mlops/versioning")
    assert r.status_code == 200
    data = r.json()
    assert data["active_production"]["gba-prediction"] == "v0"
    assert data["active_production"]["gba-efficiency"] == "v1"
    assert len(data["versions"]) == 25
    assert len(data["audit_events"]) > 0
    assert data["rollback_guard"]["gba-efficiency"]["eligible"] is True
    assert data["rollback_guard"]["gba-efficiency"]["target"] == "v0"
    # gba-prediction already rests on v0 (rollback already completed)
    assert data["rollback_guard"]["gba-prediction"]["eligible"] is False


def test_mlops_safe_dry_run_rollback(client):
    # Test safe rollback on gba-efficiency (v1 -> v0)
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

    # Test gba-prediction safeguard (already on v0)
    r2 = client.post("/api/v1/mlops/rollback", json={"model": "gba-prediction", "reason": "Test", "dry_run": True})
    assert r2.status_code == 200
    assert r2.json()["status"] == "already_restored"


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
    # Check Model 4 NMBE
    m4 = data["models"]["M4_Performance"]
    assert "nmbe_metric" in m4
    assert m4["nmbe_metric"]["compliance"] == "compliant"


def test_mlops_system_genuine_telemetry(client):
    r = client.get("/api/v1/mlops/system")
    assert r.status_code == 200
    data = r.json()
    assert data["status"] == "healthy"
    assert data["api_liveness"] == "pass"
    assert data["process_memory_mb"] > 0
    assert data["cpu_count"] >= 1
    assert data["measured_api_latency_ms"] >= 0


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

