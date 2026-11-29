"""Smoke tests on the real Phase 1 outputs: saved models load and infer, API endpoints respond.

Skipped automatically when the pipeline has not been run (outputs are DVC outputs, not in git).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.green_building.config import load_config, path

CFG = load_config()
MODELS, OUTPUTS, REPORTS = path("models", CFG), path("outputs", CFG), path("reports", CFG)
REQUIRED = [MODELS / "prediction" / "xgb_h1.json", MODELS / "prediction" / "xgb_h24.json",
            MODELS / "anomaly" / "detectors" / "index.json", MODELS / "performance" / "rf_drivers.joblib",
            OUTPUTS / "recommendations" / "recommendations.parquet"]
_REPO = Path(__file__).resolve().parents[2]
_MISSING = [str(p.relative_to(_REPO)) if p.is_relative_to(_REPO) else str(p) for p in REQUIRED if not p.exists()]
pytestmark = [pytest.mark.data,
              pytest.mark.skipif(bool(_MISSING), reason="needs DVC data (Phase 1 pipeline outputs not pulled; "
                                 f"run `dvc pull dvc.yaml`): missing {_MISSING}")]


def test_xgboost_models_load_and_predict():
    import xgboost as xgb
    m = json.loads((REPORTS / "prediction" / "metrics.json").read_text())
    for h in ("1", "24"):
        booster = xgb.Booster()
        booster.load_model(str(MODELS / "prediction" / f"xgb_h{h}.json"))
        names = m["horizons"][h]["feature_names"]
        assert booster.num_features() == len(names)
        pred = booster.predict(xgb.DMatrix(np.ones((3, len(names)), dtype=np.float32), feature_names=names))
        assert pred.shape == (3,) and np.isfinite(pred).all()


def test_anomaly_detectors_score():
    import joblib
    from src.green_building.models.anomaly.detector import FEATURES
    idx = json.loads((MODELS / "anomaly" / "detectors" / "index.json").read_text())
    assert idx["features"] == FEATURES and len(idx["buildings"]) > 1000
    det = joblib.load(MODELS / "anomaly" / "detectors" / f"{idx['buildings'][0]}.joblib")
    s = det.pipeline.decision_function(np.zeros((5, len(FEATURES))))
    assert s.shape == (5,) and np.isfinite(s).all()


def test_rf_drivers_load_and_predict():
    import joblib
    b = joblib.load(MODELS / "performance" / "rf_drivers.joblib")
    X = pd.DataFrame(np.zeros((2, len(b["features"]))), columns=b["features"])
    assert np.isfinite(b["model"].predict(X)).all()


def test_efficiency_and_recommendation_outputs():
    eff = pd.read_parquet(OUTPUTS / "efficiency" / "efficiency.parquet")
    eff = eff[eff["efficiency_band"] != "indicative"]  # solar generation rows have no peer percentile
    nv = eff["check_data_reason"] == "no_valid_readings"   # dead all of 2016 / intensity 0: not ranked
    assert eff.loc[nv, "efficiency_percentile"].isna().all()
    assert eff.loc[~nv, "efficiency_percentile"].between(0, 100).all()
    recs = pd.read_parquet(OUTPUTS / "recommendations" / "recommendations.parquet")
    assert recs["score_basis"].eq("assumption").all()
    assert recs["building_id"].isin(pd.read_parquet(path("unified", CFG) / "buildings.parquet")["building_id"]).all()


@pytest.fixture(scope="module")
def client():
    import importlib

    from fastapi.testclient import TestClient
    from src.green_building.api import app as api
    # Reload: the integration test reloads this module with GBA_ROOT pointing at a temp fixture,
    # which would otherwise leak its data paths and lru_caches into these real-output checks.
    api = importlib.reload(api)
    return TestClient(api.app)


def test_api_endpoints(client):
    recs = pd.read_parquet(OUTPUTS / "recommendations" / "recommendations.parquet", columns=["building_id"])
    bid = recs["building_id"].iloc[0]
    for url in ("/api/health", "/api/overview", "/api/buildings", f"/api/building/{bid}", f"/api/building/{bid}/daily",
                f"/api/building/{bid}/hourly?start=2017-12-01&days=3", f"/api/building/{bid}/prediction?horizon=24",
                f"/api/building/{bid}/anomalies", "/api/efficiency?meter=steam", "/api/performance?meter=electricity",
                "/api/recommendations?severity=high&limit=5", "/api/evaluation", "/"):
        r = client.get(url)
        assert r.status_code == 200, (url, r.text[:300])
    assert client.get("/api/building/does_not_exist").status_code == 404


def test_presentation_page_and_summary(client):
    from src.green_building.api.phase1_summary import SECTION_KEYS
    page = client.get("/present")
    assert page.status_code == 200 and "present.js" in page.text
    assert client.get("/dashboard/vendor/chart.umd.min.js").status_code == 200
    r = client.get("/api/phase1/summary")
    assert r.status_code == 200, r.text[:300]
    body = r.json()
    missing = [k for k in SECTION_KEYS if k not in body]
    assert not missing, missing
    assert isinstance(body["not_available"], list) and isinstance(body["pending"], list)


def test_demo_endpoints_reproduce_pipeline_outputs(client, monkeypatch):
    """The interactive demo must agree with the stored pipeline outputs (no retraining, same features)."""
    monkeypatch.setenv("GBA_API_KEY", "demo-smoke-test-key")
    headers = {"X-API-Key": "demo-smoke-test-key"}
    cfg = client.get("/api/demo/config").json()
    assert cfg["horizons"] and cfg["splits"]["test"]
    rows = client.get("/api/demo/buildings").json()["buildings"]
    full = sorted(b["building_id"] for b in rows if b["m1"] and b["m3"] and b["m4"])
    assert full
    bid = full[0]
    test_hour = f"{cfg['splits']['test'][0]} 13:00"
    for h in cfg["horizons"]:
        r = client.get("/api/demo/predict", headers=headers, params={"building_id": bid, "timestamp": test_hour, "horizon": h})
        assert r.status_code == 200, r.text[:300]
        j = r.json()
        assert j["reconstructed"] is False
        assert j["matches_stored"] is True
        total = j["contributions"]["base_kwh"] + sum(f["kwh"] for f in j["contributions"]["features"])
        assert abs(max(total, 0.0) - j["prediction_kwh"]) <= 1e-2 * max(1.0, j["prediction_kwh"])
    w = client.post("/api/demo/whatif", headers=headers, json={"building_id": bid, "timestamp": test_hour, "temp_offset_c": 0})
    assert w.status_code == 200 and abs(w.json()["whatif_kwh"] - w.json()["original_kwh"]) < 1e-6
    assert w.json()["reconstructed"] is False
    a = client.get("/api/demo/anomaly", headers=headers, params={"building_id": bid})
    assert a.status_code == 200 and a.json()["reproduces_published"] is True
    assert a.json()["reconstructed"] is False
    c = client.get("/api/demo/changepoint", headers=headers, params={"building_id": bid, "temp_c": 20})
    assert c.status_code == 200
    assert c.json()["reconstructed"] is False
    assert c.json()["check"] is None or c.json()["check"]["matches"] is True
    assert client.get("/api/demo/predict", headers=headers, params={"building_id": "does_not_exist"}).status_code == 404
    assert "demo.js" in client.get("/present").text
