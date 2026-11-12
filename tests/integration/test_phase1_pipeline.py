"""End-to-end Phase 1 integration on a synthetic BDG2-shaped fixture.

Uses the shared synthetic fixture from tests/conftest.py (12 buildings, 1 site, electricity + chilledwater,
2016-2017 hourly), which runs ingest -> panel -> daily -> validate -> Model 1 -> Model 2 -> Model 4 -> Model 3 ->
recommendations -> API, all under GBA_ROOT=<tmp> with W&B disabled. Asserts contracts across
the four components (shapes, splits, no leakage of test data into fitting, linked evidence).
"""
from __future__ import annotations

import json

import pandas as pd
import pytest

# The synthetic fixture (`_make_raw` + `pipeline`) lives in tests/conftest.py and is built once per session.
from tests.conftest import IDX, N_B

pytestmark = pytest.mark.slow


def test_data_layer(pipeline):
    assert pipeline["ingest"]["readings_rows"] == (N_B + 6) * len(IDX)
    checks = pipeline["validation"]["checks"]
    failed = [k for k, v in checks.items() if not v["passed"]]
    assert not failed, failed
    out = pipeline["root"] / "data/processed/unified"
    daily = pd.read_parquet(out / "building_daily.parquet")
    assert daily["electricity_total"].notna().sum() > 0.9 * N_B * 731
    w = pd.read_parquet(out / "weather_hourly.parquet")
    assert (w["precipDepth1HR"].dropna() >= 0).all()          # -1 sentinel removed
    r = pd.read_parquet(out / "meter_readings")
    assert ((r["obs_status"] == 2) == (r["value"].isna() & r["raw_value"].notna())).all()
    assert not ((r["obs_status"] == 0) & r["value"].notna()).any()   # missing stays missing


def test_model1_efficiency(pipeline):
    eff = pd.read_parquet(pipeline["root"] / "data/outputs/efficiency/efficiency.parquet")
    e = eff[eff["meter_type"] == "electricity"]
    assert len(e) == N_B
    assert e["efficiency_percentile"].between(0, 100).all()
    assert set(e["efficiency_band"]) <= {"efficient", "typical", "inefficient", "uncertain"}
    assert e["confidence"].between(0, 1).all()


def test_model2_prediction(pipeline):
    m = json.loads((pipeline["root"] / "reports/phase1/prediction/metrics.json").read_text())
    for h in ("1", "24"):
        t = m["horizons"][h]["splits"]["test"]
        assert t["xgboost"]["mae"] < t["dummy"]["mae"]
    p = pd.read_parquet(pipeline["root"] / "data/outputs/prediction/predictions_h1.parquet")
    assert set(p["split"]) == {"train_crossfit", "validation", "test"}
    test = p[p["split"] == "test"]
    assert test["timestamp"].min() >= pd.Timestamp("2017-07-01")
    assert (pipeline["root"] / "artifacts/models/phase1/prediction/xgb_h1.json").exists()


def test_model4_performance(pipeline):
    perf = pd.read_parquet(pipeline["root"] / "data/outputs/performance/performance.parquet")
    chw = perf[perf["meter_type"] == "chilledwater"]
    assert len(chw) == 6 and chw["model_form"].isin(["3PC", "5P"]).all()      # cooling-driven by construction
    assert (chw["cooling_slope_per_c_day"] > 0).all()
    assert perf["test_cvrmse"].notna().all()


def test_model3_anomaly(pipeline):
    m = json.loads((pipeline["root"] / "reports/phase1/anomaly/metrics.json").read_text())
    assert m["detectors"] >= N_B - 1
    inj = m["injection"]["hour_level"]
    assert inj["iforest_residual (Model 3)"]["recall"] > 0.3
    eps = pd.read_parquet(pipeline["root"] / "data/outputs/anomaly/episodes.parquet")
    b3 = eps[(eps["building_id"] == pipeline["ids"][3]) & (eps["start"] >= "2017-09-01") & (eps["start"] < "2017-09-04")]
    assert len(b3) >= 1, "the injected 3-day level shift in building 3 must be detected"


def test_recommendations_integrate_all_models(pipeline):
    recs = pd.read_parquet(pipeline["root"] / "data/outputs/recommendations/recommendations.parquet")
    assert len(recs) > 0
    for col in ("building_id", "action", "reason", "triggered_by", "priority_score", "severity", "confidence", "score_basis"):
        assert col in recs.columns
    models = set()
    for v in recs["models"]:
        models.update(json.loads(v) if isinstance(v, str) else list(v))
    assert {"Model 1 efficiency", "Model 3 anomaly"} <= models
    assert (recs["score_basis"] == "assumption").all()


def test_api_serves_fixture(pipeline):
    from fastapi.testclient import TestClient
    import importlib
    from src.green_building.api import app as api
    api = importlib.reload(api)              # re-bind data paths to GBA_ROOT
    api.METERS = pipeline["cfg"]["meters"]
    c = TestClient(api.app)
    assert c.get("/api/health").status_code == 200
    bid = pipeline["ids"][3]
    for url in (f"/api/building/{bid}", f"/api/building/{bid}/daily", f"/api/building/{bid}/prediction?horizon=1",
                f"/api/building/{bid}/anomalies", "/api/recommendations", "/api/efficiency?meter=electricity"):
        r = c.get(url)
        assert r.status_code == 200, (url, r.text[:300])
