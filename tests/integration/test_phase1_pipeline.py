"""End-to-end Phase 1 integration on a synthetic BDG2-shaped fixture.

Builds a tiny raw tree (12 buildings, 1 site, electricity + chilledwater, 2016-2017 hourly),
then runs ingest -> panel -> daily -> validate -> Model 1 -> Model 2 -> Model 4 -> Model 3 ->
recommendations -> API, all under GBA_ROOT=<tmp> with W&B disabled. Asserts contracts across
the four components (shapes, splits, no leakage of test data into fitting, linked evidence).
"""
from __future__ import annotations

import copy
import json

import numpy as np
import pandas as pd
import pytest

from src.green_building.config import load_config

pytestmark = pytest.mark.slow

N_B, SITE = 12, "Synth"
IDX = pd.date_range("2016-01-01 00:00", "2017-12-31 23:00", freq="h")


def _make_raw(root):
    rng = np.random.default_rng(7)
    raw = root / "data/raw/bdg2"
    for d in ("meters/raw", "meters/cleaned", "metadata", "weather"):
        (raw / d).mkdir(parents=True, exist_ok=True)
    doy, hour = IDX.dayofyear.to_numpy(), IDX.hour.to_numpy()
    temp = 12 - 12 * np.cos(2 * np.pi * (doy - 15) / 365.25) + 4 * np.sin(2 * np.pi * (hour - 9) / 24) + rng.normal(0, 1.5, len(IDX))
    occ = ((hour >= 8) & (hour < 18) & (IDX.dayofweek.to_numpy() < 5)).astype(float)
    ids = [f"{SITE}_office_B{i:02d}" for i in range(N_B)]
    elec, chw = {}, {}
    for i, b in enumerate(ids):
        base = 20 + 4 * i
        e = base * (1 + 0.8 * occ) + 0.6 * np.maximum(0, temp - 20) * (1 + i % 3) + rng.normal(0, 1.0, len(IDX))
        e[rng.random(len(IDX)) < 0.01] = np.nan
        if i == 3:
            e[(IDX >= "2017-09-01") & (IDX < "2017-09-04")] *= 2.5          # a real level shift in test
        elec[b] = np.clip(e, 0, None)
        if i < 6:
            c = 50 * np.maximum(0, temp - 16) * (1 + 0.2 * i) + 5 + rng.normal(0, 3, len(IDX))
            chw[b] = np.clip(c, 0, None)
    for name, data in (("electricity", elec), ("chilledwater", chw)):
        rawdf = pd.DataFrame(data, index=IDX)
        clean = rawdf.copy()
        z = rawdf.sample(frac=0.002, random_state=1).index
        rawdf.loc[z, rawdf.columns[0]] = 0.0          # zeros in raw ...
        clean.loc[z, clean.columns[0]] = np.nan       # ... removed by BDG2 cleaning
        rawdf.rename_axis("timestamp").reset_index().to_csv(raw / f"meters/raw/{name}.csv", index=False)
        clean.rename_axis("timestamp").reset_index().to_csv(raw / f"meters/cleaned/{name}_cleaned.csv", index=False)
    meta = pd.DataFrame({
        "building_id": ids, "site_id": SITE, "primaryspaceusage": "Office", "sub_primaryspaceusage": "Office",
        "sqm": [1000 + 150 * i for i in range(N_B)], "lat": 40.0, "lng": -75.0, "timezone": "US/Eastern",
        "electricity": "Yes", "chilledwater": ["Yes"] * 6 + [None] * 6, "heatingtype": None,
        "yearbuilt": 1990, "numberoffloors": 3, "energystarscore": "-", "eui": None, "rating": None,
    })
    meta.to_csv(raw / "metadata/metadata.csv", index=False)
    w = pd.DataFrame({"timestamp": IDX, "site_id": SITE, "airTemperature": temp, "cloudCoverage": np.nan,
                      "dewTemperature": temp - 5, "precipDepth1HR": 0.0, "precipDepth6HR": np.nan,
                      "seaLvlPressure": 1015.0, "windDirection": 180.0, "windSpeed": 3.0})
    w.loc[w.sample(frac=0.01, random_state=2).index, "precipDepth1HR"] = -1   # sentinel
    w.to_csv(raw / "weather/weather.csv", index=False)
    return ids


@pytest.fixture(scope="module")
def pipeline(tmp_path_factory):
    root = tmp_path_factory.mktemp("gba")
    mp = pytest.MonkeyPatch()
    mp.setenv("GBA_ROOT", str(root))
    mp.setenv("WANDB_MODE", "disabled")
    ids = _make_raw(root)
    cfg = copy.deepcopy(load_config())
    cfg["meters"] = ["electricity", "chilledwater"]
    cfg["consumption_meters"] = ["electricity", "chilledwater"]
    cfg["efficiency"]["bootstrap"] = 30
    cfg["prediction"]["rows_per_building"] = 1500
    cfg["prediction"]["xgb"]["n_estimators"] = 60
    cfg["anomaly"]["injection_buildings"] = 6
    cfg["performance"]["rf"]["n_estimators"] = 30

    from src.green_building.data import contracts, unified
    from src.green_building.models.anomaly import train as m3
    from src.green_building.models.efficiency import benchmark as m1
    from src.green_building.models.performance import analysis as m4
    from src.green_building.models.prediction import train as m2
    from src.green_building.recommendations import integrated as rec

    res = {"root": root, "ids": ids, "cfg": cfg}
    res["ingest"] = unified.run_ingest(cfg)
    res["panel"] = unified.run_panel(cfg)
    res["daily"] = unified.run_daily(cfg)
    res["validation"] = contracts.validate_all(cfg, reference=False)
    res["m1"] = m1.run(cfg)
    res["m2"] = m2.run(cfg)
    res["m4"] = m4.run(cfg)
    res["m3"] = m3.run(cfg)
    res["rec"] = rec.run(cfg)
    yield res
    mp.undo()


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
