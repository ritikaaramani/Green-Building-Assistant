"""Parity of the v1 inference service with the stored Phase 1 outputs (needs the DVC data and model files).

/predict/energy must reproduce predictions_h{1,24}.parquet for a sample building and /score/anomaly must
reproduce anomaly_scores.parquet, when the request carries the same readings and weather the pipeline saw.
Models are forced to the local files (WANDB_MODE=disabled); the registry v0 artifact holds the same files.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
import pytest

from src.green_building.config import load_config, path

CFG = load_config()
UNIFIED, OUTPUTS, MODELS = path("unified", CFG), path("outputs", CFG), path("models", CFG)
REQUIRED = [UNIFIED / "buildings.parquet", UNIFIED / "weather_hourly.parquet", UNIFIED / "meter_readings",
            MODELS / "prediction" / "xgb_h1.json", MODELS / "prediction" / "xgb_h24.json",
            MODELS / "anomaly" / "detectors" / "index.json",
            OUTPUTS / "prediction" / "predictions_h1.parquet", OUTPUTS / "prediction" / "predictions_h24.parquet",
            OUTPUTS / "anomaly" / "anomaly_scores.parquet"]
pytestmark = [pytest.mark.data,
              pytest.mark.skipif(not all(p.exists() for p in REQUIRED), reason="Phase 1 data/model files not present")]

H = pd.Timedelta(hours=1)
TARGETS = [pd.Timestamp("2017-07-01 13:00"), pd.Timestamp("2017-09-06 10:00"), pd.Timestamp("2017-12-15 03:00")]
WINDOW = (pd.Timestamp("2017-09-10 00:00"), pd.Timestamp("2017-09-12 23:00"))


@pytest.fixture(scope="module")
def client():
    import importlib
    import os

    from fastapi.testclient import TestClient
    from src.green_building.serving import registry
    from src.green_building.api import app as api
    os.environ["WANDB_MODE"] = "disabled"
    registry.reset()
    api = importlib.reload(api)  # see test_phase1_smoke: the integration test reloads this module with a temp GBA_ROOT
    yield TestClient(api.app)
    registry.reset()


@pytest.fixture(scope="module")
def building() -> str:
    index = json.loads((MODELS / "anomaly" / "detectors" / "index.json").read_text())
    return sorted(index["buildings"])[0]


@pytest.fixture(scope="module")
def series(building):
    readings = ds.dataset(UNIFIED / "meter_readings", format="parquet", partitioning="hive").to_table(
        columns=["timestamp", "value"], filter=(ds.field("meter_type") == "electricity") & (ds.field("building_id") == building)).to_pandas()
    readings = readings.set_index("timestamp")["value"].sort_index()
    site = pd.read_parquet(UNIFIED / "buildings.parquet").set_index("building_id").loc[building, "site_id"]
    weather = pd.read_parquet(UNIFIED / "weather_hourly.parquet")
    weather = weather[weather["site_id"] == site].set_index("timestamp").sort_index()
    return readings, weather


def _readings(s: pd.Series, a, b):
    return [{"timestamp": t.isoformat(), "kwh": None if pd.isna(v) else float(v)} for t, v in s.loc[a:b].items()]


def _weather(w: pd.DataFrame, a, b):
    cols = ["airTemperature", "dewTemperature", "cloudCoverage", "windSpeed", "seaLvlPressure"]
    return [{"timestamp": t.isoformat(), **{c: (None if pd.isna(r[c]) else float(r[c])) for c in cols}} for t, r in w.loc[a:b, cols].iterrows()]


def _stored_prediction(building, ts, h):
    t = ds.dataset(OUTPUTS / "prediction" / f"predictions_h{h}.parquet").to_table(
        columns=["xgboost", "split"], filter=(ds.field("building_id") == building) & (ds.field("timestamp") == ts)).to_pandas()
    return None if t.empty else float(t["xgboost"].iat[0])


def test_models_endpoint_uses_local_files(client):
    body = client.get("/api/v1/models").json()
    assert body["models"]["prediction"]["source"] == "local" and body["models"]["anomaly"]["source"] == "local"


@pytest.mark.parametrize("horizon", [1, 24])
def test_predict_energy_reproduces_stored_predictions(client, building, series, horizon):
    readings, weather = series
    checked = 0
    for target in TARGETS:
        stored = _stored_prediction(building, target, horizon)
        if stored is None:  # hour not eligible in the pipeline (gap in the series)
            continue
        issue = target - horizon * H
        body = {"building_id": building, "horizon_hours": horizon, "target_timestamp": target.isoformat(),
                "readings": _readings(readings, issue - 400 * H, issue), "weather": _weather(weather, target - 47 * H, target)}
        r = client.post("/api/v1/predict/energy", json=body)
        assert r.status_code == 200, r.text[:400]
        out = r.json()
        assert out["prediction_kwh"] == pytest.approx(stored, rel=1e-3, abs=1e-3), (target, out["prediction_kwh"], stored)
        assert out["issued_at"] == issue.isoformat() and out["model"]["source"] == "local"
        assert len(out["features"]) == (31 if horizon == 1 else 30)
        assert out["baselines"]["persistence_kwh"] == pytest.approx(float(readings.loc[issue]), rel=1e-5)
        checked += 1
    assert checked >= 2, "fewer than two of the sample hours had stored predictions"


def test_predict_rejects_history_too_short_with_422(client, building, series):
    readings, weather = series
    target = TARGETS[0]
    body = {"building_id": building, "horizon_hours": 1, "target_timestamp": target.isoformat(),
            "readings": _readings(readings, target - 40 * H, target - H), "weather": _weather(weather, target - 2 * H, target)}
    r = client.post("/api/v1/predict/energy", json=body)
    assert r.status_code == 422 and "168-hour window" in r.text


def test_score_anomaly_reproduces_stored_scores(client, building, series):
    readings, weather = series
    start, end = WINDOW
    stored = ds.dataset(OUTPUTS / "anomaly" / "anomaly_scores.parquet").to_table(
        filter=(ds.field("building_id") == building) & (ds.field("timestamp") >= start) & (ds.field("timestamp") <= end)).to_pandas()
    if stored.empty:
        pytest.skip(f"{building} has no stored anomaly scores in {start}..{end}")
    stored = stored.set_index("timestamp").sort_index()
    body = {"building_id": building, "window_start": start.isoformat(), "window_end": end.isoformat(),
            "readings": _readings(readings, start - 200 * H, end), "weather": _weather(weather, start - 47 * H, end)}
    r = client.post("/api/v1/score/anomaly", json=body)
    assert r.status_code == 200, r.text[:400]
    out = r.json()
    got = pd.DataFrame(out["hours"]).assign(timestamp=lambda d: pd.to_datetime(d["timestamp"])).set_index("timestamp").sort_index()
    assert set(got.index) == set(stored.index)
    stored = stored.loc[got.index]
    assert np.abs(got["forecast_kwh"] - stored["forecast"]).max() <= 1e-3 * max(1.0, float(stored["forecast"].abs().max()))
    assert np.abs(got["anomaly_score"] - stored["anomaly_score"]).max() < 1e-3
    assert np.abs(got["zscore"] - stored["zscore"]).max() < 1e-3
    assert (got["is_anomaly"] == stored["is_anomaly"]).all()
    assert (got["severity"] == stored["severity"]).all()
    assert out["hours_scored"] == len(got) and out["flagged_hours"] == int(stored["is_anomaly"].sum())
    assert out["forecast_model"]["source"] == "local" and out["thresholds"]["zscore_threshold"] == CFG["anomaly"]["zscore_threshold"]

    # supplying the forecasts instead of weather gives the same scores
    fc = ds.dataset(OUTPUTS / "prediction" / "predictions_h1.parquet").to_table(
        columns=["timestamp", "xgboost"], filter=(ds.field("building_id") == building) & (ds.field("timestamp") >= start - 24 * H) & (ds.field("timestamp") <= end)).to_pandas()
    body2 = {**body, "weather": None, "forecasts": [{"timestamp": t.isoformat(), "kwh": float(v)} for t, v in zip(fc["timestamp"], fc["xgboost"])]}
    r2 = client.post("/api/v1/score/anomaly", json=body2)
    assert r2.status_code == 200, r2.text[:400]
    got2 = pd.DataFrame(r2.json()["hours"]).assign(timestamp=lambda d: pd.to_datetime(d["timestamp"])).set_index("timestamp").sort_index()
    assert set(got2.index) == set(got.index)
    assert np.abs(got2["anomaly_score"] - got.loc[got2.index, "anomaly_score"]).max() < 1e-5
    assert r2.json()["forecast_model"] is None


def test_score_anomaly_unknown_building_and_no_detector(client):
    start, end = WINDOW
    body = {"building_id": "Nope_x_y", "window_start": start.isoformat(), "window_end": end.isoformat(),
            "readings": [{"timestamp": (end - i * H).isoformat(), "kwh": 1.0} for i in range(72 + 192)],
            "weather": [{"timestamp": (end - i * H).isoformat(), "airTemperature": 20.0} for i in range(72 + 47)]}
    assert client.post("/api/v1/score/anomaly", json=body).status_code == 404
