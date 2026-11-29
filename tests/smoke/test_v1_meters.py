"""Per-meter parity of /api/v1 with the stored per-meter outputs (meter != electricity).

For every meter with a published Model 2 (reports/phase1/prediction_meters/metrics.json) the service, given the
readings, other-meter readings and weather the pipeline saw, must reproduce predictions_h{1,24}.parquet of
models/prediction/train_meters.py; for every meter with a Model 3 (reports/phase1/anomaly_meters/metrics.json) a
72-hour window must reproduce anomaly_scores.parquet. Electricity parity stays in test_v1_inference.py.

Needs the DVC data (`dvc pull dvc.yaml`); skips without it.
"""
from __future__ import annotations

import importlib
import json

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
import pytest

from src.green_building.config import load_config, path

CFG = load_config()
UNIFIED, OUTPUTS, MODELS, REPORTS = (path(k, CFG) for k in ("unified", "outputs", "models", "reports"))
H = pd.Timedelta(hours=1)
HISTORY_H = 400  # > 168 h lags + 168 h scale window + 24 h rolling


def _meters(rel: str) -> list[str]:
    p = REPORTS / rel / "metrics.json"
    if not p.exists():
        return []
    return sorted(m for m, v in json.loads(p.read_text(encoding="utf-8"))["meters"].items()
                  if m != "electricity" and v.get("published", True))


PRED_METERS = [m for m in _meters("prediction_meters")
               if (OUTPUTS / "prediction_meters" / m / "predictions_h1.parquet").exists() and (MODELS / "prediction_meters" / m / "xgb_h1.json").exists()]
ANOM_METERS = [m for m in _meters("anomaly_meters")
               if (OUTPUTS / "anomaly_meters" / m / "anomaly_scores.parquet").exists() and m in PRED_METERS]
pytestmark = [pytest.mark.data,
              pytest.mark.skipif(not (UNIFIED / "meter_readings").exists() or not PRED_METERS,
                                 reason="needs DVC data (per-meter outputs): run `dvc pull dvc.yaml`")]


@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient
    from src.green_building.api import app as api
    from src.green_building.serving import registry
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("WANDB_MODE", "disabled")
        registry.reset()
        api = importlib.reload(api)
        mp.setenv("GBA_API_KEY", "gba-test-only-not-a-secret")
        yield TestClient(api.app, headers={"X-API-Key": "gba-test-only-not-a-secret"})
        registry.reset()


@pytest.fixture(scope="module")
def buildings():
    return pd.read_parquet(UNIFIED / "buildings.parquet").set_index("building_id")


def _readings(building: str, meter: str) -> pd.Series:
    t = ds.dataset(UNIFIED / "meter_readings", format="parquet", partitioning="hive").to_table(
        columns=["timestamp", "value"], filter=(ds.field("meter_type") == meter) & (ds.field("building_id") == building)).to_pandas()
    return t.set_index("timestamp")["value"].sort_index()


def _weather(site: str) -> pd.DataFrame:
    w = pd.read_parquet(UNIFIED / "weather_hourly.parquet")
    return w[w["site_id"] == site].set_index("timestamp").sort_index()


def _items(s: pd.Series, start, end) -> list[dict]:
    idx = pd.date_range(start, end, freq="h")
    v = s.reindex(idx)
    return [{"timestamp": t.isoformat(), "kwh": None if pd.isna(x) else float(x)} for t, x in zip(idx, v)]


WEATHER_FIELDS = ["airTemperature", "dewTemperature", "cloudCoverage", "windSpeed", "seaLvlPressure",
                  "precipDepth1HR", "precipDepth6HR", "precip_trace", "windDirection"]


def _weather_items(w: pd.DataFrame, start, end) -> list[dict]:
    out = []
    for t, r in w.loc[start:end].iterrows():
        d = {"timestamp": t.isoformat()}
        for f in WEATHER_FIELDS:
            if f in r and pd.notna(r[f]):
                d[f] = float(r[f])
        out.append(d)
    return out


def _sample_building(meter: str, buildings: pd.DataFrame) -> str:
    """The building with the most other meters among the meter's stored test predictions (exercises cross-meter features)."""
    ids = ds.dataset(OUTPUTS / "prediction_meters" / meter / "predictions_h1.parquet").to_table(
        columns=["building_id"], filter=ds.field("split") == "test").column("building_id").unique().to_pylist()
    has = buildings.loc[sorted(map(str, ids)), [f"has_{m}" for m in CFG["meters"]]].fillna(False).astype(int).sum(axis=1)
    return str(has.sort_values(ascending=False, kind="stable").index[0])


def _other(building: str, meter: str, buildings: pd.DataFrame, start, end) -> dict:
    return {o: _items(_readings(building, o), start, end) for o in CFG["meters"]
            if o != meter and bool(buildings.at[building, f"has_{o}"])}


@pytest.mark.parametrize("meter", PRED_METERS)
@pytest.mark.parametrize("h", [1, 24])
def test_predict_energy_reproduces_stored(client, buildings, meter, h):
    b = _sample_building(meter, buildings)
    stored = ds.dataset(OUTPUTS / "prediction_meters" / meter / f"predictions_h{h}.parquet").to_table(
        columns=["timestamp", "xgboost"], filter=(ds.field("building_id") == b) & (ds.field("split") == "test")).to_pandas()
    stored = stored.sort_values("timestamp").reset_index(drop=True)
    y, w = _readings(b, meter), _weather(str(buildings.at[b, "site_id"]))
    checked = 0
    for i in np.linspace(0, len(stored) - 1, 3).astype(int):
        target = pd.Timestamp(stored.at[i, "timestamp"])
        issue = target - h * H
        start = issue - HISTORY_H * H
        body = {"building_id": b, "meter": meter, "horizon_hours": h, "target_timestamp": target.isoformat(),
                "readings": _items(y, start, issue), "other_readings": _other(b, meter, buildings, start, issue) or None,
                "weather": _weather_items(w, start, target)}
        r = client.post("/api/v1/predict/energy", json=body)
        assert r.status_code == 200, r.text[:400]
        got = r.json()
        assert got["meter"] == meter and got["model"]["name"] == f"gba-prediction-{meter}"
        exp = float(stored.at[i, "xgboost"])
        assert abs(got["prediction_kwh"] - exp) <= 1e-3 * max(1.0, abs(exp)), (b, target, got["prediction_kwh"], exp)
        checked += 1
    assert checked == 3


@pytest.mark.parametrize("meter", ANOM_METERS)
def test_score_anomaly_reproduces_stored(client, buildings, meter):
    index = json.loads((MODELS / "anomaly_meters" / meter / "detectors" / "index.json").read_text())
    scores = OUTPUTS / "anomaly_meters" / meter / "anomaly_scores.parquet"
    tested = set(map(str, ds.dataset(scores).to_table(columns=["building_id"], filter=ds.field("split") == "test")
                     .column("building_id").unique().to_pylist()))
    b = next(x for x in sorted(index["buildings"]) if x in tested)  # first detector building scored in the test period
    stored_all = ds.dataset(scores).to_table(filter=(ds.field("building_id") == b) & (ds.field("split") == "test")).to_pandas()
    stored_all = stored_all.set_index("timestamp").sort_index()
    start = pd.Timestamp(stored_all.index[len(stored_all) // 2]).floor("D")
    end = start + 71 * H
    stored = stored_all.loc[start:end]
    y, w = _readings(b, meter), _weather(str(buildings.at[b, "site_id"]))
    first = start - (24 + HISTORY_H) * H
    body = {"building_id": b, "meter": meter, "window_start": start.isoformat(), "window_end": end.isoformat(),
            "readings": _items(y, first, end), "other_readings": _other(b, meter, buildings, first, end) or None,
            "weather": _weather_items(w, first, end)}
    r = client.post("/api/v1/score/anomaly", json=body)
    assert r.status_code == 200, r.text[:400]
    got = pd.DataFrame(r.json()["hours"])
    got["timestamp"] = pd.to_datetime(got["timestamp"])
    got = got.set_index("timestamp")
    assert set(got.index) == set(stored.index)
    got = got.loc[stored.index]
    assert np.abs(got["anomaly_score"] - stored["anomaly_score"]).max() < 1e-3
    assert (got["is_anomaly"] == stored["is_anomaly"]).all()
    assert (got["severity"] == stored["severity"]).all()
