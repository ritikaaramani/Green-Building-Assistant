"""Per-meter Model 2 (train_meters.py) on the synthetic fixture: published files, identical rows for the two
feature sets, base features = train.py's, cross-meter features only in "full", no kWh errors for unconfirmed units,
and electricity's published Model 2 untouched."""
from __future__ import annotations

import copy
import hashlib
import json

import pandas as pd
import pytest

from src.green_building.config import path
from src.green_building.models.prediction import train as m2
from src.green_building.models.prediction import train_meters as tm


def _md5(p):
    return hashlib.md5(p.read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def run(pipeline):
    cfg = copy.deepcopy(pipeline["cfg"])
    elec = sorted(path("models", cfg).joinpath("prediction").glob("*.json")) + sorted(path("outputs", cfg).joinpath("prediction").glob("*.parquet"))
    before = {p: _md5(p) for p in elec}
    res = {"chw": tm.run_meter("chilledwater", cfg), "elec": tm.run_meter("electricity", cfg), "cfg": cfg}
    res["unchanged"] = all(_md5(p) == h for p, h in before.items()) and bool(before)
    return res


def test_published_files(run):
    cfg = run["cfg"]
    for h in cfg["prediction"]["horizons"]:
        assert (path("models", cfg) / "prediction_meters/chilledwater" / f"xgb_h{h}.json").exists()
        f = pd.read_parquet(path("outputs", cfg) / "prediction_meters/chilledwater" / f"predictions_h{h}.parquet")
        assert {"actual", "xgboost", "persistence", "seasonal_naive", "residual"} <= set(f.columns)
        assert (f["xgboost"] >= 0).all() and f["building_id"].nunique() == 6
    splits = set(pd.read_parquet(path("outputs", cfg) / "prediction_meters/chilledwater/predictions_h1.parquet")["split"])
    assert {"train_crossfit", "validation", "test"} <= splits
    m = json.loads((path("reports", cfg) / "prediction_meters/metrics.json").read_text())
    assert set(m["meters"]) == {"chilledwater", "electricity"}


def test_feature_sets_and_rows(run):
    for h, r in run["chw"]["horizons"].items():
        base, full = r["base"], r["full"]
        n_own = len(m2.lag_set(int(h))) + 3 + len(m2.WEATHER) + 1  # lags, 3 rolling stats, weather, temp_roll_mean_24h
        assert base["features"][n_own:] == ["log_scale", *m2.CALENDAR, *m2.STATIC] and len(base["features"]) == n_own + 1 + 16
        assert "x_electricity_lag" in full["features"] and "x_electricity_lag" not in base["features"]
        assert {"precipDepth1HR", "wind_dir_sin", "wind_dir_cos", "missing_yearbuilt"} <= set(full["features"])
        assert base["splits"]["test"]["rows"] == full["splits"]["test"]["rows"]  # same eligible rows
        assert base["train_sample_rows"] == full["train_sample_rows"]
        assert r["ablation"]["test_median_nmae_full"] == full["splits"]["test"]["per_building"]["median_nmae"]["xgboost"]


def test_units_and_electricity_untouched(run):
    t = run["chw"]["horizons"]["1"]["full"]["splits"]["test"]
    assert t["kwh_confirmed"]["series"] == 0 and "xgboost" not in t["kwh_confirmed"]  # Synth is not a confirmed-kWh site
    e = run["elec"]["horizons"]["1"]["full"]["splits"]["test"]
    assert e["kwh_confirmed"]["series"] == e["buildings"] and "mae" in e["kwh_confirmed"]["xgboost"]
    assert run["elec"]["published"] is False and run["unchanged"]
    assert not (path("models", run["cfg"]) / "prediction_meters/electricity").exists()


def test_kwh_sites_from_units_check():
    assert tm.kwh_sites("electricity") is None and tm.kwh_sites("steam") == set()
    assert {"Bull", "Crow", "Panther"} <= tm.kwh_sites("chilledwater") and "Robin" in tm.kwh_sites("hotwater")
