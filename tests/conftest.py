"""Shared fixtures.

The synthetic BDG2-shaped fixture (moved here from tests/integration/test_phase1_pipeline.py in Part 1) builds a
tiny raw tree (12 buildings, 1 site, electricity + chilledwater, 2016-2017 hourly) and runs ingest -> panel ->
daily -> validate -> Model 1 -> Model 2 -> Model 4 -> Model 3 -> recommendations under GBA_ROOT=<tmp> with
W&B disabled. It is built ONCE per session (`phase1_pipeline`) and shared by tests/integration and tests/models.

GBA_ROOT is set only while building and, per test module, by the `pipeline` fixture, so it never leaks into
tests that read the real repo paths.
"""
from __future__ import annotations

import copy
import time

import numpy as np
import pandas as pd
import pytest

from src.green_building.config import load_config

N_B, SITE = 12, "Synth"
IDX = pd.date_range("2016-01-01 00:00", "2017-12-31 23:00", freq="h")


@pytest.fixture(autouse=True)
def _no_real_wandb_api(monkeypatch):
    """No test may reach the real W&B: wandb.Api ignores WANDB_MODE and would use this machine's login (a test once moved
    gba-prediction:production, 2026-11-27). Tests that need the API stub it themselves."""
    try:
        import wandb
    except ImportError:
        return

    def _refuse(*a, **k):
        raise RuntimeError("tests must not call the real wandb.Api; stub it in the test")
    monkeypatch.setattr(wandb, "Api", _refuse)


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


@pytest.fixture(scope="session")
def phase1_pipeline(tmp_path_factory):
    """Build the synthetic fixture once per session. Returns the dict the integration tests have always used
    (root, ids, cfg, ingest, panel, daily, validation, m1, m2, m4, m3, rec) plus build_seconds."""
    t0 = time.perf_counter()
    root = tmp_path_factory.mktemp("gba")
    mp = pytest.MonkeyPatch()
    mp.setenv("GBA_ROOT", str(root))
    mp.setenv("WANDB_MODE", "disabled")
    try:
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
    finally:
        mp.undo()
    res["build_seconds"] = round(time.perf_counter() - t0, 1)
    return res


@pytest.fixture(scope="module")
def pipeline(phase1_pipeline):
    """The shared fixture with GBA_ROOT pointing at it for the duration of one test module (as before the move)."""
    mp = pytest.MonkeyPatch()
    mp.setenv("GBA_ROOT", str(phase1_pipeline["root"]))
    mp.setenv("WANDB_MODE", "disabled")
    yield phase1_pipeline
    mp.undo()
