"""Site-level weather drift: KS per site vs the same 2016 weeks, rule-A calibration, alerts shared by every meter at the
site (synthetic weather, no DVC data)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.green_building.monitoring import compute as c
from src.green_building.monitoring import run as R


def _weather(shift_site_b: float = 0.0) -> c.SiteWeather:
    idx = c.FULL_INDEX
    rng = np.random.default_rng(0)
    doy = idx.dayofyear.to_numpy()
    base = 15 - 10 * np.cos(2 * np.pi * doy / 365) + 5 * np.sin(2 * np.pi * idx.hour.to_numpy() / 24)
    w = {f: np.stack([base + rng.normal(0, 1.5, len(idx)) for _ in range(2)], 1).astype("float32") for f in c.WEATHER_FEATURES}
    hw = (idx >= "2017-07-17") & (idx < "2017-08-07")
    w["airTemperature"][hw, 1] += shift_site_b
    return c.SiteWeather(idx, ["A", "B"], w)


def test_site_week_sees_a_four_degree_heatwave_only_at_that_site():
    sw = _weather(4.0)
    v = c.site_week(sw, pd.Timestamp("2017-07-24"))
    assert v["B"]["airTemperature"] > v["A"]["airTemperature"] + 0.2
    assert abs(v["B"]["dewTemperature"] - v["A"]["dewTemperature"]) < 0.1   # dew point unchanged


def test_calibrate_sites_rule_a():
    sv = {"sites": ["A"], "scenarios": {"none": {"2017-01-02": {"A": {f: 0.1 for f in R.SITE_FEATURES}},
                                                 "2017-01-09": {"A": {f: 0.3 for f in R.SITE_FEATURES}},
                                                 "2017-07-03": {"A": {f: 0.9 for f in R.SITE_FEATURES}}}}}
    t = R.calibrate_sites(sv, "A", 0.05)
    assert t["A"]["airTemperature"] == 0.315          # H1 weeks only; the H2 week never sets a threshold


def test_site_alert_goes_to_every_meter_with_a_building_at_the_site():
    allvals = {m: {"buildings": ["b1"], "sites": [s], "scenarios": {"none": {"2017-07-24": {}}}}
               for m, s in (("electricity", "B"), ("solar", "B"), ("steam", "A"))}
    sv = {"sites": ["A", "B"], "scenarios": {"none": {"2017-07-24": {"A": {f: 0.1 for f in R.SITE_FEATURES},
                                                                     "B": {**{f: 0.1 for f in R.SITE_FEATURES}, "airTemperature": 0.8}}}}}
    site_thr = {"A": {"A": {f: 0.4 for f in R.SITE_FEATURES}, "B": {f: 0.4 for f in R.SITE_FEATURES}}}
    thr = {"A": {m: {"seasonal": {"ks_stat": {f: None for f in c.FEATURES}, "prediction_psi": None, "error_ratio": None},
                     "building": {k: np.full(1, np.nan) for k in [*R.DQ_CHECKS, *R.BUILDING_CHECKS]},
                     "portfolio": {k: 10 ** 9 for k in [*R.BUILDING_CHECKS, "data_quality"]}} for m in allvals}}
    R.attach_sites(allvals, sv, thr, site_thr)
    out = {}
    for m, v in allvals.items():
        wk = {"seasonal": {"features": {f: {"ks_stat": np.nan, "psi": np.nan} for f in c.FEATURES}, "prediction_psi": np.nan, "error": np.nan},
              "bld": {k: np.full(1, np.nan) for k in [*R.DQ_CHECKS, *R.BUILDING_CHECKS]}, **v["scenarios"]["none"]["2017-07-24"]}
        out[m] = R.week_alerts(m, ["b1"], wk, thr["A"][m], np.nan)
    assert [(a["site_id"], a["feature"]) for a in out["solar"]] == [("B", "airTemperature")]
    assert len(out["electricity"]) == 1 and out["steam"] == []
    assert R.detector(out["solar"][0]["key"]) == "site_weather"
