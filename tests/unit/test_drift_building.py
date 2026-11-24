"""Calibration rules A/B, per-building level / schedule / error checks and the portfolio count on synthetic data."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.green_building.monitoring import compute as c
from src.green_building.monitoring import run as R


def test_rule_value_a_and_b():
    v = [0.1, 0.5, 0.2, np.nan, 0.3]
    assert R.rule_value(v, "A", 0.0) == 0.5
    assert R.rule_value(v, "B", 0.0) == 0.3                 # one outlier week no longer sets the threshold
    assert R.rule_value(v, "B", 0.1) == pytest.approx(0.33)
    assert np.isnan(R.rule_value([0.4], "B", 0.0)) and np.isnan(R.rule_value([], "A", 0.0))


def _meter(level_step=1.0, weekend_level=None, seed=0) -> c.MeterData:
    """3 buildings, office-like profile (weekdays 10, weekends 2, small noise); building 0 gets `level_step` x from
    2017-09-04, building 1 gets `weekend_level` on weekends from 2017-10-02; building 2 is unchanged."""
    idx = pd.date_range("2016-01-01", "2017-12-31 23:00", freq="h")
    rng = np.random.default_rng(seed)
    base = np.where(idx.dayofweek.to_numpy() >= 5, 2.0, 10.0)[:, None] * np.ones((len(idx), 3))
    y = (base * (1 + 0.02 * rng.standard_normal(base.shape))).astype("float32")
    t = idx >= "2017-09-04"
    y[t, 0] *= level_step
    if weekend_level is not None:
        y[(idx >= "2017-10-02") & (idx.dayofweek >= 5), 1] = weekend_level
    pred = (y * (1 + 0.05 * rng.standard_normal(y.shape))).astype("float32")
    md = c.MeterData("electricity", idx, ["b0", "b1", "b2"], np.array(["S"] * 3), y, np.full(3, 8.0, "float32"),
                     np.zeros(3, int), {}, pred)
    return md


def test_level_check_sees_a_30_percent_step():
    md = _meter(level_step=1.3)
    h1 = c.h1_building_nmae(md)
    before = c.building_week(md, pd.Timestamp("2017-08-21"), h1)["level"]
    after = c.building_week(md, pd.Timestamp("2017-09-11"), h1)["level"]
    assert abs(before[0]) < 0.02
    assert after[0] == pytest.approx(np.log(1.3), abs=0.02)
    assert abs(after[2]) < 0.02                              # unchanged building stays at ~0


def test_schedule_check_sees_weekday_level_weekends():
    md = _meter(weekend_level=10.0)
    h1 = c.h1_building_nmae(md)
    v = c.building_week(md, pd.Timestamp("2017-10-09"), h1)["schedule"]
    assert v[1] == pytest.approx(1.0 - 0.2, abs=0.02)        # weekend/weekday 0.2 -> 1.0
    assert abs(v[0]) < 0.02 and abs(v[2]) < 0.02


def test_building_error_ratio_is_about_one_without_drift():
    md = _meter()
    v = c.building_week(md, pd.Timestamp("2017-09-11"), c.h1_building_nmae(md))["error"]
    assert np.all(np.abs(v - 1) < 0.15)


def test_fires_and_portfolio_count():
    bv = {"level": np.array([0.3, -0.4, 0.01, np.nan]), "stuck_value": np.array([30, 0, 0, 0]),
          "zero_run": np.zeros(4), "missing_run": np.array([0, 0, 24, 0])}
    bt = {"level": np.array([0.2, 0.2, 0.2, 0.2]), "stuck_value": np.full(4, 24.0), "zero_run": np.full(4, 24.0),
          "missing_run": np.full(4, 24.0)}
    assert R._fires("level", bv, bt).tolist() == [True, True, False, False]   # two-sided, NaN never fires
    assert R._fires("data_quality", bv, bt).tolist() == [True, False, True, False]
    assert int(R._fires("level", bv, bt).sum()) == 2


def _weeks(vals):
    return [{"level": np.array([v, 0.0]), "schedule": np.array([0.0, 0.0]), "error": np.array([1.0, 1.0]),
             "stuck_value": np.array([0, 0]), "zero_run": np.array([0, 0]), "missing_run": np.array([0, 5])} for v in vals]


def test_building_thresholds_rules_and_floor():
    wk = _weeks([0.1] * 9 + [0.2, 0.5])
    a = R.building_thresholds(wk, "A", 0.0)
    b = R.building_thresholds(wk, "B", 0.0)
    assert a["level"][0] == pytest.approx(0.5) and b["level"][0] == pytest.approx(0.2)
    assert a["missing_run"].tolist() == [24.0, 24.0]                       # 24 h floor
    assert np.isnan(R.building_thresholds(_weeks([0.1] * 9), "A", 0.0)["level"][0])   # < MIN_CAL_WEEKS


def test_portfolio_counts_are_leave_one_week_out():
    """In-sample, rule A can never fire on its own calibration weeks; leave-one-out does count the outlier week."""
    h1 = [{"bld": w} for w in _weeks([0.1] * 24 + [0.5])]
    vals = {"scenarios": {"none": {f"2017-01-{i + 1:02d}": {**v, **{r: {"features": {f: {"ks_stat": 0.1} for f in c.FEATURES},
                                                                      "prediction_psi": 0.1, "error": 1.0}
                                                                  for r in R.REFERENCES}} for i, v in enumerate(h1)}},
            "test_error": 1.0}
    t = R.calibrate(vals, "A", 0.0)
    assert t["portfolio_h1_counts"]["level"].count(1) == 1                 # the 0.5 week fires against the others
    assert t["portfolio"]["level"] == 1
