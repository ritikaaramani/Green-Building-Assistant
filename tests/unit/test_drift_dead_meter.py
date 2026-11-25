"""Dead-meter rule (fixed: zero or missing in more than 90 % of a week's hours), synthetic data."""
from __future__ import annotations

import numpy as np

from src.green_building.monitoring import compute as c
from src.green_building.monitoring import drift
from src.green_building.monitoring import run as R


def test_dead_hours_and_boundary():
    y = np.full((168, 4), 5.0)
    y[:151, 0] = 0             # 151 h zero  -> not dead (151 <= 151.2)
    y[:152, 1] = np.nan        # 152 h missing -> dead
    y[:100, 2] = 0
    y[100:160, 2] = np.nan     # 160 h zero or missing -> dead
    n = drift.dead_hours(y)
    assert n.tolist() == [151, 152, 160, 0]
    assert drift.is_dead(n, 168).tolist() == [False, True, True, False]
    assert R.DEAD_MIN_HOURS == 152


def _week(dead_hours):
    k = len(dead_hours)
    nan = np.full(k, np.nan)
    return {"seasonal": {"features": {f: {"ks_stat": np.nan, "psi": np.nan} for f in c.FEATURES}, "prediction_psi": np.nan, "error": np.nan},
            "bld": {"level": nan, "schedule": nan, "error": nan, "stuck_value": np.zeros(k), "zero_run": np.zeros(k),
                    "missing_run": np.zeros(k), "dead_hours": np.asarray(dead_hours)}}


def _thr(k):
    return {"seasonal": {"ks_stat": {f: None for f in c.FEATURES}, "prediction_psi": None, "error_ratio": None},
            "building": {**{c: np.full(k, 24.0) for c in R.DQ_CHECKS}, **{c: np.full(k, np.nan) for c in R.BUILDING_CHECKS}},
            "portfolio": {c: 10 ** 9 for c in [*R.BUILDING_CHECKS, "data_quality"]}}


def test_dead_meter_alert_even_when_learned_zero_threshold_is_high():
    """A meter that read 0 all through 2017 H1 has a learned zero-run threshold of 169 h and can never fire it; the fixed
    rule still flags it."""
    thr = _thr(2)
    thr["building"]["zero_run"] = np.array([169.0, 24.0])
    al = R.week_alerts("steam", ["always_zero", "fine"], _week([168, 3]), thr, np.nan)
    assert [(a["check"], a["building_id"]) for a in al] == [("dead_meter", "always_zero")]
    assert al[0]["type"] == "data_quality" and al[0]["value"] == 168 and al[0]["threshold"] == 152
    assert R.detector(al[0]["key"]) == "dead_meter"


def test_year_weeks():
    assert len(R.year_weeks(2016)) == 51 and str(R.year_weeks(2016)[0].date()) == "2016-01-04"
    assert len(R.year_weeks(2017)) == 52 and str(R.year_weeks(2017)[-1].date()) == "2017-12-25"
