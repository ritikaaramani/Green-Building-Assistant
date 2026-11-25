"""recommended_action on drift alerts: check_meter / monitor / retrain_candidate (rule in docs/DRIFT.md)."""
from __future__ import annotations

from src.green_building.monitoring import run as R


def _a(type_, scope, check=None, key=("x",)):
    return {"type": type_, "scope": scope, "check": check, "key": key}


def test_rule():
    assert R.recommended_action(_a("data_quality", "building", "zero_run"), False) == "check_meter"
    assert R.recommended_action(_a("data_quality", "building", "dead_meter"), True) == "check_meter"
    assert R.recommended_action(_a("data_quality", "portfolio", "data_quality"), False) == "check_meter"
    assert R.recommended_action(_a("performance_drift", "meter"), False) == "retrain_candidate"
    assert R.recommended_action(_a("data_drift", "meter"), True) == "monitor"            # input KS
    assert R.recommended_action(_a("prediction_drift", "meter"), True) == "monitor"
    assert R.recommended_action(_a("data_drift", "site", "site_weather"), True) == "monitor"
    assert R.recommended_action(_a("data_drift", "building", "level"), False) == "monitor"
    assert R.recommended_action(_a("data_drift", "building", "level"), True) == "retrain_candidate"
    assert R.recommended_action(_a("performance_drift", "building", "error"), True) == "retrain_candidate"
    assert R.recommended_action(_a("data_drift", "portfolio", "level"), True) == "monitor"


def test_persistence_needs_three_consecutive_weeks():
    lvl = lambda: _a("data_drift", "building", "level", key=("bld", "level", "b1"))  # noqa: E731
    recs = {"2017-09-04": [lvl()], "2017-09-11": [lvl()], "2017-09-18": [lvl()], "2017-10-02": [lvl()],
            "2017-10-09": [lvl()], "2017-10-16": [lvl()]}
    R.assign_actions(recs)
    got = {w: al[0]["recommended_action"] for w, al in recs.items()}
    assert got == {"2017-09-04": "monitor", "2017-09-11": "monitor", "2017-09-18": "retrain_candidate",
                   "2017-10-02": "monitor",          # 2017-09-25 had no alert: the run starts again
                   "2017-10-09": "monitor", "2017-10-16": "retrain_candidate"}
