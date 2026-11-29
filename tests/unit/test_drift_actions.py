"""recommended_action on drift alerts: check_meter / monitor / investigate_building / retrain_candidate (rule in
docs/DRIFT.md section 2)."""
from __future__ import annotations

from src.green_building.monitoring import run as R


def _a(type_, scope, check=None, key=("x",)):
    return {"type": type_, "scope": scope, "check": check, "key": key}


def test_rule():
    assert R.RETRAIN_WEEKS == 2 and R.INVESTIGATE_WEEKS == 3
    assert R.recommended_action(_a("data_quality", "building", "zero_run"), 1) == "check_meter"
    assert R.recommended_action(_a("data_quality", "building", "dead_meter"), 5) == "check_meter"
    assert R.recommended_action(_a("data_quality", "portfolio", "data_quality"), 1) == "check_meter"
    # model problem: the meter's pooled error ratio, two weeks in a row
    assert R.recommended_action(_a("performance_drift", "meter"), 1) == "monitor"
    assert R.recommended_action(_a("performance_drift", "meter"), 2) == "retrain_candidate"
    # one building's lasting change: never a retrain trigger
    for chk, typ in (("level", "data_drift"), ("schedule", "data_drift"), ("error", "performance_drift")):
        assert R.recommended_action(_a(typ, "building", chk), 2) == "monitor"
        assert R.recommended_action(_a(typ, "building", chk), 3) == "investigate_building"
        assert R.recommended_action(_a(typ, "building", chk), 10) == "investigate_building"
    assert R.recommended_action(_a("data_drift", "meter"), 5) == "monitor"            # input KS
    assert R.recommended_action(_a("prediction_drift", "meter"), 5) == "monitor"
    assert R.recommended_action(_a("data_drift", "site", "site_weather"), 5) == "monitor"
    assert R.recommended_action(_a("data_drift", "portfolio", "level"), 5) == "monitor"
    assert R.recommended_action(_a("performance_drift", "portfolio", "error"), 5) == "monitor"


def test_streaks_need_consecutive_weeks():
    lvl = lambda: _a("data_drift", "building", "level", key=("bld", "level", "b1"))  # noqa: E731
    err = lambda: _a("performance_drift", "meter", key=("error_ratio",))  # noqa: E731
    recs = {"2017-09-04": [lvl(), err()], "2017-09-11": [lvl(), err()], "2017-09-18": [lvl()], "2017-10-02": [lvl(), err()],
            "2017-10-09": [lvl()], "2017-10-16": [lvl(), err()]}
    R.assign_actions(recs)
    got = {w: [a["recommended_action"] for a in al] for w, al in recs.items()}
    assert got == {"2017-09-04": ["monitor", "monitor"],
                   "2017-09-11": ["monitor", "retrain_candidate"],
                   "2017-09-18": ["investigate_building"],
                   "2017-10-02": ["monitor", "monitor"],          # 2017-09-25 had no alert: both streaks start again
                   "2017-10-09": ["monitor"],
                   "2017-10-16": ["investigate_building", "monitor"]}   # error ratio missing on 10-09
