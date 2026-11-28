"""monitoring/simulate.py: the four drift transformations of the site's "Induce drift" panel (offline, synthetic week)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.green_building.monitoring import simulate as S

START = pd.Timestamp("2017-10-02")   # a Monday


def _week():
    idx = S.week_index(START)
    y = (10 + idx.hour + 5 * (idx.dayofweek < 5)).to_numpy("float64")   # weekdays 5 higher than weekends
    y[30] = np.nan                                                       # one missing hour (Tuesday 06:00)
    w = pd.DataFrame({"airTemperature": np.linspace(5, 25, S.WEEK_H), "dewTemperature": 3.0}, index=idx)
    return y, w


def test_inputs_are_never_modified():
    y, w = _week()
    y0, w0 = y.copy(), w.copy()
    for k in S.KINDS:
        S.apply(S.Drift(k), START, y, w)
    np.testing.assert_array_equal(y, y0)
    pd.testing.assert_frame_equal(w, w0)


def test_heatwave_changes_air_temperature_only():
    y, w = _week()
    y2, w2 = S.apply(S.Drift("heatwave", 4), START, y, w)
    np.testing.assert_allclose(w2["airTemperature"], w["airTemperature"] + 4)
    pd.testing.assert_series_equal(w2["dewTemperature"], w["dewTemperature"])
    np.testing.assert_array_equal(y2, y)
    hot = S.heatwave(pd.DataFrame({"airTemperature": [58.0, np.nan]}), 5)   # clipped to the API bound, NaN stays NaN
    assert hot["airTemperature"].iloc[0] == S.AIR_MAX_C and np.isnan(hot["airTemperature"].iloc[1])


@pytest.mark.parametrize("mode,expect", [("zero", 0.0), ("missing", np.nan)])
def test_sensor_fault_first_days(mode, expect):
    y, w = _week()
    y2, _ = S.apply(S.Drift("sensor_fault", 2, mode), START, y, w)
    np.testing.assert_array_equal(y2[:48], np.full(48, expect))
    np.testing.assert_array_equal(y2[48:], y[48:])


def test_new_equipment_scales_and_keeps_missing_hours_missing():
    y, w = _week()
    y2, _ = S.apply(S.Drift("new_equipment", 30), START, y, w)
    ok = np.isfinite(y)
    np.testing.assert_allclose(y2[ok], y[ok] * 1.3)
    assert np.isnan(y2[30])


def test_schedule_change_weekend_equals_weekday_mean_of_the_same_hour():
    y, w = _week()
    y2, _ = S.apply(S.Drift("schedule_change"), START, y, w)
    idx = S.week_index(START)
    for h in range(24):
        wk = y[(idx.dayofweek < 5) & (idx.hour == h)]
        assert np.allclose(y2[(idx.dayofweek >= 5) & (idx.hour == h)], np.nanmean(wk))
    np.testing.assert_array_equal(y2[idx.dayofweek < 5], y[idx.dayofweek < 5])   # weekdays unchanged (incl. the NaN)


def test_defaults_and_validation():
    assert S.Drift("heatwave").checked().size == 4 and S.Drift("new_equipment").checked().size == 30
    assert S.Drift("sensor_fault", 2.6).checked().size == 3
    for bad in (S.Drift("flood"), S.Drift("heatwave", 99), S.Drift("sensor_fault", 3, "stuck"), S.Drift("new_equipment", 0)):
        with pytest.raises(S.SimulationError):
            bad.checked()
    with pytest.raises(S.SimulationError):
        S.apply(S.Drift("new_equipment"), START, np.ones(10), pd.DataFrame())
    assert "+4 °C" in S.Drift("heatwave", 4).describe() and "stuck at 0" in S.Drift("sensor_fault", 1).checked().describe()
