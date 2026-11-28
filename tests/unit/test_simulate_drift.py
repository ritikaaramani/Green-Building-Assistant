"""Simulated drift (monitoring/simulate.py, the site's Induce drift panel): each type changes the SHAPE of the week the
way a real building would, never the inputs, and never turns missing readings into numbers."""
import numpy as np
import pandas as pd
import pytest

from src.green_building.monitoring import simulate as S

START = pd.Timestamp("2017-07-17")   # a Monday
IDX = S.week_index(START)
HOUR, DOW, DAY = IDX.hour.to_numpy(), IDX.dayofweek.to_numpy(), np.arange(168) // 24
# An office-like week: 2 kWh at night, 10 kWh from 08:00 to 17:59 on weekdays, 3 kWh on weekend days
Y = np.where((DOW < 5) & (HOUR >= 8) & (HOUR < 18), 10.0, np.where(DOW < 5, 2.0, 3.0))
W = pd.DataFrame({"airTemperature": 22 + 6 * np.sin(2 * np.pi * (HOUR - 9) / 24), "dewTemperature": 12.0}, index=IDX)
CARD_3PC = {"model_form": "3PC", "baseload_daily": 100.0, "heating_balance_c": None, "cooling_balance_c": 18.0,
            "heating_slope_per_c_day": 0.0, "cooling_slope_per_c_day": 5.0}
CARD_1P = {"model_form": "1P", "baseload_daily": 100.0, "heating_balance_c": None, "cooling_balance_c": None,
           "heating_slope_per_c_day": 0.0, "cooling_slope_per_c_day": 0.0}
AFTERNOON, NIGHT = (HOUR >= 12) & (HOUR <= 17), HOUR <= 5


def run(kind, mode=None, size=None, ramp=0, y=Y, card=None):
    y0, w0 = y.copy(), W.copy()
    r = S.apply(S.Drift(kind, size, mode, ramp), START, y, W, card=card)
    np.testing.assert_array_equal(y, y0)          # inputs never modified
    pd.testing.assert_frame_equal(W, w0)
    return r


def test_heatwave_warms_afternoons_most_and_builds_up():
    r = run("heatwave", size=6.0, card=CARD_3PC)
    add = r.weather["airTemperature"].to_numpy() - W["airTemperature"].to_numpy()
    assert add.max() == pytest.approx(6.0)                               # peak = size, at 15:00 once built up
    assert add[AFTERNOON & (DAY >= 2)].mean() > 2 * add[NIGHT & (DAY >= 2)].mean()
    assert add[DAY == 0].max() < add[DAY >= 2].max()                    # builds up over the first days
    peaks = [add[DAY == d].max() for d in range(2, 7)]
    assert min(peaks) < max(peaks) and min(peaks) >= 0.6 * 6.0 - 1e-9    # some days hotter than others


def test_heatwave_energy_follows_the_cooling_slope():
    r = run("heatwave", size=6.0, card=CARD_3PC)
    d = r.readings - Y
    assert (d >= -1e-9).all() and d.sum() > 0
    assert d[AFTERNOON].mean() > 3 * d[NIGHT].mean()                    # cooling load is an afternoon load
    t0 = W["airTemperature"].to_numpy()
    t1 = r.weather["airTemperature"].to_numpy()
    for day in range(7):                                                # daily total = slope x change in daily mean
        h = DAY == day
        assert d[h].sum() == pytest.approx(5.0 * (t1[h].mean() - t0[h].mean()), rel=1e-6)


def test_heatwave_on_a_building_without_temperature_response_changes_weather_only():
    r = run("heatwave", card=CARD_1P)
    np.testing.assert_array_equal(r.readings, Y)
    assert "does not respond to temperature" in r.notes[0]
    assert (r.weather["airTemperature"] > W["airTemperature"]).all()


@pytest.mark.parametrize("mode", S.FAULT_MODES)
def test_sensor_fault_hits_only_the_last_days(mode):
    r = run("sensor_fault", mode, size=2)
    before, fault = slice(0, 120), slice(120, 168)
    np.testing.assert_array_equal(r.readings[before], Y[before])
    got = r.readings[fault]
    if mode == "zero":
        assert (got == 0).all()
    elif mode == "missing":
        assert np.isnan(got).all()
    elif mode == "flatline":
        assert (got == Y[119]).all() and not np.array_equal(got, Y[fault])   # held at the last good value (Fri 23:00)
    elif mode == "spikes":
        ratio = got / Y[fault]
        hit = ratio > 1
        assert 1 <= hit.sum() <= 20 and (ratio[hit] >= 3).all() and (ratio[hit] <= 6).all()
        assert (ratio[~hit] == 1).all()
    else:   # calibration: 5 % higher on fault day 1, 10 % on day 2
        np.testing.assert_allclose(got[:24] / Y[120:144], 1.05)
        np.testing.assert_allclose(got[24:] / Y[144:], 1.10)


def test_missing_readings_stay_missing():
    y = Y.copy()
    y[[3, 50, 100, 160]] = np.nan
    for kind in S.KINDS:
        for mode in S.MODES[kind]:
            r = S.apply(S.Drift(kind, None, mode), START, y, W, card=CARD_3PC)
            assert np.isnan(r.readings[[3, 50, 100]]).all(), (kind, mode)


@pytest.mark.parametrize("mode", S.MODES["new_equipment"])
def test_new_equipment_adds_the_share_with_its_own_shape(mode):
    r = run("new_equipment", mode, size=25)
    d = r.readings - Y
    assert d.sum() == pytest.approx(0.25 * Y.sum())
    assert (d >= -1e-9).all()
    if mode == "cycling":                                               # on/off blocks, day and night, not a flat lift
        on = d > 0
        assert 0.25 < on.mean() < 0.75 and on[NIGHT].any() and on[AFTERNOON].any()
        assert (np.diff(on.astype(int)) != 0).sum() >= 30                # switches many times a week
        assert len({tuple(on[DAY == k]) for k in range(7)}) == 7         # a different pattern every day
    elif mode == "operating_hours":
        busy = (DOW < 5) & (HOUR >= 8) & (HOUR < 18)
        assert (d[~busy] == 0).all() and (d[busy] > 0).all()
        assert d[busy & (HOUR == 8)].mean() < d[busy & (HOUR == 12)].mean()   # ramps at the edges
        per_day = [d[(DAY == k) & (HOUR == 12)][0] for k in range(5)]
        assert np.ptp(per_day) > 0                                      # varies from day to day
    else:
        hot = W["airTemperature"].to_numpy() > S.COOLING_BASE_C
        assert (d[~hot] == 0).all() and d[AFTERNOON].mean() > d[NIGHT].mean()


def test_new_equipment_phase_in():
    d = run("new_equipment", "cycling", size=25, ramp=3).readings - Y
    flat = run("new_equipment", "cycling", size=25, ramp=0).readings - Y
    d = np.where(flat > 0, d / np.where(flat > 0, flat, 1), np.nan)      # phase-in factor per hour
    per_day = [np.nanmean(d[DAY == k]) for k in range(7)]
    assert per_day[0] < per_day[1] < per_day[2] < per_day[3] == pytest.approx(per_day[6])


def test_schedule_later_and_earlier_move_the_ramp_in_time():
    # a day with a real ramp: 2 at night, up 4-6-8 from 06:00, 10 from 09:00 to 16:59, down 8-6-4 from 17:00
    day = np.array([2] * 6 + [4, 6, 8] + [10] * 8 + [8, 6, 4] + [2] * 4, dtype=float)
    y = np.concatenate([day] * 5 + [np.full(24, 3.0)] * 2)
    later = run("schedule_change", "later", size=2, y=y).readings
    earlier = run("schedule_change", "earlier", size=2, y=y).readings
    np.testing.assert_array_equal(later[:24], [2] * 6 + [4, 6, 8] + [10] * 10 + [8, 6, 4, 2, 2])     # ramp-down 2 h later
    np.testing.assert_array_equal(earlier[:24], [2] * 4 + [4, 6, 8] + [10] * 10 + [8, 6, 4] + [2] * 4)  # ramp-up 2 h earlier
    np.testing.assert_array_equal(later[120:], y[120:])                  # quiet days untouched
    assert "Busy days this week: Mon, Tue, Wed, Thu, Fri" in run("schedule_change", "later", y=y).notes[0]


def test_schedule_quiet_days_follow_the_busiest_real_day():
    y = Y.copy()
    y[24:48] *= 1.1                                                     # Tuesday is the busiest day
    full = run("schedule_change", "quiet_days", size=100, y=y).readings
    half = run("schedule_change", "quiet_days", size=50, y=y).readings
    we = DOW >= 5
    np.testing.assert_allclose(full[120:144], y[24:48])
    np.testing.assert_allclose(half[we], 0.5 * (y[we] + np.tile(y[24:48], 2)))
    np.testing.assert_array_equal(full[~we], y[~we])


def test_busy_days_come_from_the_data():
    y = Y.copy()
    y[:24] = 2.0                                                        # quiet Monday, busy Saturday and Sunday
    y[120:168] = np.tile(Y[24:48], 2)
    assert list(S.busy_days(y)) == [1, 2, 3, 4, 5, 6]
    full = run("schedule_change", "quiet_days", size=100, y=y).readings
    np.testing.assert_array_equal(full[:24], Y[24:48])                  # quiet Monday now runs like a busy day
    np.testing.assert_array_equal(full[24:], y[24:])


def test_flat_building_has_no_schedule_to_change():
    r = run("schedule_change", "later", y=np.full(168, 5.0))
    np.testing.assert_array_equal(r.readings, 5.0)
    assert "no clear working hours" in r.notes[0]


def test_defaults_and_validation():
    for kind in S.KINDS:
        d = S.Drift(kind).checked()
        assert d.mode == S.MODES[kind][0] and d.size == S.size_spec(kind, d.mode)[0] and d.describe()
    assert S.Drift("schedule_change", None, "quiet_days").checked().size == 100.0
    for bad in (S.Drift("flood"), S.Drift("heatwave", 99), S.Drift("sensor_fault", 3, "melted"),
                S.Drift("new_equipment", 25, "always_on", 9), S.Drift("schedule_change", 12, "later")):
        with pytest.raises(S.SimulationError):
            bad.checked()
    with pytest.raises(S.SimulationError):
        S.apply(S.Drift("heatwave"), START, Y[:100], W)
