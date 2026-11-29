"""Live drift factors (src/green_building/live/factors.py) and the urgency rules (live/step.verdict), on synthetic data:
gradual, seeded and window-independent drift; missing readings stay missing; documented urgency levels."""
import numpy as np
import pandas as pd
import pytest

from src.green_building.live import factors as F
from src.green_building.live import step as S

ONSET = pd.Timestamp("2017-07-10")          # a Monday
IDX = pd.date_range(ONSET - pd.Timedelta(days=7), ONSET + pd.Timedelta(days=21) - pd.Timedelta(hours=1), freq="h")
H, DOW = IDX.hour.to_numpy(), IDX.dayofweek.to_numpy()
# office: 10 in weekday hours 08-17, 2 at night, 3 at weekends
Y = np.where((DOW < 5) & (H >= 8) & (H < 18), 10.0, np.where(DOW < 5, 2.0, 3.0))
W = pd.DataFrame({"airTemperature": 22 + 6 * np.sin(2 * np.pi * (H - 9) / 24), "dewTemperature": 12.0}, index=IDX)
CARD = {"model_form": "4P", "baseload_daily": 100.0, "cooling_balance_c": 18.0, "cooling_slope_per_c_day": 5.0,
        "heating_balance_c": 10.0, "heating_slope_per_c_day": 3.0}
PIDX = pd.date_range(ONSET - pd.Timedelta(days=28), ONSET - pd.Timedelta(hours=1), freq="h")
PY = np.where((PIDX.dayofweek < 5) & (PIDX.hour >= 8) & (PIDX.hour < 18), 10.0, np.where(PIDX.dayofweek < 5, 2.0, 3.0))
PROF = F.profile(PIDX, PY)


def run(*factors, idx=IDX, y=Y, w=W, card=CARD, seed=F.SEED):
    y0, w0 = y.copy(), w.copy()
    fs = [f.checked(ONSET) for f in factors]
    r = F.apply(F.Drift(fs, seed), idx, y, w, PROF, card)
    np.testing.assert_array_equal(y, y0)
    pd.testing.assert_frame_equal(w, w0)
    return r


def test_profile_learns_the_building_from_real_data():
    assert PROF.busy_days == [0, 1, 2, 3, 4] and (PROF.open_h, PROF.close_h) == (8, 17)
    assert "busy days Mon, Tue, Wed, Thu, Fri" in PROF.describe()


def test_ramp_is_zero_before_the_onset_then_rises_to_full():
    f = F.Factor("baseload_creep", 50, ONSET, 48).checked(ONSET)
    r = F.ramp(IDX, f)
    assert (r[IDX < ONSET] == 0).all() and (r[IDX >= ONSET + pd.Timedelta(hours=47)] == 1).all()
    mid = r[(IDX >= ONSET) & (IDX < ONSET + pd.Timedelta(hours=47))]
    assert (np.diff(mid) > 0).all()
    assert (F.ramp(IDX, F.Factor("stuck", None, ONSET, 0).checked(ONSET))[IDX >= ONSET] == 1).all()


@pytest.mark.parametrize("key,mode", [(k, m) for k in F.ORDER for m in (F.CATALOG[k]["modes"] or [None])])
def test_every_factor_leaves_the_past_alone_and_changes_the_future(key, mode):
    r = run(F.Factor(key, None, ONSET, 24, mode))
    before = IDX < ONSET
    np.testing.assert_array_equal(r.readings[before], Y[before])
    after = ~before
    changed = not np.array_equal(np.nan_to_num(r.readings[after], nan=-1), Y[after]) or \
        not r.weather.loc[after].equals(W.loc[after])
    assert changed, key
    assert (np.nan_to_num(r.readings) >= 0).all()


def test_same_seed_same_drift_and_windows_agree():
    fs = (F.Factor("noise", 30, ONSET, 72), F.Factor("equipment_added", 40, ONSET, 48, "cycling"), F.Factor("heatwave", 6, ONSET, 48))
    a, b = run(*fs), run(*fs)
    np.testing.assert_array_equal(a.readings, b.readings)
    # a later window (whole days) gives the same values for the hours it shares: the server can be stateless
    sub = IDX >= ONSET + pd.Timedelta(days=7)
    c = run(*fs, idx=IDX[sub], y=Y[sub], w=W.loc[sub])
    np.testing.assert_allclose(c.readings, a.readings[sub])
    assert not np.array_equal(run(*fs, seed=7).readings, a.readings)


def test_missing_readings_stay_missing():
    y = Y.copy()
    y[[200, 300, 400]] = np.nan
    for k in F.ORDER:
        r = run(F.Factor(k, None, ONSET, 0, (F.CATALOG[k]["modes"] or [None])[0]), y=y)
        assert np.isnan(r.readings[[200, 300, 400]]).all(), k


def test_heatwave_follows_the_cooling_slope_and_warms_afternoons_most():
    r = run(F.Factor("heatwave", 8, ONSET, 0))
    add = (r.weather["airTemperature"] - W["airTemperature"]).to_numpy()
    after = IDX >= ONSET
    assert add[after & (H == 15)].mean() > 2 * add[after & (H == 3)].mean()
    assert (r.readings[after] >= Y[after] - 1e-9).all() and r.readings[after].sum() > Y[after].sum()


def test_building_without_temperature_response_gets_weather_only():
    flat = {"model_form": "1P", "baseload_daily": 100.0, "cooling_slope_per_c_day": 0.0, "heating_slope_per_c_day": 0.0}
    r = run(F.Factor("warming_trend", 4, ONSET, 0), card=flat)
    np.testing.assert_array_equal(r.readings, Y)
    assert any("does not respond" in n for n in r.notes)


def test_timer_load_is_a_learnable_pattern_and_adds_the_share():
    r = run(F.Factor("equipment_added", 40, ONSET, 0, "timer"))
    d = (r.readings - Y)[IDX >= ONSET]
    on = d > 0
    assert set(np.flatnonzero(on) % 3) == {np.flatnonzero(on)[0] % 3}          # every third hour
    assert d.sum() == pytest.approx(0.40 * PROF.mean * on.size, rel=0.01)


def test_sensor_factors():
    stuck = run(F.Factor("stuck", None, ONSET, 0)).readings
    assert (stuck[IDX >= ONSET] == Y[IDX < ONSET][-1]).all()
    drop = run(F.Factor("dropouts", 50, ONSET, 0)).readings[IDX >= ONSET]
    assert 0.4 < np.isnan(drop).mean() < 0.6
    bias = run(F.Factor("calibration_bias", 10, ONSET, 0)).readings
    np.testing.assert_allclose(bias[IDX >= ONSET], 1.1 * Y[IDX >= ONSET])


def test_repurposed_keeps_each_days_total_but_changes_its_shape():
    r = run(F.Factor("repurposed", 100, ONSET, 0, "residential")).readings
    day = IDX.normalize()
    after = IDX >= ONSET
    tot0 = pd.Series(Y[after]).groupby(day[after]).sum().to_numpy()
    tot1 = pd.Series(r[after]).groupby(day[after]).sum().to_numpy()
    np.testing.assert_allclose(tot1, tot0)
    assert r[after & (H == 19) & (DOW < 5)].mean() > r[after & (H == 12) & (DOW < 5)].mean()   # evening peak now


def test_validation():
    for bad in (F.Factor("flood"), F.Factor("heatwave", 99), F.Factor("equipment_added", 20, None, 0, "laser"),
                F.Factor("noise", 10, None, 10 ** 6)):
        with pytest.raises(F.DriftError):
            bad.checked(ONSET)
    cat = F.catalog()
    assert {f["kind"] for f in cat["factors"]} == {"data drift", "concept drift", "data quality"}
    assert [g["group"] for g in cat["groups"]] == ["Weather", "Occupancy and schedule", "Equipment degradation", "New load",
                                                   "Usage change", "Sensor and meter"]


# ------------------------------------------------------------------ urgency rules (docs: live/step.py)
def det(*alert_sets, er=0.5, thr=1.75):
    pts = [{"scores": {"error_ratio": er, "error_threshold": thr, "level_ratio": 1.0, "stuck_hours": 0, "zero_run_hours": 0,
                       "missing_run_hours": 0}, "alerts": [{"check": c, "type": "x"} for c in a]} for a in alert_sets]
    return {"available": True, "checkpoints": pts}


@pytest.mark.parametrize("d,expected", [
    (det([], [], [], []), "OK"),
    (det([], [], [], ["level"]), "Watch"),
    (det([], [], [], ["error"], er=2.0), "Medium"),
    (det(["error"], ["error"], ["error"], ["error"], er=2.0), "High"),
    (det([], [], [], ["error"], er=3.6), "High"),
    (det([], [], [], ["error"], er=5.5), "Critical"),
    (det([], [], [], ["stuck_value"]), "Critical"),
])
def test_urgency_levels(d, expected):
    v = S.verdict(d, 0.1, 0.12, None)
    assert v["urgency"] == expected
    meter_fault = any(a["check"] == "stuck_value" for a in d["checkpoints"][-1]["alerts"])
    assert v["retrain_offered"] == (expected in ("Medium", "High", "Critical") and not meter_fault)


def test_watch_says_the_model_is_coping():
    assert "coping" in S.verdict(det([], [], [], ["site_weather"]), 0.1, 0.09, 3.0)["headline"]


# ------------------------------------------------------------------ Models 1, 3, 4: shared verdict rule (live/models.py)
from src.green_building.live import models as LM  # noqa: E402

WORDS = {i: f"level {i}" for i in range(5)}
GAUGE = {"key": "x", "label": "x", "value": 1, "threshold": 1}


@pytest.mark.parametrize("ratios,base,expected", [
    ([0.1, 0.1, 0.1, 0.2], {}, "OK"),
    ([0.1, 0.1, 0.1, 0.8], {}, "Watch"),
    ([0.1, 0.1, 0.1, 0.2], {"level": 1}, "Watch"),            # inputs changed, the model's own measure is normal
    ([0.1, 0.1, 0.5, 1.2], {}, "Medium"),
    ([1.1, 1.2, 1.1, 1.3], {}, "High"),                      # over the line at all four checkpoints
    ([0.1, 0.1, 0.5, 2.1], {}, "High"),
    ([0.1, 0.1, 0.5, 3.2], {}, "Critical"),
    ([0.1, 0.1, 0.1, 0.1], {"alerts": [{"check": "stuck_value"}]}, "Critical"),
    ([None, None, None, None], {}, "OK"),
])
def test_model_verdict_levels(ratios, base, expected):
    v = LM.model_verdict(base, ratios, GAUGE, WORDS, retrain=True)
    assert v["urgency"] == expected
    fault = any(a["check"] == "stuck_value" for a in base.get("alerts", []))
    assert v["retrain_offered"] == (expected in ("Medium", "High", "Critical") and not fault)
    if fault:
        assert "meter" in v["headline"]
    assert v["gauges"][0] is GAUGE


def test_model_verdict_without_retrain_never_offers_it():
    assert not LM.model_verdict({}, [2, 2, 2, 2], GAUGE, WORDS)["retrain_offered"]


def test_daily_totals_follow_the_pipeline_gate():
    idx = pd.date_range("2017-07-10", periods=72, freq="h")
    y = np.ones(72)
    y[24:24 + 10] = np.nan                         # day 2 has 14 hours: under daily_min_hours -> missing, never zero
    d = LM.daily(idx, y, np.full(72, 20.0))
    assert d["total"].iloc[0] == 24 and np.isnan(d["total"].iloc[1]) and d["total"].iloc[2] == 24
    assert list(d["weekend"]) == [0.0, 0.0, 0.0]


def test_suggestion_energy_is_this_meters_own_figure():
    ebm = '[{"meter": "electricity", "value": 1200.4, "unit": "kWh", "rank_in_meter": 7}, {"meter": "steam", "value": 9e6, "unit": "native units", "rank_in_meter": 2}]'
    assert S.meter_energy(ebm, "electricity") == {"energy_at_stake_yr": 1200.0, "energy_unit": "kWh", "energy_rank_in_meter": 7}
    assert S.meter_energy(ebm, "steam")["energy_unit"] == "native units"          # never relabelled as kWh
    assert S.meter_energy(ebm, "gas") == {"energy_at_stake_yr": None, "energy_unit": None, "energy_rank_in_meter": None}
    assert S.meter_energy(None, "electricity")["energy_at_stake_yr"] is None


def test_recommender_keeps_one_figure_per_meter_in_its_own_unit():
    from src.green_building.recommendations import integrated as I
    trig = [I._ev("M1", "o", 1, "d", 0.5, None, "electricity", 500.0, "kWh"),
            I._ev("M4", "o", 1, "d", 0.5, None, "electricity", 800.0, "kWh"),          # overlapping: the larger, not the sum
            I._ev("M4", "o", 1, "d", 0.5, None, "steam", 9e6, "native units"),
            I._ev("M4", "o", 1, "d", 0.5, None, "gas", None, None)]                   # no quantity: no figure
    out = I.energy_by_meter(trig, {"electricity": 8000.0, "steam": 3e7})
    assert [(x["meter"], x["value"], x["unit"]) for x in out] == [("electricity", 800.0, "kWh"), ("steam", 9e6, "native units")]
    assert out[0]["share_of_meter_use"] == 0.1 and out[1]["share_of_meter_use"] == 0.3
    assert trig[2]["impact_kwh_yr"] is None                                       # native units never reach the kWh field
