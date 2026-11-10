"""Phase 1 unit tests: leakage guards, splits, efficiency maths, change-point fit, anomaly episodes, recommender."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.green_building.config import load_config, split_of, splits
from src.green_building.features import timeseries as fts
from src.green_building.models.anomaly.detector import episodes
from src.green_building.models.efficiency.benchmark import band_of, percentile_in
from src.green_building.models.performance.analysis import fit_changepoint, fit_stats, predict_cp
from src.green_building.recommendations.integrated import recommend


# ------------------------------------------------------------------ splits
def test_splits_are_chronological_and_disjoint():
    sp = splits(load_config())
    assert sp["train"].start == pd.Timestamp("2016-01-01")
    assert sp["train"].end == sp["validation"].start == pd.Timestamp("2017-01-01")
    assert sp["validation"].end == sp["test"].start == pd.Timestamp("2017-07-01")
    assert sp["test"].end == pd.Timestamp("2018-01-01")
    ts = pd.Series(pd.date_range("2016-01-01", "2017-12-31 23:00", freq="h"))
    lab = split_of(ts)
    assert lab.notna().all()
    assert (lab == "train").sum() == 8784 and (lab == "validation").sum() == 4344 and (lab == "test").sum() == 4416


# ------------------------------------------------------------------ leakage
def _wide():
    idx = pd.date_range("2016-01-01", periods=400, freq="h")
    return pd.DataFrame({"a": np.arange(400, dtype=float), "b": np.arange(400, dtype=float) * 2}, index=idx)


def test_lag_never_uses_current_hour():
    w = _wide()
    with pytest.raises(ValueError):
        fts.lag(w, 0)
    l1 = fts.lag(w, 1)
    assert np.isnan(l1.iloc[0, 0]) and (l1.iloc[1:, 0].to_numpy() == w.iloc[:-1, 0].to_numpy()).all()


def test_past_rolling_window_excludes_target_hour():
    w = _wide()
    with pytest.raises(ValueError):
        fts.past_rolling(w, 24, 0)
    r = fts.past_rolling(w, 24, 1)
    # at t=100 the window is hours 76..99, mean 87.5 (target hour 100 excluded)
    assert r["a"].iloc[100] == pytest.approx(87.5)
    # changing the future must not change past features
    w2 = w.copy(); w2.iloc[200:] = 1e9
    assert np.allclose(fts.past_rolling(w2, 24, 1).iloc[:201].fillna(-1), r.iloc[:201].fillna(-1))


def test_calendar_and_degree_days():
    idx = pd.date_range("2016-01-02", periods=48, freq="h")  # Saturday
    c = fts.calendar(idx)
    assert c["is_weekend"].iloc[0] == 1 and c["hour"].iloc[5] == 5
    dd = fts.degree_days(pd.Series([10.0, 18.0, 25.0]), 18.0)
    assert dd["hdd"].tolist() == [8.0, 0.0, 0.0] and dd["cdd"].tolist() == [0.0, 0.0, 7.0]


def test_schedule_kpis_detects_flat_vs_scheduled_load():
    idx = pd.date_range("2016-01-04", periods=24 * 60, freq="h")
    flat = pd.Series(10.0, index=idx)
    sched = pd.Series(np.where((idx.hour >= 8) & (idx.hour < 18) & (idx.dayofweek < 5), 20.0, 5.0), index=idx)
    kf, ks = fts.schedule_kpis(flat, [0, 1, 2, 3, 4, 5], [10, 11, 12, 13, 14, 15, 16]), fts.schedule_kpis(sched, [0, 1, 2, 3, 4, 5], [10, 11, 12, 13, 14, 15, 16])
    assert kf["night_to_day_ratio"] == pytest.approx(1.0) and ks["night_to_day_ratio"] == pytest.approx(0.25)
    assert ks["weekend_to_weekday_ratio"] < 1
    assert fts.schedule_kpis(flat.iloc[:100], [0], [12]) == {}  # too short -> no KPIs


def test_missing_not_filled_in_lags():
    w = _wide(); w.iloc[50, 0] = np.nan
    assert np.isnan(fts.lag(w, 1).iloc[51, 0])


# ------------------------------------------------------------------ efficiency (Model 1)
def test_percentile_counts_peers_with_higher_intensity():
    peers = np.array([10.0, 20.0, 30.0, 40.0])
    assert percentile_in(peers, 5.0)[0] == 100.0          # lowest intensity -> most efficient
    assert percentile_in(peers, 45.0)[0] == 0.0
    assert percentile_in(peers, 20.0)[0] == pytest.approx(62.5)  # 2 higher + half a tie


def test_band_cuts():
    out = band_of(np.array([0.0, 33.0, 33.4, 66.6, 66.7, 100.0]), [33.333, 66.667])
    assert out.tolist() == ["inefficient", "inefficient", "typical", "typical", "efficient", "efficient"]


# ------------------------------------------------------------------ change-point (Model 4)
def test_changepoint_recovers_heating_and_cooling():
    rng = np.random.default_rng(0)
    T = rng.uniform(-10, 35, 700)
    wk = (rng.random(700) < 2 / 7).astype(float)
    y = 100 + 4 * np.maximum(0, 12 - T) + 6 * np.maximum(0, T - 22) - 15 * wk + rng.normal(0, 2, 700)
    fit = fit_changepoint(T, y, wk, np.arange(8, 27, 1.0))
    assert fit["form"] == "5P"
    assert fit["th"] == pytest.approx(12, abs=1) and fit["tc"] == pytest.approx(22, abs=1)
    assert fit["heating_slope"] == pytest.approx(4, rel=0.1) and fit["cooling_slope"] == pytest.approx(6, rel=0.1)
    s = fit_stats(y, predict_cp(fit, T, wk), 6)
    assert s["cvrmse"] < 0.05 and abs(s["nmbe"]) < 0.01


def test_changepoint_flat_load_is_1p():
    rng = np.random.default_rng(1)
    T = rng.uniform(-5, 30, 400)
    fit = fit_changepoint(T, 50 + rng.normal(0, 1, 400), np.zeros(400), np.arange(8, 27, 2.0))
    assert fit["form"] == "1P" and fit["heating_slope"] == 0 and fit["cooling_slope"] == 0


# ------------------------------------------------------------------ anomaly episodes (Model 3)
def _scored(hours, residual, start="2017-08-07 00:00"):
    ts = pd.date_range(start, periods=hours, freq="h")
    return pd.DataFrame({"building_id": "B", "timestamp": ts, "is_anomaly": True, "severity": "medium",
                         "anomaly_score": 0.1, "residual_norm": residual, "actual": 10.0, "forecast": 5.0})


@pytest.mark.parametrize("hours,residual,start,expected", [
    (2, 1.0, "2017-08-09 13:00", "spike"),
    (30, 1.0, "2017-08-09 13:00", "level_shift"),
    (5, 1.0, "2017-08-09 00:00", "elevated_baseload"),
    (8, 1.0, "2017-08-12 10:00", "weekend_operation"),   # Saturday daytime
    (8, 1.0, "2017-08-09 10:00", "abnormal_operation"),
    (4, -1.0, "2017-08-09 10:00", "drop"),
])
def test_episode_typing(hours, residual, start, expected):
    ep = episodes(_scored(hours, residual, start))
    assert len(ep) == 1 and ep["type"].iloc[0] == expected and ep["duration_h"].iloc[0] == hours


def test_episodes_split_on_gaps():
    s = pd.concat([_scored(3, 1.0, "2017-08-09 10:00"), _scored(3, 1.0, "2017-08-09 20:00")])
    assert len(episodes(s, gap_hours=1)) == 2


# ------------------------------------------------------------------ recommender
def _ev(cond, model, strength=0.8, conf=0.9):
    return {"model": model, "output": "x", "value": 1, "detail": f"{cond} detail", "strength": strength,
            "confidence": conf, "condition": cond}


def test_recommend_links_actions_to_triggering_models():
    st = {"building_id": "B1", "efficiency_category": "inefficient", "nighttime_anomaly": True, "high_baseload": True,
          "hvac_available": True, "occupancy_control_available": None}
    ev = [_ev("inefficient_building", "Model 1 efficiency"), _ev("nighttime_anomaly", "Model 3 anomaly", 1.0, None),
          _ev("high_baseload", "Model 4 performance", 0.6)]
    recs = recommend(st, ev)
    assert recs, "conditions from three models must produce recommendations"
    for r in recs:
        assert r["building_id"] == "B1" and r["action"] and r["reason"] and r["models"]
        assert r["severity"] in {"high", "medium", "low"} and 0 <= r["priority_score"] <= 1
        assert r["score_basis"] == "assumption"
        assert set(r["matched_conditions"]) <= {"inefficient_building", "nighttime_anomaly", "high_baseload"}
        assert all(t["model"] in {"Model 1 efficiency", "Model 3 anomaly", "Model 4 performance"} for t in r["triggered_by"])
    assert [r["rank"] for r in recs] == list(range(1, len(recs) + 1))
    assert recs == sorted(recs, key=lambda r: -r["priority_score"])
    assert not any("saving" in k for r in recs for k in r)  # no claimed savings


def test_recommend_respects_capability_and_no_evidence():
    st = {"building_id": "B2", "hvac_available": False, "occupancy_control_available": None}
    assert recommend(st, []) == []
    st = {"building_id": "B3", "weather_sensitive_heating": True, "hvac_available": False}
    recs = recommend(st, [_ev("weather_sensitive_heating", "Model 4 performance")])
    assert all(not r["requires_capability_check"] for r in recs)


# ------------------------------------------------------------------ tracking config
def test_wandb_settings_from_config_and_env_override(monkeypatch):
    from src.green_building.tracking.wandb_utils import wandb_settings
    cfg = {"tracking": {"wandb": {"entity": "cfg-entity", "project": "proj"}}}
    monkeypatch.delenv("WANDB_ENTITY", raising=False)
    assert wandb_settings(cfg) == {"entity": "cfg-entity", "project": "proj"}
    monkeypatch.setenv("WANDB_ENTITY", "env-entity")
    assert wandb_settings(cfg)["entity"] == "env-entity"
    monkeypatch.delenv("WANDB_ENTITY")
    assert wandb_settings({"tracking": {"wandb": {"entity": None, "project": "p"}}})["entity"] is None
    # the repo config must not pin anyone's personal account
    assert load_config()["tracking"]["wandb"]["entity"] is None
