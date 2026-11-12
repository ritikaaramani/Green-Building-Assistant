"""Unified recommendation engine: combines the outputs of all four models.

Inputs (data/outputs/):
  efficiency/efficiency.parquet       Model 1  per building x meter: percentile, band, confidence
  prediction/predictions_h24.parquet  Model 2  day-ahead forecasts (test period)
  anomaly/episodes.parquet            Model 3  typed anomaly episodes with severity
  performance/performance.parquet     Model 4  change-point fit, KPIs, peer-relative flags

Assessment window: the last 28 days of the test period (2017-12-04..2017-12-31) for demand
comparisons, and the whole test period (2017-07..12) for anomaly episodes. This is the "as of
end-2017" view of the portfolio.

For every building the adapter builds the `building_state` that the existing ranker accepts
(ranker.get_conditions / rank_interventions), plus an evidence list naming the model, the output
and its value. Priority = 0.6 x catalogue priority (assumption-based) + 0.4 x evidence strength
(0-1, from the model outputs). Catalogue scores are assumptions, never measured savings.

Usage: python -m src.green_building.recommendations.integrated
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from src.green_building.config import load_config, path, splits
from src.green_building.models.performance.analysis import predict_cp
from src.green_building.recommendations.catalog import INTERVENTIONS, SCORE_BASIS
from src.green_building.recommendations.explain import CONDITION_EXPLANATIONS
from src.green_building.recommendations.ranker import calculate_priority, get_conditions

WINDOW_DAYS = 28
THERMAL_METERS = {"chilledwater", "steam", "hotwater", "gas"}


def _ev(model: str, output: str, value, detail: str, strength: float, confidence=None) -> dict:
    return {"model": model, "output": output, "value": value, "detail": detail,
            "strength": float(np.clip(strength, 0, 1)), "confidence": confidence}


def expected_vs_forecast(perf: pd.DataFrame, preds24: pd.DataFrame, daily: pd.DataFrame, end: pd.Timestamp) -> pd.DataFrame:
    """Mean daily day-ahead forecast vs Model 4 weather-normalised expectation over the window."""
    start = end - pd.Timedelta(days=WINDOW_DAYS)
    p = preds24[(preds24["timestamp"] >= start) & (preds24["timestamp"] < end)].copy()
    p["date"] = p["timestamp"].dt.normalize()
    fc = p.groupby(["building_id", "date"], observed=True).agg(forecast=("xgboost", "sum"), actual=("actual", "sum"), hours=("xgboost", "size"))
    fc = fc[fc["hours"] >= 20].reset_index()
    el = perf[(perf["meter_type"] == "electricity") & perf["model_reliable"]].set_index("building_id")
    w = daily[["building_id", "date", "temp_mean_c"]]
    fc = fc.merge(w, on=["building_id", "date"], how="left").dropna(subset=["temp_mean_c"])
    rows = []
    for bid, g in fc.groupby("building_id", observed=True):
        if bid not in el.index or len(g) < 14:
            continue
        c = el.loc[bid]
        fit = {"th": c["heating_balance_c"] if pd.notna(c["heating_balance_c"]) else None,
               "tc": c["cooling_balance_c"] if pd.notna(c["cooling_balance_c"]) else None}
        beta = [c["baseload_daily"], c["weekend_offset_daily"]]
        if fit["th"] is not None:
            beta.append(c["heating_slope_per_c_day"])
        if fit["tc"] is not None:
            beta.append(c["cooling_slope_per_c_day"])
        fit["beta"] = np.array(beta)
        wk = (g["date"].dt.dayofweek >= 5).astype(float).to_numpy()
        exp = predict_cp(fit, g["temp_mean_c"].to_numpy(), wk)
        rows.append({"building_id": bid, "days": len(g), "forecast_daily_kwh": float(g["forecast"].mean() * 24 / g["hours"].mean()),
                     "actual_daily_kwh": float(g["actual"].mean() * 24 / g["hours"].mean()), "expected_daily_kwh": float(np.mean(exp))})
    return pd.DataFrame(rows)


def build_states(cfg: dict) -> tuple[pd.DataFrame, dict[str, list[dict]]]:
    out = path("outputs", cfg)
    unified = path("unified", cfg)
    sp = splits(cfg)
    eff = pd.read_parquet(out / "efficiency" / "efficiency.parquet")
    perf = pd.read_parquet(out / "performance" / "performance.parquet")
    eps = pd.read_parquet(out / "anomaly" / "episodes.parquet")
    eps = eps[eps["split"] == "test"]
    preds24 = pd.read_parquet(out / "prediction" / "predictions_h24.parquet", columns=["building_id", "timestamp", "split", "actual", "xgboost"])
    preds24 = preds24[preds24["split"] == "test"]
    daily = pd.read_parquet(unified / "building_daily.parquet", columns=["building_id", "date", "temp_mean_c"])
    buildings = pd.read_parquet(unified / "buildings.parquet").set_index("building_id")
    demand = expected_vs_forecast(perf, preds24, daily, sp["test"].end).set_index("building_id")

    states, evidence = [], {}
    for bid, b in buildings.iterrows():
        st: dict = {"building_id": bid}
        ev: list[dict] = []
        # Model 1 - efficiency (any meter in the inefficient band with medium/high confidence)
        e = eff[(eff["building_id"] == bid) & (eff["efficiency_band"] == "inefficient")]
        if len(e):
            st["efficiency_category"] = "inefficient"
            for _, r in e.iterrows():
                ev.append(_ev("Model 1 efficiency", f"{r['meter_type']} efficiency percentile", round(r["efficiency_percentile"], 1),
                              f"{r['meter_type']} intensity {r['intensity_per_sqm_yr']:.1f} {r['unit'].split(' ')[0]}/m²/yr is in the "
                              f"{r['efficiency_percentile']:.0f}th efficiency percentile of {r['peer_n']} peers ({r['peer_group']}); "
                              f"{r['intensity_vs_peer_median']:.2f}x the peer median",
                              1 - r["efficiency_percentile"] / 100, r["confidence"]) | {"condition": "inefficient_building"})
        # Model 2 + Model 4 - forecast demand vs weather-normalised expectation
        if bid in demand.index:
            d = demand.loc[bid]
            st["predicted_energy_kwh"] = d["forecast_daily_kwh"]
            st["expected_energy_kwh"] = max(d["expected_daily_kwh"], 1e-6)
            ratio = d["forecast_daily_kwh"] / st["expected_energy_kwh"]
            st["demand_ratio"] = ratio
            if ratio > 1.2:
                ev.append(_ev("Model 2 prediction + Model 4 performance", "day-ahead forecast / weather-normalised expectation", round(ratio, 2),
                              f"Day-ahead forecasts average {d['forecast_daily_kwh']:.0f} kWh/day over the last {WINDOW_DAYS} days vs "
                              f"{d['expected_daily_kwh']:.0f} kWh/day expected for the observed weather ({ratio:.2f}x)",
                              (ratio - 1) / 0.6) | {"condition": "high_energy"})
        # Model 3 - anomaly episodes (medium/high severity only)
        a = eps[(eps["building_id"] == bid) & eps["severity"].isin(["medium", "high"])]
        sev_strength = {"medium": 0.6, "high": 1.0}
        for etype, cond, min_n in (("elevated_baseload", "nighttime_anomaly", 1), ("spike", "spike_events", 3),
                                   ("level_shift", "level_shift", 1), ("weekend_operation", "weekend_operation", 1)):
            sub = a[a["type"] == etype]
            if len(sub) >= min_n:
                st[cond] = True
                top = sub.sort_values("peak_score", ascending=False).iloc[0]
                ev.append(_ev("Model 3 anomaly", f"{etype} episodes (test period)", int(len(sub)),
                              f"{len(sub)} {etype.replace('_', ' ')} episode(s), {int(sub['flagged_hours'].sum())} flagged hours, "
                              f"{sub['excess_kwh'].clip(lower=0).sum():.0f} kWh above forecast; strongest {top['start']:%Y-%m-%d %H:00} ({top['severity']})",
                              max(sev_strength[s] for s in sub["severity"]), None) | {"condition": cond})
        # Model 4 - performance indicators
        pf = perf[perf["building_id"] == bid]
        for _, r in pf.iterrows():
            m = r["meter_type"]
            if m == "electricity" and r["flag_high_baseload"]:
                st["high_baseload"] = True
                ev.append(_ev("Model 4 performance", "baseload ratio (p5 / mean)", round(r["baseload_ratio"], 2),
                              f"Electricity baseload is {r['baseload_ratio']:.0%} of mean load (peer 75th pct {r['baseload_ratio_peer_p75']:.0%})",
                              (r["baseload_ratio"] / r["baseload_ratio_peer_p75"] - 1) * 2 + 0.4) | {"condition": "high_baseload"})
            if m == "electricity" and r["flag_high_after_hours"]:
                st["high_after_hours"] = True
                ev.append(_ev("Model 4 performance", "night-to-day ratio", round(r["night_to_day_ratio"], 2),
                              f"Weekday night load is {r['night_to_day_ratio']:.0%} of daytime load (peer 75th pct {r['night_to_day_ratio_peer_p75']:.0%})",
                              (r["night_to_day_ratio"] / r["night_to_day_ratio_peer_p75"] - 1) * 2 + 0.4) | {"condition": "high_after_hours"})
            if m == "electricity" and r["flag_weekend_operation"]:
                st["weekend_operation"] = True
                ev.append(_ev("Model 4 performance", "weekend-to-weekday ratio", round(r["weekend_to_weekday_ratio"], 2),
                              f"Weekend daily load is {r['weekend_to_weekday_ratio']:.0%} of weekday load (peer 75th pct {r['weekend_to_weekday_ratio_peer_p75']:.0%})",
                              (r["weekend_to_weekday_ratio"] / r["weekend_to_weekday_ratio_peer_p75"] - 1) * 2 + 0.4) | {"condition": "weekend_operation"})
            if r["flag_weather_sensitive"]:
                for kind, share in (("heating", r["heating_share"]), ("cooling", r["cooling_share"])):
                    if pd.notna(share) and share >= 0.4:
                        st[f"weather_sensitive_{kind}"] = True
                        ev.append(_ev("Model 4 performance", f"{m} {kind} share of normalised use", round(share, 2),
                                      f"{share:.0%} of weather-normalised {m} use is {kind}-driven ({r['model_form']} model, validation CV(RMSE) {r['validation_cvrmse']:.0%})",
                                      share, round(1 - r["validation_cvrmse"], 2)) | {"condition": f"weather_sensitive_{kind}"})
        # capability flags: HVAC assumed present when a thermal meter or heating type is recorded
        st["hvac_available"] = bool(any(b.get(f"has_{m}", False) for m in THERMAL_METERS) or pd.notna(b.get("heatingtype")))
        st["occupancy_control_available"] = None  # not recorded in BDG2 -> action excluded
        states.append(st)
        evidence[bid] = ev
    return pd.DataFrame(states), evidence


def recommend(state: dict, ev: list[dict], top_n: int = 5) -> list[dict]:
    clean = {k: v for k, v in state.items() if not (isinstance(v, float) and np.isnan(v))}
    conditions = get_conditions(clean)
    recs = []
    for it in INTERVENTIONS:
        req = it["requires"]
        if req and clean.get(req) is not True:
            continue
        matched = sorted(conditions.intersection(it["conditions"]))
        if not matched:
            continue
        trig = [e for e in ev if e.get("condition") in matched]
        strength = max((e["strength"] for e in trig), default=0.0)
        confs = [e["confidence"] for e in trig if e.get("confidence") is not None]
        cat = calculate_priority(it)
        prio = round(0.6 * cat + 0.4 * strength, 4)
        recs.append({
            "building_id": state["building_id"], "action_id": it["id"], "action": it["name"], "description": it["description"],
            "matched_conditions": matched,
            "reason": " ".join(CONDITION_EXPLANATIONS[c] for c in matched if c in CONDITION_EXPLANATIONS),
            "evidence": [e["detail"] for e in trig],
            "triggered_by": [{"model": e["model"], "output": e["output"], "value": e["value"]} for e in trig],
            "models": sorted({e["model"] for e in trig}),
            "priority_score": prio, "severity": "high" if prio >= 0.75 else "medium" if prio >= 0.6 else "low",
            "confidence": round(float(np.mean(confs)), 3) if confs else None,
            "catalog_priority": cat, "evidence_strength": round(strength, 3), "score_basis": SCORE_BASIS,
            "requires_capability_check": bool(req),
        })
    recs.sort(key=lambda r: (-r["priority_score"], r["action_id"]))
    for i, r in enumerate(recs[:top_n], 1):
        r["rank"] = i
    return recs[:top_n]


def run(cfg: dict | None = None) -> dict:
    cfg = cfg or load_config()
    out_dir = path("outputs", cfg) / "recommendations"
    rep_dir = path("reports", cfg) / "recommendations"
    out_dir.mkdir(parents=True, exist_ok=True)
    rep_dir.mkdir(parents=True, exist_ok=True)
    states, evidence = build_states(cfg)
    all_recs = []
    for st in states.to_dict(orient="records"):
        all_recs += recommend(st, evidence[st["building_id"]])
    recs = pd.DataFrame(all_recs)
    states.to_parquet(out_dir / "building_state.parquet", index=False)
    pd.DataFrame([{**e, "building_id": b} for b, evs in evidence.items() for e in evs]).to_parquet(out_dir / "evidence.parquet", index=False)
    store = recs.copy()
    for c in ["matched_conditions", "evidence", "models"]:
        store[c] = store[c].apply(json.dumps)
    store["triggered_by"] = store["triggered_by"].apply(json.dumps)
    store.to_parquet(out_dir / "recommendations.parquet", index=False)
    n_models = recs["models"].apply(len)
    summary = {"generated": datetime.now(timezone.utc).isoformat(), "buildings": len(states),
               "buildings_with_recommendations": int(recs["building_id"].nunique()), "recommendations": len(recs),
               "by_action": recs["action"].value_counts().to_dict(), "by_severity": recs["severity"].value_counts().to_dict(),
               "recommendations_citing_each_model": {m: int(recs["models"].apply(lambda ms: m in ms).sum())
                                                     for m in sorted({m for ms in recs["models"] for m in ms})},
               "recommendations_combining_2plus_models": int((n_models >= 2).sum()),
               "buildings_with_evidence_from_n_models": pd.Series({b: len({e["model"].split(" ")[1] for e in ev}) for b, ev in evidence.items()}).value_counts().sort_index().to_dict(),
               "conditions": {c: int(states[c].fillna(False).astype(bool).sum()) for c in
                              ["nighttime_anomaly", "spike_events", "level_shift", "weekend_operation", "high_after_hours", "high_baseload",
                               "weather_sensitive_heating", "weather_sensitive_cooling"] if c in states},
               "inefficient_buildings": int((states.get("efficiency_category") == "inefficient").sum()),
               "high_energy_buildings": int((states["demand_ratio"] > 1.2).sum()) if "demand_ratio" in states else 0,
               "score_basis": "catalogue impact/urgency/feasibility/cost scores are assumptions, not measured savings"}
    (rep_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    return summary


if __name__ == "__main__":
    print(json.dumps(run(), indent=1, default=str))
