"""Unified recommendation engine: combines the outputs of all four models, for every consumption meter.

Inputs (data/outputs/):
  efficiency/efficiency.parquet       Model 1  per building x meter: percentile, band, confidence
  prediction/predictions_h24.parquet  Model 2  electricity day-ahead forecasts (test period)
  prediction_meters/<m>/...h24        Model 2  other meters, when trained (train_meters.py)
  anomaly/episodes.parquet            Model 3  electricity episodes; anomaly_meters/<m>/episodes.parquet for other meters
  performance/performance.parquet     Model 4  change-point fit, KPIs, peer-relative flags (solar excluded: generation)

Assessment window: the last 28 days of the test period (2017-12-04..2017-12-31) for demand comparisons, and the whole
test period (2017-07..12) for anomaly episodes. This is the "as of end-2017" view of the portfolio.

For every building the adapter builds the `building_state` that the ranker accepts (ranker.get_conditions), plus an
evidence list naming the model, the meter, the output and its value. Priority = 0.6 x catalogue priority (assumption)
+ 0.4 x evidence strength (0-1, from the model outputs). Catalogue scores are assumptions, never measured savings.

Energy at stake: each evidence item carries the annualised use above the expected or peer level that it measures (M1
intensity above the peer median x floor area; M2 forecast above the M4 expectation; M3 use above forecast in episodes;
M4 baseload above the peer 75th percentile), in that meter's own unit, with the unit stored beside it: "kWh" for
electricity and solar, "kWh (converted)" for chilled/hot water at the Kaggle-checked sites, "native units" otherwise.
Quantities of different meters are never added or compared: a recommendation keeps one figure per meter (the largest
evidence item of that meter; evidence can overlap, so never summed), ranked only against the same meter's figures.
Ties in priority are broken by the unit-free share of that meter's normalised annual use. Severity uses the kWh
meters only (as before). It is a measured excess, not an estimate of savings.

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
HIGH_SHARE = 0.01  # "high" needs annualised kWh above expected >= 1 % of the meter's normalised annual use (assumption)
TEST_DAYS = 184    # 2017-07-01 .. 2017-12-31


def _plural(n: int, one: str, many: str | None = None) -> str:
    return f"{n} {one if n == 1 else (many or one + 's')}"


def _ordinal(v: float) -> str:
    n = int(round(v))
    suf = "th" if 11 <= n % 100 <= 13 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suf}"


def _pct_pair(a: float, b: float) -> tuple[str, str]:
    """A value and its threshold as percentages, with enough decimals that they never print equal."""
    for d in (0, 1, 2, 3):
        x, y = f"{a:.{d}%}", f"{b:.{d}%}"
        if x != y:
            return x, y
    return f"{a:.3%}", f"{b:.3%}"


KWH_METERS = {"electricity", "solar"}   # stored in kWh at every site


def _ev(model: str, output: str, value, detail: str, strength: float, confidence=None, meter: str | None = None,
        impact_yr: float | None = None, impact_unit: str | None = None) -> dict:
    """One piece of model evidence. impact_yr = annualised use above the expected/peer level that the evidence measures,
    in the meter's own unit impact_unit (None when the evidence has no energy quantity). impact_kwh_yr repeats it only
    where the unit is kWh (electricity/solar, or converted chilled/hot water); it feeds the severity rule, unchanged."""
    ok = impact_yr is not None and np.isfinite(impact_yr)
    v = float(max(impact_yr, 0.0)) if ok else None
    return {"model": model, "output": output, "value": value, "detail": detail, "meter": meter,
            "strength": float(np.clip(strength, 0, 1)), "confidence": confidence,
            "impact_yr": v, "impact_unit": impact_unit if ok else None,
            "impact_kwh_yr": v if ok and impact_unit in ("kWh", "kWh (converted)") else None}


def expected_vs_forecast(perf: pd.DataFrame, preds24: pd.DataFrame, daily: pd.DataFrame, end: pd.Timestamp,
                         meter: str = "electricity") -> pd.DataFrame:
    """Mean daily day-ahead forecast vs Model 4 weather-normalised expectation over the window (one meter)."""
    start = end - pd.Timedelta(days=WINDOW_DAYS)
    p = preds24[(preds24["timestamp"] >= start) & (preds24["timestamp"] < end)].copy()
    p["date"] = p["timestamp"].dt.normalize()
    fc = p.groupby(["building_id", "date"], observed=True).agg(forecast=("xgboost", "sum"), actual=("actual", "sum"), hours=("xgboost", "size"))
    fc = fc[fc["hours"] >= 20].reset_index()
    fc["building_id"] = fc["building_id"].astype(str)
    el = perf[(perf["meter_type"] == meter) & perf["model_reliable"]].set_index("building_id")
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


def _per_meter_inputs(cfg: dict) -> tuple[dict, dict]:
    """Model 2 day-ahead test predictions and Model 3 test episodes per meter (electricity = Phase 1 outputs; other
    meters when their per-meter outputs exist)."""
    out = path("outputs", cfg)
    preds, eps = {}, {}
    for m in cfg["consumption_meters"]:
        pf = out / "prediction" / "predictions_h24.parquet" if m == "electricity" else out / "prediction_meters" / m / "predictions_h24.parquet"
        if pf.exists():
            p = pd.read_parquet(pf, columns=["building_id", "timestamp", "split", "actual", "xgboost"])
            preds[m] = p[p["split"] == "test"]
        ef = out / "anomaly" / "episodes.parquet" if m == "electricity" else out / "anomaly_meters" / m / "episodes.parquet"
        if ef.exists():
            e = pd.read_parquet(ef)
            e["building_id"] = e["building_id"].astype(str)
            eps[m] = e[e["split"] == "test"]
    return preds, eps


# M4 flags whose peer 75th percentile is 0 (any non-zero value is "above" it): not usable as evidence, counted here
SKIPPED_ZERO_PEER: dict[str, int] = {}


def _peer_ok(p75, meter: str, cond: str) -> bool:
    if pd.notna(p75) and float(p75) > 0:
        return True
    key = f"{meter}:{cond}"
    SKIPPED_ZERO_PEER[key] = SKIPPED_ZERO_PEER.get(key, 0) + 1
    return False


def build_states(cfg: dict) -> tuple[pd.DataFrame, dict[str, list[dict]]]:
    from src.green_building.models.prediction.train_meters import kwh_sites
    out = path("outputs", cfg)
    unified = path("unified", cfg)
    sp = splits(cfg)
    eff = pd.read_parquet(out / "efficiency" / "efficiency.parquet")
    perf = pd.read_parquet(out / "performance" / "performance.parquet")
    if "indicative_only" in perf:
        perf = perf[~perf["indicative_only"].fillna(False).astype(bool)]  # solar generation: never a recommendation
    daily = pd.read_parquet(unified / "building_daily.parquet", columns=["building_id", "date", "temp_mean_c"])
    buildings = pd.read_parquet(unified / "buildings.parquet").set_index("building_id")
    preds, eps_by_meter = _per_meter_inputs(cfg)
    demand = {m: expected_vs_forecast(perf, p, daily, sp["test"].end, m) for m, p in preds.items()}
    demand = {m: d.set_index("building_id") for m, d in demand.items() if len(d)}
    ksites = {m: kwh_sites(m) for m in cfg["consumption_meters"]}
    annual = perf.set_index(["building_id", "meter_type"])["normalized_annual"]

    def kwh(m: str, site: str) -> bool:
        s = ksites.get(m)
        return s is None or site in s

    def unit(m: str, site: str) -> str:
        """The unit the meter's values are stored in at this site (never plain "kWh" unless the meter is kWh)."""
        if m in KWH_METERS:
            return "kWh"
        return "kWh (converted)" if kwh(m, site) else "native units"

    eff_by_b = {b: g for b, g in eff.groupby("building_id")}
    perf_by_b = {b: g for b, g in perf.groupby("building_id")}
    eps_by_b = {m: {b: g for b, g in e.groupby("building_id")} for m, e in eps_by_meter.items()}
    sev_strength = {"medium": 0.6, "high": 1.0}
    states, evidence = [], {}
    for bid, b in buildings.iterrows():
        site = b["site_id"]
        st: dict = {"building_id": bid}
        ev: list[dict] = []
        # Model 1 - efficiency (consumption meters in the inefficient band; "check_data"/"uncertain"/"indicative" excluded)
        e = eff_by_b.get(bid)
        if e is not None:
            e = e[e["efficiency_band"] == "inefficient"]
            for _, r in e.iterrows():
                st["efficiency_category"] = "inefficient"
                m = r["meter_type"]
                imp = (r["intensity_per_sqm_yr"] - r["peer_median_intensity"]) * b["sqm"]
                u = unit(m, site)
                ev.append(_ev("Model 1 efficiency", f"{m} efficiency percentile", round(r["efficiency_percentile"], 1),
                              f"{m} intensity {r['intensity_per_sqm_yr']:.1f} {u}/m²/yr is in the "
                              f"{_ordinal(r['efficiency_percentile'])} efficiency percentile of {r['peer_n']} peers ({r['peer_group']}); "
                              f"{r['intensity_vs_peer_median']:.2f}× the peer median",
                              1 - r["efficiency_percentile"] / 100, r["confidence"], m, imp, u) | {"condition": "inefficient_building"})
        # Model 2 + Model 4 - forecast demand vs weather-normalised expectation, per meter
        for m, dm in demand.items():
            if bid not in dm.index:
                continue
            d = dm.loc[bid]
            exp_d = max(d["expected_daily_kwh"], 1e-6)
            ratio = d["forecast_daily_kwh"] / exp_d
            if m == "electricity":  # the ranker's predicted/expected inputs keep their electricity meaning
                st["predicted_energy_kwh"], st["expected_energy_kwh"], st["demand_ratio"] = d["forecast_daily_kwh"], exp_d, ratio
            if ratio > 1.2:
                st["high_energy_any"] = True
                u = unit(m, site)
                ev.append(_ev("Model 2 prediction + Model 4 performance", f"{m} day-ahead forecast / weather-normalised expectation", round(ratio, 2),
                              f"{m}: day-ahead forecasts average {d['forecast_daily_kwh']:.0f} {u}/day over the last {WINDOW_DAYS} days vs "
                              f"{d['expected_daily_kwh']:.0f} {u}/day expected for the observed weather ({ratio:.2f}×)",
                              (ratio - 1) / 0.6, None, m, (d["forecast_daily_kwh"] - exp_d) * 365, u) | {"condition": "high_energy"})
        # Model 3 - anomaly episodes (medium/high severity), per meter
        for m, by_b in eps_by_b.items():
            a = by_b.get(bid)
            if a is None:
                continue
            a = a[a["severity"].isin(["medium", "high"])]
            u = unit(m, site)
            for etype, cond, min_n in (("elevated_baseload", "nighttime_anomaly", 1), ("spike", "spike_events", 3),
                                       ("level_shift", "level_shift", 1), ("weekend_operation", "weekend_operation", 1)):
                sub = a[a["type"] == etype]
                if len(sub) >= min_n:
                    st[cond] = True
                    top = sub.sort_values("peak_score", ascending=False).iloc[0]
                    excess = float(sub["excess_kwh"].clip(lower=0).sum())
                    ev.append(_ev("Model 3 anomaly", f"{m} {etype} episodes (test period)", int(len(sub)),
                                  f"{m}: {_plural(len(sub), etype.replace('_', ' ') + ' episode')}, "
                                  f"{_plural(int(sub['flagged_hours'].sum()), 'flagged hour')}, {excess:.0f} {u} above forecast; "
                                  f"strongest {top['start']:%Y-%m-%d %H:00} ({top['severity']})",
                                  max(sev_strength[s] for s in sub["severity"]), None, m,
                                  excess * 365 / TEST_DAYS, u) | {"condition": cond})
        # Model 4 - performance indicators for every consumption meter (flags are strictly above the peer 75th percentile)
        pf = perf_by_b.get(bid)
        for _, r in (pf.iterrows() if pf is not None else []):
            m = r["meter_type"]
            if r["flag_high_baseload"] and _peer_ok(r["baseload_ratio_peer_p75"], m, "high_baseload"):
                st["high_baseload"] = True
                v, t = _pct_pair(r["baseload_ratio"], r["baseload_ratio_peer_p75"])
                imp = (r["baseload_ratio"] - r["baseload_ratio_peer_p75"]) * r["mean_hourly"] * 8760
                ev.append(_ev("Model 4 performance", f"{m} baseload ratio (p5 / mean)", round(r["baseload_ratio"], 3),
                              f"{m}: baseload is {v} of mean load (peer 75th percentile {t})",
                              (r["baseload_ratio"] / r["baseload_ratio_peer_p75"] - 1) * 2 + 0.4, None, m, imp,
                              unit(m, site)) | {"condition": "high_baseload"})
            if r["flag_high_after_hours"] and _peer_ok(r["night_to_day_ratio_peer_p75"], m, "high_after_hours"):
                st["high_after_hours"] = True
                v, t = _pct_pair(r["night_to_day_ratio"], r["night_to_day_ratio_peer_p75"])
                ev.append(_ev("Model 4 performance", f"{m} night-to-day ratio", round(r["night_to_day_ratio"], 3),
                              f"{m}: weekday night load is {v} of daytime load (peer 75th percentile {t})",
                              (r["night_to_day_ratio"] / r["night_to_day_ratio_peer_p75"] - 1) * 2 + 0.4, None, m) | {"condition": "high_after_hours"})
            if r["flag_weekend_operation"] and _peer_ok(r["weekend_to_weekday_ratio_peer_p75"], m, "weekend_operation"):
                st["weekend_operation"] = True
                ratio, p75 = r["weekend_to_weekday_ratio"], r["weekend_to_weekday_ratio_peer_p75"]
                v, t = _pct_pair(ratio, p75)
                st.setdefault("weekend_ratios", []).append((m, float(ratio), float(p75)))
                ev.append(_ev("Model 4 performance", f"{m} weekend-to-weekday ratio", round(ratio, 3),
                              f"{m}: weekend daily use is {v} of weekday use{' (higher than on weekdays)' if ratio > 1 else ''} "
                              f"(peer 75th percentile {t})",
                              (ratio / p75 - 1) * 2 + 0.4, None, m) | {"condition": "weekend_operation"})
            if r["flag_weather_sensitive"]:
                for kind, share in (("heating", r["heating_share"]), ("cooling", r["cooling_share"])):
                    if pd.notna(share) and share >= 0.4:
                        st[f"weather_sensitive_{kind}"] = True
                        ev.append(_ev("Model 4 performance", f"{m} {kind} share of normalised use", round(share, 2),
                                      f"{share:.0%} of weather-normalised {m} use is {kind}-driven ({r['model_form']} model, "
                                      f"validation CV(RMSE) {r['validation_cvrmse']:.0%})",
                                      share, round(1 - r["validation_cvrmse"], 2), m) | {"condition": f"weather_sensitive_{kind}"})
        # normalised annual use per kWh-confirmed meter, to weigh severity by energy impact
        st["annual_kwh"] = {m: float(annual[(bid, m)]) for m in cfg["consumption_meters"]
                            if (bid, m) in annual.index and kwh(m, site) and pd.notna(annual[(bid, m)])}
        # the same per meter in its own unit (every meter): only for the unit-free share that breaks ties
        st["annual_use"] = {m: float(annual[(bid, m)]) for m in cfg["consumption_meters"]
                            if (bid, m) in annual.index and pd.notna(annual[(bid, m)])}
        # capability flags: HVAC assumed present when a thermal meter or heating type is recorded
        st["hvac_available"] = bool(any(b.get(f"has_{m}", False) for m in THERMAL_METERS) or pd.notna(b.get("heatingtype")))
        st["occupancy_control_available"] = None  # not recorded in BDG2 -> action excluded
        states.append(st)
        evidence[bid] = ev
    return pd.DataFrame(states), evidence


METER_LABEL = {"electricity": "electricity", "chilledwater": "chilled water", "steam": "steam", "hotwater": "hot water",
               "gas": "gas", "water": "water", "irrigation": "irrigation", "solar": "solar"}
# {M} = the meter(s) whose evidence matched the condition, strongest first
METER_REASONS = {
    "nighttime_anomaly": "{M} shows unusual night-time consumption (elevated-baseload episodes, Model 3) that warrants investigation.",
    "high_energy": "{M} day-ahead forecast is more than 20% above the weather-normalised expectation.",
    "inefficient_building": "{M} use per m² is in the inefficient band against its peers.",
    "spike_events": "{M} has repeated short consumption spikes.",
    "level_shift": "{M} consumption shifted to a sustained higher level.",
    "high_after_hours": "{M} night-time load is high relative to daytime use and to peers.",
    "high_baseload": "{M} always-on baseload is high relative to average load and to peers.",
    "weather_sensitive_heating": "{M} use rises strongly as outdoor temperature falls.",
    "weather_sensitive_cooling": "{M} use rises strongly as outdoor temperature rises.",
}
METER_REASONS_PLURAL = {  # more than one meter: verb agreement
    "nighttime_anomaly": "{M} show unusual night-time consumption (elevated-baseload episodes, Model 3) that warrants investigation.",
    "high_energy": "{M} day-ahead forecasts are more than 20% above their weather-normalised expectations.",
    "spike_events": "{M} have repeated short consumption spikes.",
    "high_after_hours": "{M} night-time loads are high relative to daytime use and to peers.",
    "high_baseload": "{M} always-on baseloads are high relative to average load and to peers.",
}


def _meters_phrase(meters: list[str]) -> str:
    names = [METER_LABEL.get(m, m) for m in meters]
    s = names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}"
    return s[0].upper() + s[1:]


def _condition_reason(c: str, trig: list[dict], state: dict) -> str | None:
    """One sentence per matched condition that names the meter(s) its evidence comes from."""
    if c == "weekend_operation":
        return _weekend_reason(state, trig)
    ev = sorted((e for e in trig if e.get("condition") == c and e.get("meter")), key=lambda e: -e["strength"])
    meters = list(dict.fromkeys(e["meter"] for e in ev))
    if meters and c in METER_REASONS:
        t = METER_REASONS_PLURAL.get(c, METER_REASONS[c]) if len(meters) > 1 else METER_REASONS[c]
        return t.format(M=_meters_phrase(meters))
    return CONDITION_EXPLANATIONS.get(c)


def _weekend_reason(state: dict, trig: list[dict]) -> str:
    """The weekend explanation from the measured ratio (not a fixed sentence)."""
    ratios = state.get("weekend_ratios") or []
    if ratios:
        m, r, p75 = max(ratios, key=lambda x: x[1] / x[2])
        v, t = _pct_pair(r, p75)
        more = next((x for x in (f"{r - 1:.{d}%}" for d in (0, 1, 2)) if x.strip("0.%")), f"{r - 1:.3%}")  # never "0% higher"
        rel = f"{more} higher than on weekdays" if r > 1 else f"{v} of weekday use"
        return f"Weekend {METER_LABEL.get(m, m)} use is {rel}, above the peer 75th percentile ({t} of weekday use)."
    wk = list(dict.fromkeys(e["meter"] for e in trig if e.get("condition") == "weekend_operation" and e.get("meter")))
    if wk:
        return f"Anomalous weekend {' and '.join(METER_LABEL.get(m, m) for m in wk)} operation was detected (Model 3)."
    if any(e.get("condition") == "weekend_operation" for e in trig):
        return "Anomalous weekend operation was detected (Model 3)."
    return CONDITION_EXPLANATIONS["weekend_operation"]


def _severity(prio: float, annual: dict, trig: list[dict]) -> str:
    """Priority bands weighted by energy impact: "high" needs some evidence whose annualised kWh above expected reaches
    HIGH_SHARE of that meter's normalised annual use. Without any kWh quantity (unconfirmed units, or evidence such as
    ratios without an energy amount) the priority bands apply unchanged."""
    base = "high" if prio >= 0.75 else "medium" if prio >= 0.6 else "low"
    if base != "high":
        return base
    shares = [e["impact_kwh_yr"] / annual[e["meter"]] for e in trig
              if e.get("impact_kwh_yr") is not None and annual.get(e.get("meter"), 0) > 0]
    if not shares:
        return base
    return "high" if max(shares) >= HIGH_SHARE else "medium"


def _merge_hvac_weekend(recs: list[dict]) -> list[dict]:
    """'Align weekend operating schedules' is folded into 'Optimize HVAC schedules' when all of its evidence is also
    HVAC evidence (the same model outputs): one action instead of two built from the same numbers."""
    by = {r["action_id"]: r for r in recs}
    h, w = by.get("hvac_schedule"), by.get("weekend_schedule")
    if not h or not w or not set(w["evidence"]) <= set(h["evidence"]):
        return recs
    h["action"] = "Optimize HVAC schedules, including weekends"
    h["description"] = f"{h['description']} {w['description']}"
    h["merged_actions"] = ["weekend_schedule"]
    return [r for r in recs if r is not w]


def energy_by_meter(trig: list[dict], annual_use: dict) -> list[dict]:
    """One figure per meter: the largest evidence quantity of that meter, in that meter's unit, with its share of the
    meter's normalised annual use. Different meters are never added or compared."""
    out: dict = {}
    for e in trig:
        m, v = e.get("meter"), e.get("impact_yr")
        if m is None or v is None:
            continue
        if m not in out or v > out[m]["value"]:
            a = annual_use.get(m)
            out[m] = {"meter": m, "value": round(v, 1), "unit": e["impact_unit"],
                      "share_of_meter_use": round(v / a, 4) if a and a > 0 else None}
    return sorted(out.values(), key=lambda x: (x["meter"] != "electricity", x["meter"]))


def recommend(state: dict, ev: list[dict], top_n: int = 5) -> list[dict]:
    clean = {k: v for k, v in state.items() if not (isinstance(v, float) and np.isnan(v))}
    rank_state = {k: v for k, v in clean.items() if k not in ("annual_kwh", "annual_use", "weekend_ratios", "high_energy_any")}
    conditions = get_conditions(rank_state)
    if clean.get("high_energy_any") is True:
        conditions.add("high_energy")  # any meter's day-ahead forecast > 1.2 x its weather-normalised expectation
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
        per_meter = energy_by_meter(trig, clean.get("annual_use") or {})
        kwh_fig = next((x["value"] for x in per_meter if x["meter"] == "electricity"), None)
        share = max((x["share_of_meter_use"] for x in per_meter if x["share_of_meter_use"] is not None), default=None)
        cat = calculate_priority(it)
        prio = round(0.6 * cat + 0.4 * strength, 4)
        reason = " ".join(x for x in (_condition_reason(c, trig, clean) for c in matched) if x)
        recs.append({
            "building_id": state["building_id"], "action_id": it["id"], "action": it["name"], "description": it["description"],
            "matched_conditions": matched, "reason": reason,
            "evidence": [e["detail"] for e in trig],
            "triggered_by": [{"model": e["model"], "output": e["output"], "value": e["value"], "meter": e.get("meter")} for e in trig],
            "models": sorted({e["model"] for e in trig}),
            "priority_score": prio, "severity": _severity(prio, clean.get("annual_kwh") or {}, trig),
            "energy_by_meter": per_meter, "energy_share_of_meter_use": share,
            "energy_impact_kwh_yr": kwh_fig,   # the electricity figure only (kWh); every meter's is in energy_by_meter
            "evidence_count": len(trig),
            "confidence": round(float(np.mean(confs)), 3) if confs else None,
            "catalog_priority": cat, "evidence_strength": round(strength, 3), "score_basis": SCORE_BASIS,
            "requires_capability_check": bool(req), "merged_actions": None,
        })
    recs = _merge_hvac_weekend(recs)
    recs.sort(key=lambda r: (-r["priority_score"], -(r["energy_share_of_meter_use"] or 0.0), -r["evidence_count"], r["action_id"]))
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
    # rank within each meter by that meter's figure, portfolio-wide (1 = most energy at stake on that meter)
    flat = pd.DataFrame([{"i": i, "meter": x["meter"], "value": x["value"]}
                         for i, xs in recs["energy_by_meter"].items() for x in xs], columns=["i", "meter", "value"])
    rk = {}
    if len(flat):
        flat["rk"] = flat.groupby("meter")["value"].rank(method="min", ascending=False).astype(int)
        rk = {(r.i, r.meter): int(r.rk) for r in flat.itertuples()}
    recs["energy_by_meter"] = [[{**x, "rank_in_meter": rk[(i, x["meter"])]} for x in xs] for i, xs in recs["energy_by_meter"].items()]
    flat_u = pd.DataFrame([x for xs in recs["energy_by_meter"] for x in xs], columns=["meter", "unit"])
    states.drop(columns=[c for c in ("annual_kwh", "annual_use", "weekend_ratios") if c in states]).to_parquet(out_dir / "building_state.parquet", index=False)
    pd.DataFrame([{**e, "building_id": b} for b, evs in evidence.items() for e in evs]).to_parquet(out_dir / "evidence.parquet", index=False)
    store = recs.copy()
    for c in ["matched_conditions", "evidence", "models", "triggered_by", "energy_by_meter"]:
        store[c] = store[c].apply(json.dumps)
    store["merged_actions"] = store["merged_actions"].apply(lambda v: json.dumps(v) if isinstance(v, list) else None)
    store.to_parquet(out_dir / "recommendations.parquet", index=False)
    n_models = recs["models"].apply(len)
    ev_meters = pd.Series([e.get("meter") for ev in evidence.values() for e in ev], dtype=object)
    summary = {"generated": datetime.now(timezone.utc).isoformat(), "buildings": len(states),
               "buildings_with_recommendations": int(recs["building_id"].nunique()), "recommendations": len(recs),
               "by_action": recs["action"].value_counts().to_dict(), "by_severity": recs["severity"].value_counts().to_dict(),
               "recommendations_citing_each_model": {m: int(recs["models"].apply(lambda ms: m in ms).sum())
                                                     for m in sorted({m for ms in recs["models"] for m in ms})},
               "recommendations_combining_2plus_models": int((n_models >= 2).sum()),
               "buildings_with_evidence_from_n_models": pd.Series({b: len({e["model"].split(" ")[1] for e in ev}) for b, ev in evidence.items()}).value_counts().sort_index().to_dict(),
               "evidence_items_by_meter": ev_meters.value_counts().to_dict(),
               "conditions": {c: int(states[c].fillna(False).astype(bool).sum()) for c in
                              ["nighttime_anomaly", "spike_events", "level_shift", "weekend_operation", "high_after_hours", "high_baseload",
                               "weather_sensitive_heating", "weather_sensitive_cooling"] if c in states},
               "inefficient_buildings": int((states.get("efficiency_category") == "inefficient").sum()),
               "high_energy_buildings": int(states["high_energy_any"].fillna(False).astype(bool).sum()) if "high_energy_any" in states else 0,
               "merged_hvac_weekend": int(recs["merged_actions"].notna().sum()),
               "with_energy_impact": int(recs["energy_impact_kwh_yr"].notna().sum()),   # the electricity (kWh) figure
               "energy_at_stake_by_meter": {m: {"recommendations": int(len(g)), "units": sorted(g["unit"].unique())}
                                            for m, g in flat_u.groupby("meter")},
               "severity_rule": f"priority >= 0.75 is high only if some evidence's annualised kWh above expected is >= {HIGH_SHARE:.0%} "
                                "of that meter's normalised annual use (kWh-confirmed meters); otherwise medium. Without a kWh "
                                "quantity the priority bands apply (>= 0.75 high, >= 0.6 medium).",
               "ranking": "priority, then the largest energy at stake as a share of that meter's own normalised annual use "
                          "(unit-free), then number of evidence items. Energy figures are per meter, in that meter's unit, "
                          "ranked only within the same meter (rank_in_meter); never added or compared across meters",
               "m4_flags_skipped_zero_peer_p75": dict(sorted(SKIPPED_ZERO_PEER.items())),
               "score_basis": "catalogue impact/urgency/feasibility/cost scores are assumptions, not measured savings"}
    with open((rep_dir / "summary.json"), "w", encoding="utf-8", newline="\n") as fh:  # LF on Windows too
        fh.write(json.dumps(summary, indent=2, default=str))
    return summary


if __name__ == "__main__":
    print(json.dumps(run(), indent=1, default=str))
