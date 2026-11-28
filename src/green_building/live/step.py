"""One live step of the Prediction tab (Model 2): the next N hours of a 2017 replay, with simulated drift on a copy.

Stateless: everything is recomputed from (building, meter, sim_time, hours, drift) on every call. For the hours
[sim_time, sim_time + hours) it returns the real readings, the drifted readings and Model 2's t+1 h forecast made from
the drifted history. It also returns a plain-language reading of the latest hour (forecast, likely range, reasons from
XGBoost's per-feature contributions, accuracy vs simply repeating the last hour, suggested actions from the
recommendation engine) and the drift verdict.

The verdict uses the calibrated Phase 3 detectors unchanged (monitoring/live.check_week, rule A thresholds) on the
168 hours ending at four checkpoints (now, 24, 48 and 72 hours ago), so it can say how long a problem has lasted.
Urgency levels (docs/DRIFT.md "Live verdict"):
  Critical  the meter itself is failing now (stuck, zeros, missing run or dead week), or forecast error >= 3x its threshold
  High      the forecast-error alert has fired at all four checkpoints (72 h), or error >= 2x its threshold
  Medium    the forecast-error alert fires now (error ratio >= the building's calibrated threshold)
  Watch     inputs or behaviour changed (weather, level, schedule alerts) but forecasts are still within normal
  OK        no alert
"""
from __future__ import annotations

from functools import lru_cache
from typing import Any, Optional

import numpy as np
import pandas as pd

from src.green_building.live import data as D
from src.green_building.live import factors as F
from src.green_building.models.prediction import train as m2
from src.green_building.serving import inference as inf
from src.green_building.serving import registry

MAX_HOURS = 168
HIST_H = 192                   # 168 h for the scale/lags + 24 h for the rolling features
CHECK_H = 168                  # the calibrated detectors work on one week
CHECKPOINTS = (72, 48, 24, 0)  # hours before the latest hour
RANGE_DAYS = 28
URGENCY = ["OK", "Watch", "Medium", "High", "Critical"]
DQ_CHECKS = {"stuck_value", "zero_run", "missing_run", "dead_meter"}
FIRST_LIVE = pd.Timestamp("2016-01-15")


class StepError(Exception):
    def __init__(self, status: int, msg: str):
        super().__init__(msg)
        self.status = status


def _f(x, d: int = 4) -> Optional[float]:
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return round(x, d) if np.isfinite(x) else None


# ------------------------------------------------------------------ inputs
@lru_cache(maxsize=1)
def _buildings() -> pd.DataFrame:
    return inf.buildings_table().set_index("building_id")


def meta(building_id: str) -> dict:
    b = _buildings()
    if building_id not in b.index:
        raise StepError(404, f"unknown building {building_id!r}")
    r = b.loc[building_id]
    return {"building_id": building_id, "site_id": str(r["site_id"]), "usage": str(r.get("primaryspaceusage") or "")}


def m4_card(building_id: str, meter: str) -> Optional[dict]:
    """The stored Model 4 card (None when there is none: weather factors then change the weather only)."""
    from src.green_building.live.models import m4_card as card
    return card(building_id, meter)


def parse_drift(spec: Optional[dict], default_onset: pd.Timestamp) -> F.Drift:
    spec = spec or {}
    fs = [F.Factor(x["key"], x.get("intensity"), pd.Timestamp(x["onset"]) if x.get("onset") else None,
                   int(x.get("ramp_hours") or 0), x.get("mode")).checked(default_onset) for x in spec.get("factors", [])]
    return F.Drift(fs, int(spec.get("seed") or F.SEED))


# ------------------------------------------------------------------ Model 2 on a window
def forecasts(building_id: str, meter: str, y: pd.Series, w: pd.DataFrame, others: dict, end: pd.Timestamp,
              t_from: pd.Timestamp) -> tuple[m2.Design, np.ndarray, np.ndarray]:
    """(design, eligible time indices, t+1 h forecasts) for hours in [t_from, end]."""
    d = inf.design(building_id, 1, y, w, end, meter, others)
    mask = np.asarray(d.index >= t_from)
    ok = m2.eligible(d, mask)[:, 0]
    ti = np.flatnonzero(ok)
    pred = m2.predict_kwh(inf._xgb(1, meter), d, ti, np.zeros(len(ti), dtype=int)) if len(ti) else np.array([])
    return d, ti, pred


def contributions(d: m2.Design, tis: np.ndarray, meter: str, model=None) -> list[tuple[float, list[dict]]]:
    """Per row: XGBoost pred_contribs (best iteration) x scale, grouped into plain-language reasons (kWh; base + reasons
    = the forecast before clipping at 0). model = the production model unless a retrained candidate is given."""
    import xgboost as xgb
    model = model if model is not None else inf._xgb(1, meter)
    x = d.rows(tis, np.zeros(len(tis), dtype=int))
    best = getattr(model, "best_iteration", None)
    c = model.get_booster().predict(xgb.DMatrix(x), pred_contribs=True,
                                    iteration_range=(0, best + 1) if best is not None else (0, 0)) * d.scale[tis, 0][:, None]
    names = [reason_group(n) for n in d.feature_names]
    out = []
    for row in c:
        g: dict[str, float] = {}
        for n, v in zip(names, row[:-1]):
            g[n] = g.get(n, 0.0) + float(v)
        out.append((float(row[-1]), sorted(({"reason": k, "kwh": v} for k, v in g.items()), key=lambda r: -abs(r["kwh"]))))
    return out


def reason_group(name: str) -> str:
    if name == "lag_1h" or name in ("lag_2h", "lag_3h"):
        return "use in the last few hours"
    if name == "lag_24h":
        return "use at this hour yesterday"
    if name == "lag_168h":
        return "use at this hour last week"
    if name.startswith("roll_"):
        return "use over the last 24 hours"
    if name == "log_scale":
        return "the building's usual level this week"
    if name in ("airTemperature", "temp_roll_mean_24h"):
        return "outdoor temperature"
    if name == "dewTemperature":
        return "humidity"
    if name in ("cloudCoverage", "windSpeed", "seaLvlPressure", "windDirection") or name.startswith("precip"):
        return "other weather (cloud, wind, rain, pressure)"
    if name in m2.CALENDAR:
        return "time of day and day of week"
    if name in m2.STATIC:
        return "what kind of building it is"
    if name.startswith("x_"):
        return "the building's other meters"
    return name


# ------------------------------------------------------------------ recommendations tied to the reasons
@lru_cache(maxsize=1)
def _recs() -> pd.DataFrame:
    from src.green_building.config import load_config, path
    from src.green_building import remote_data as rd
    p = path("outputs", load_config()) / "recommendations" / "recommendations.parquet"
    src = p if p.exists() else rd.local_file(p)
    return pd.read_parquet(src, columns=["building_id", "action_id", "action", "description", "reason", "priority_score",
                                         "severity", "energy_by_meter", "models", "triggered_by"])


def meter_energy(energy_by_meter, meter: str) -> dict:
    """This meter's own energy-at-stake figure and unit from a stored recommendation (never another meter's)."""
    import json
    xs = json.loads(energy_by_meter) if isinstance(energy_by_meter, str) else (energy_by_meter or [])
    x = next((x for x in xs if x.get("meter") == meter), None)
    return {"energy_at_stake_yr": _f(x["value"], 0) if x else None, "energy_unit": x["unit"] if x else None,
            "energy_rank_in_meter": x.get("rank_in_meter") if x else None}


DRIVER_ACTIONS = {   # which catalogue actions fit which reason (action_id substrings), most relevant first
    "outdoor temperature": ["hvac", "setpoint", "precool", "economizer", "chiller", "heating", "cooling"],
    "time of day and day of week": ["schedule", "weekend", "night", "occupancy"],
    "use in the last few hours": ["equipment", "baseload", "night", "schedule"],
}


def suggestions(building_id: str, meter: str, reasons: list[dict], verdict: dict) -> list[dict]:
    try:
        r = _recs()
    except Exception:
        return []
    r = r[r["building_id"] == building_id]
    if r.empty:
        return []
    keys = [k for x in reasons[:3] for k in DRIVER_ACTIONS.get(x["reason"], [])]
    if verdict["urgency"] in ("High", "Critical", "Medium"):
        keys = ["equipment", "meter", "sensor"] + keys
    def score(aid: str) -> int:
        for i, k in enumerate(keys):
            if k in aid:
                return i
        return len(keys)
    r = r.assign(_k=r["action_id"].map(score)).sort_values(["_k", "priority_score"], ascending=[True, False]).head(3)
    return [{"action": a.action, "why": a.reason, "severity": a.severity,
             **meter_energy(a.energy_by_meter, meter),
             "tied_to": next((x["reason"] for x in reasons[:3] if any(k in a.action_id for k in DRIVER_ACTIONS.get(x["reason"], []))), None)}
            for a in r.itertuples()]


# ------------------------------------------------------------------ detection + verdict
def detect(building_id: str, meter: str, site_id: str, idx: pd.DatetimeIndex, y: np.ndarray, w: pd.DataFrame,
           fc: np.ndarray, latest: pd.Timestamp) -> dict:
    from src.green_building.monitoring import live as ML
    points = []
    for back in CHECKPOINTS:
        end = latest - pd.Timedelta(hours=back)
        start = end - pd.Timedelta(hours=CHECK_H - 1)
        sel = (idx >= start) & (idx <= end)
        if sel.sum() != CHECK_H:
            continue
        try:
            r = ML.check_week(building_id, meter, site_id, start, y[sel], w.loc[sel, [c for c in w.columns if c in ML.c.WEATHER_FEATURES]],
                              fc[sel])
        except ML.LiveError as exc:
            return {"available": False, "reason": str(exc), "checkpoints": []}
        points.append({"end": end, "scores": r["scores"], "alerts": r["alerts"]})
    if not points:
        return {"available": False, "reason": "not enough hours yet: the checks need one full week of data", "checkpoints": []}
    return {"available": True, "checkpoints": points}


def verdict(det: dict, normal_nmae: Optional[float], now_nmae: Optional[float], temp_shift: Optional[float]) -> dict:
    if not det.get("available"):
        return {"urgency": "OK", "level": 0, "headline": "Not enough data yet to judge drift.", "details": [det.get("reason", "")],
                "error_ratio": None, "error_threshold": None, "retrain_offered": False}
    cur = det["checkpoints"][-1]
    s, alerts = cur["scores"], cur["alerts"]
    checks = {a["check"] for a in alerts}
    er, thr = s.get("error_ratio"), s.get("error_threshold")
    err_now = "error" in checks
    err_hist = [("error" in {a["check"] for a in p["alerts"]}) for p in det["checkpoints"]]
    lasting = len(err_hist) == len(CHECKPOINTS) and all(err_hist)
    dq = checks & DQ_CHECKS
    level = 0
    if dq or (er is not None and thr and er >= 3 * thr):
        level = 4
    elif lasting or (er is not None and thr and er >= 2 * thr):
        level = 3
    elif err_now:
        level = 2
    elif alerts:
        level = 1
    causes = []
    for a in alerts:
        k = a["check"]
        if k == "site_weather":
            if a.get("feature") == "airTemperature" and temp_shift is not None:
                causes.append(f"outdoor temperatures {abs(temp_shift):.1f} °C {'above' if temp_shift > 0 else 'below'} the same weeks of 2016, which the model learned from")
            else:
                causes.append(f"site weather ({a.get('feature')}) unlike the same weeks of 2016")
        elif k == "level":
            causes.append(f"weekly use {s['level_ratio']:.2f}x the same weeks of 2016" if s.get("level_ratio") else "weekly use unlike 2016")
        elif k == "schedule":
            causes.append("the weekend-to-weekday pattern has changed")
        elif k in DQ_CHECKS:
            causes.append({"stuck_value": f"the meter has repeated the same value for {s['stuck_hours']} hours",
                           "zero_run": f"the meter has read 0 for {s['zero_run_hours']} hours",
                           "missing_run": f"no readings for {s['missing_run_hours']} hours",
                           "dead_meter": "the meter has been dead for most of the week"}[k])
    causes = list(dict.fromkeys(causes))
    pct = lambda v: f"{100 * v:.0f}%"  # noqa: E731
    acc = None
    if now_nmae is not None and normal_nmae:
        acc = f"forecasts are off by {pct(now_nmae)} of normal use over the last week vs {pct(normal_nmae)} normally ({now_nmae / normal_nmae:.1f}x)"
    if level == 0:
        head = "OK: inputs look normal and forecasts are as accurate as usual."
    elif level == 1:
        head = "Watch: inputs changed but the model is coping" + (f"; {acc}." if acc else ".")
    elif level == 4 and dq:
        head = "Critical: the meter itself looks faulty, so forecasts and checks on it cannot be trusted. Fix the meter first."
    else:
        word = {2: "Medium: forecasts are getting worse", 3: "High: performance is deteriorating", 4: "Critical: forecasts are far off"}[level]
        head = f"{word}" + (f": {acc}" if acc else "") + "."
    if level >= 2 and not (level == 4 and dq):
        head += " Retraining is recommended." if level >= 3 else " Retraining may be needed if it lasts."
    hours_bad = sum(err_hist) * 24 if err_now else 0
    gauges = []
    def g(key, label, value, thr, unit, explain):
        if value is not None and thr is not None:
            gauges.append({"key": key, "label": label, "value": value, "threshold": thr, "unit": unit,
                           "share_of_threshold": _f(value / thr, 3) if thr else None, "explain": explain})
    g("error", "Forecast error vs normal", er, thr, "x normal",
      "How much bigger this week's forecast misses are than this building's usual misses; the alert line is calibrated per building.")
    if s.get("level_ratio") is not None and s.get("level_threshold_ratio"):
        lr = s["level_ratio"]
        g("level", "Weekly use vs the same weeks of 2016", max(lr, 1 / lr) if lr > 0 else None, s["level_threshold_ratio"], "x",
          "How far this week's average use is from the same weeks of 2016 (up or down).")
    if s.get("schedule_change") is not None:
        g("schedule", "Weekend-to-weekday pattern change", abs(s["schedule_change"]), s.get("schedule_threshold"), "",
          "Change in the ratio of weekend to weekday use compared with 2016.")
    ks, kt = s.get("site_weather_ks") or {}, s.get("site_weather_thresholds") or {}
    if ks.get("airTemperature") is not None and kt.get("airTemperature"):
        g("weather", "Outdoor temperature unlike 2016", ks["airTemperature"], kt["airTemperature"], "",
          "How different this week's temperatures are from the same weeks of 2016 (KS statistic, 0 = same, 1 = no overlap).")
    run = max(s.get("stuck_hours") or 0, s.get("zero_run_hours") or 0, s.get("missing_run_hours") or 0)
    dqt = min((s.get("dq_thresholds_hours") or {"x": 24}).values())
    g("meter", "Longest stuck, zero or missing run", float(run), float(dqt), "hours",
      "The meter repeating one value, reading 0 or sending nothing for this many hours in a row.")
    return {"urgency": URGENCY[level], "level": level, "headline": head, "causes": causes,
            "error_ratio": er, "error_threshold": thr, "error_alert_checkpoints": err_hist,
            "lasting_hours": hours_bad, "retrain_offered": level >= 2 and not dq, "gauges": gauges,
            "alerts": [{"check": a["check"], "type": a["type"], "value": _f(a.get("value")), "threshold": _f(a.get("threshold")),
                        "feature": a.get("feature"), "recommended_action": a.get("recommended_action")} for a in alerts]}


# ------------------------------------------------------------------ the step
def step(building_id: str, meter: str, sim_time: str, hours: int = 24, drift: Optional[dict] = None, model: str = "m2",
         candidate: Optional[str] = None, candidate_from: Optional[str] = None) -> dict[str, Any]:
    """... candidate / candidate_from: forecasts from that hour on come from a quick-retrain candidate (this replay only)."""
    if meter not in D.meters():
        raise StepError(422, f"unknown meter {meter!r}")
    if not 1 <= int(hours) <= MAX_HOURS:
        raise StepError(422, f"hours must be 1-{MAX_HOURS}")
    try:
        t0 = pd.Timestamp(sim_time).floor("h")
    except (ValueError, TypeError) as exc:
        raise StepError(422, "sim_time must be a date and hour, e.g. 2017-07-03T00:00") from exc
    latest = t0 + pd.Timedelta(hours=int(hours) - 1)
    if t0 < FIRST_LIVE or latest > D.LAST:
        raise StepError(422, f"sim_time must leave the replay inside {FIRST_LIVE:%Y-%m-%d} .. {D.LAST:%Y-%m-%d %H:00}")
    mt = meta(building_id)
    site = mt["site_id"]
    full = D.building_hourly(building_id, site)
    if not np.isfinite(full[meter].to_numpy()).any():
        raise StepError(404, f"{building_id} has no {meter} meter")
    try:
        dr = parse_drift(drift, t0)
    except F.DriftError as exc:
        raise StepError(422, str(exc)) from exc
    onset = min((f.onset for f in dr.factors), default=t0)
    ref_end = min(onset, t0)
    ref_start = ref_end - pd.Timedelta(days=RANGE_DAYS)
    first = min(ref_start, latest - pd.Timedelta(hours=max(CHECKPOINTS) + CHECK_H - 1)) - pd.Timedelta(hours=HIST_H)
    rows, w0 = D.window(building_id, site, first, latest)
    idx = rows.index
    y0 = rows[meter].to_numpy(dtype=float)
    # the building's normal pattern, from real readings before the drift
    pidx = full.loc[onset - pd.Timedelta(days=F.PROFILE_DAYS):onset - pd.Timedelta(hours=1)].index
    try:
        prof = F.profile(pidx, full.loc[pidx, meter].to_numpy(dtype=float))
    except F.DriftError as exc:
        raise StepError(422, str(exc)) from exc
    card = m4_card(building_id, meter)
    res = F.apply(dr, idx, y0, w0, prof, card) if dr.factors else F.Result(y0.copy(), w0.copy(), {}, [])
    y1, w1 = res.readings, res.weather
    others = {o: rows[o] for o in D.meters() if o != meter}
    s1 = pd.Series(y1, index=idx)
    cand, t_cand = None, None
    if candidate:
        from src.green_building.live import retrain as R
        cand = R.load_candidate(candidate, building_id, meter)
        try:
            t_cand = pd.Timestamp(candidate_from).floor("h") if candidate_from else t0
        except (ValueError, TypeError) as exc:
            raise StepError(422, "candidate_from must be a date and hour") from exc
    try:
        d1, ti1, p1 = forecasts(building_id, meter, s1, w1, others, latest, ref_start)
        if cand is not None and len(ti1):
            after = np.asarray(d1.index[ti1] >= t_cand)
            if after.any():
                p1 = p1.copy()
                p1[after] = m2.predict_kwh(cand, d1, ti1[after], np.zeros(int(after.sum()), dtype=int))
        d0, ti0, p0 = forecasts(building_id, meter, pd.Series(y0, index=idx), w0, others, latest, ref_start) if dr.factors else (d1, ti1, p1)
    except inf.InferenceError as exc:
        raise StepError(exc.status, str(exc)) from exc
    fc1 = np.full(len(idx), np.nan)
    fc1[ti1] = p1
    fc0 = np.full(len(idx), np.nan)
    fc0[ti0] = p0
    unit = inf.unit(building_id, meter)

    # the hours to animate
    out_sel = np.flatnonzero((idx >= t0) & (idx <= latest))
    air0, air1 = w0["airTemperature"].to_numpy(dtype=float), w1["airTemperature"].to_numpy(dtype=float)
    series = [{"t": f"{idx[i]:%Y-%m-%dT%H:00}", "original": _f(y0[i], 3), "drifted": _f(y1[i], 3) if dr.factors else None,
               "forecast": _f(fc1[i], 3), "forecast_original": _f(fc0[i], 3) if dr.factors else None,
               "forecast_by": "retrained" if cand is not None and idx[i] >= t_cand else "production",
               "air_c": _f(air0[i], 1), "air_drifted_c": _f(air1[i], 1) if dr.factors else None,
               "drift_strength": {k: _f(v[i], 3) for k, v in res.strength.items()} or None} for i in out_sel]

    # likely range: this building's own forecast errors on real data in the 28 days before (80 % of hours inside)
    ref = (idx >= ref_start) & (idx < ref_end) & np.isfinite(fc0) & np.isfinite(y0)
    rel = (y0[ref] - fc0[ref]) / np.maximum(fc0[ref], 1e-9)
    q10, q90 = (np.quantile(rel, [0.1, 0.9]) if ref.sum() >= 48 else (np.nan, np.nan))

    # the inference panel for every animated hour that has a forecast
    have = np.flatnonzero(np.isfinite(fc1) & (idx <= latest) & (idx >= t0))
    prev = np.r_[np.nan, y1[:-1]]
    pos = {t: k for k, t in enumerate(d1.index)}
    tis_have = np.array([pos[idx[i]] for i in have], dtype=int)
    contrib = contributions(d1, tis_have, meter) if len(have) else []
    if cand is not None and len(have):
        late = np.flatnonzero(idx[have] >= t_cand)
        if len(late):
            for k, c in zip(late, contributions(d1, tis_have[late], meter, cand)):
                contrib[k] = c
    panels: list[dict] = []
    for i, (base, reasons) in zip(have, contrib):
        tl = idx[i]
        same = (idx >= ref_start) & (idx < ref_end) & (idx.dayofweek == tl.dayofweek) & (idx.hour == tl.hour)
        typical = float(np.nanmean(y0[same])) if np.isfinite(y0[same]).any() else np.nan
        ok24 = (idx > tl - pd.Timedelta(hours=24)) & (idx <= tl) & np.isfinite(fc1) & np.isfinite(y1) & np.isfinite(prev)
        mean_use = float(np.mean(y1[ok24])) if ok24.sum() >= 6 else np.nan
        mae_m = float(np.mean(np.abs(y1[ok24] - fc1[ok24]))) if ok24.sum() >= 6 else np.nan
        mae_p = float(np.mean(np.abs(y1[ok24] - prev[ok24]))) if ok24.sum() >= 6 else np.nan
        good = np.isfinite(mean_use) and mean_use > 0
        panels.append({
            "t": f"{tl:%Y-%m-%dT%H:00}", "forecast": _f(fc1[i], 2), "actual": _f(y1[i], 2),
            "range": [_f(max(0.0, fc1[i] * (1 + q10)), 2), _f(fc1[i] * (1 + q90), 2)] if np.isfinite(q10) else None,
            "typical": _f(typical, 2),
            "vs_typical_pct": _f(100 * (fc1[i] / typical - 1), 1) if np.isfinite(typical) and typical > 0 else None,
            "base_kwh": _f(base, 2), "reasons": [{"reason": r["reason"], "kwh": _f(r["kwh"], 2)} for r in reasons[:5]],
            "accuracy_24h": {"hours": int(ok24.sum()),
                             "model_error_pct": _f(100 * mae_m / mean_use, 1) if good else None,
                             "repeat_last_hour_error_pct": _f(100 * mae_p / mean_use, 1) if good else None}})
    bases = {"range": "80% of this building's hours fell inside this band in the 4 weeks before (real data)",
             "typical": "mean of the same weekday and hour in the 4 weeks before",
             "base": "the model's starting point for this building this week, before the reasons push it up or down",
             "accuracy": "average miss over the last 24 hours as a share of average use; the simple guess repeats the last hour"}

    # detection on the drifted copy, with the calibrated thresholds
    det = detect(building_id, meter, site, idx, y1, w1, fc1, latest)
    wk = (idx > latest - pd.Timedelta(hours=CHECK_H)) & (idx <= latest)

    def nmae(y, f):
        ok = wk & np.isfinite(y) & np.isfinite(f)
        return float(np.mean(np.abs(y[ok] - f[ok])) / np.mean(y[ok])) if ok.sum() >= 24 and np.mean(y[ok]) > 0 else None
    from src.green_building.monitoring import live as ML
    h1 = ML.thresholds()["live"].get(meter, {}).get("h1_nmae", {}).get(building_id)
    normal = h1 if h1 and np.isfinite(h1) else nmae(y0, fc0)
    ref16 = None
    try:
        _, lo, hi = ML.reference_span(latest - pd.Timedelta(hours=CHECK_H - 1))
        w16 = D.site_weather(site).loc[lo:hi - pd.Timedelta(hours=1), "airTemperature"]
        ref16 = float(np.nanmean(air1[wk]) - w16.mean())
    except Exception:
        pass
    v = verdict(det, normal, nmae(y1, fc1), ref16)
    v["normal_basis"] = ("this building's own 2017 H1 forecast error (calibration file)" if h1 and np.isfinite(h1)
                         else "the model's error on the real (undrifted) data over the same week")
    sugg = suggestions(building_id, meter, panels[-1]["reasons"] if panels else [], v)
    extra: dict[str, Any] = {}
    if model in {"m1", "m3", "m4"}:
        from src.green_building.live import models as LM
    if model == "m1":
        block = LM.m1_block(v, building_id, site, meter, unit, idx, y1, latest)
        extra["model_inference"] = block
        if block.get("available"):
            v = block["verdict"]
    elif model == "m4":
        block = LM.m4_block(v, building_id, site, meter, unit, idx, y1, y0, air1, latest)
        extra["model_inference"] = block
        if block.get("available"):
            v = block["verdict"]
    elif model == "m3":
        from src.green_building.live import anomaly as A
        a = A.block(building_id, meter, unit, idx, y1, w1, fc1, t0, latest, v)
        if a.get("available"):
            for row in series:
                f = a["flags"].get(row["t"])
                row["flag"], row["severity"] = (f["flag"], f["severity"]) if f else (None, None)
            del a["flags"]
            if a["flag_rate_7d"] is not None and a["normal_flag_rate"]:
                v["anomaly_rate_ratio"] = _f(a["flag_rate_7d"] / a["normal_flag_rate"], 2)
            v = a.get("verdict", v)
        extra["anomaly"] = a
    return {"building_id": building_id, "meter": meter, "unit": unit, "site_id": site, "sim_time": f"{t0:%Y-%m-%dT%H:00}",
            "hours": int(hours), "latest": f"{latest:%Y-%m-%dT%H:00}",
            "labels": {"replay": "Replaying 2017 data as if live", "drift": "simulated drift" if dr.factors else None},
            "drift": {"factors": [{"key": f.key, "label": F.CATALOG[f.key]["label"], "kind": F.CATALOG[f.key]["kind"],
                                   "intensity": f.intensity, "unit": F.CATALOG[f.key]["unit"], "onset": f"{f.onset:%Y-%m-%dT%H:00}",
                                   "ramp_hours": f.ramp_hours, "mode": f.mode,
                                   "strength_now": _f(res.strength[f.key][np.flatnonzero(idx == latest)[0]], 3)} for f in dr.factors],
                      "seed": dr.seed, "notes": res.notes},
            "series": series, "panels": panels, "panel_basis": bases, "suggestions": sugg, "verdict": v,
            "forecast_model": ({"candidate_id": candidate, "from": f"{t_cand:%Y-%m-%dT%H:00}",
                                "note": "forecasts from this hour come from the quick-retrain candidate (this replay only; production unchanged)"}
                               if cand is not None else None),
            "model": registry.public_info(registry.component("prediction", meter)), **extra}
