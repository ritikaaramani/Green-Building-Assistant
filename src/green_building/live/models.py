"""Model 3, 4 and 1 on the live replay: what each model says now, its own drift measure against an alert line measured
on the building's own real data, and the verdict (same urgency scale as Model 2, see step.verdict).

* Model 3 (anomaly): share of the last 7 days' hours flagged vs this building's normal weeks (stored 2017 H1 scores,
  reports/phase3/live_m3_baseline.json, built by scripts/build_live_baselines.py).
* Model 4 (performance): weather-adjusted gap = last 7 days' use vs the building's 2016 change-point model at the
  temperatures that happened, vs the gap's normal size in real 2017 H1 weeks.
* Model 1 (efficiency): peer percentile at the current rate (last 28 days vs the same days of 2016, applied to the 2016
  intensity) vs the stored 2016 percentile, against the normal size of that change in real 2017 H1.
"""
from __future__ import annotations

import json
from functools import lru_cache
from typing import Any, Optional

import numpy as np
import pandas as pd

from src.green_building.config import load_config
from src.green_building.live import data as D
from src.green_building.runtime_files import repo_path

URGENCY = ["OK", "Watch", "Medium", "High", "Critical"]
DQ_CHECKS = {"stuck_value", "zero_run", "missing_run", "dead_meter"}
CHECK_DAYS = (3, 2, 1, 0)          # the four checkpoints, as in step.CHECKPOINTS (72, 48, 24, 0 h)
CAL = (pd.Timestamp("2017-01-01"), pd.Timestamp("2017-07-01"))   # validation half-year: where alert lines are measured
M1_DAYS = 28


def _f(x, d: int = 4) -> Optional[float]:
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return round(x, d) if np.isfinite(x) else None


@lru_cache(maxsize=8)
def _read(p: str) -> pd.DataFrame:
    return pd.read_parquet(p)


def stored(folder: str, name: str) -> pd.DataFrame:
    """A stored model output (data/outputs/<folder>/<name>), read directly and cached per path. Never a stand-in: a missing
    file raises, and the tab says the model is not available."""
    from src.green_building import remote_data as rd
    from src.green_building.config import path
    p = path("outputs", load_config()) / folder / name
    return _read(str(p if p.exists() else rd.local_file(p)))


def m4_card(building_id: str, meter: str) -> Optional[dict]:
    """The building-meter's stored Model 4 change-point card, or None."""
    try:
        perf = stored("performance", "performance.parquet")
    except (FileNotFoundError, OSError, ValueError):
        return None
    r = perf[(perf["building_id"] == building_id) & (perf["meter_type"] == meter)]
    return None if r.empty else {k: (None if isinstance(v, float) and not np.isfinite(v) else v) for k, v in r.iloc[0].to_dict().items()}


# ------------------------------------------------------------------ the verdict rule, shared by the three models
def model_verdict(base: dict, ratios: list[Optional[float]], gauge: dict, words: dict, retrain: bool = False) -> dict:
    """ratios: the model's drift measure / its alert line at the 4 checkpoints (oldest first, last = now).
    Same scale as Model 2: Critical = meter fault or >= 3x the line; High = over the line at all 4 checkpoints (72 h)
    or >= 2x; Medium = over the line now; Watch = >= 0.75x the line, or input alerts only; OK = none."""
    dq = {a["check"] for a in base.get("alerts", [])} & DQ_CHECKS
    now = ratios[-1] if ratios else None
    over = [r is not None and r >= 1 for r in ratios]
    lasting = len(over) == len(CHECK_DAYS) and all(over)
    if dq or (now is not None and now >= 3):
        level = 4
    elif lasting or (now is not None and now >= 2):
        level = 3
    elif now is not None and now >= 1:
        level = 2
    elif (now is not None and now >= 0.75) or base.get("level", 0) >= 1:
        level = 1
    else:
        level = 0
    if level == 4 and dq:
        head = "Critical: the meter itself looks faulty, so this model's results on it cannot be trusted. Fix the meter first."
    elif level == 1 and not (now is not None and now >= 0.75):
        head = "Watch: the inputs changed (see the cause), but this model's own measure is still normal."
    else:
        head = words[level]
    gauges = [gauge] + [g for g in base.get("gauges", []) if g["key"] != "error"]
    v = {"urgency": URGENCY[level], "level": level, "headline": head, "causes": base.get("causes", []),
         "ratio_checkpoints": [_f(r, 3) for r in ratios], "gauges": gauges,
         "retrain_offered": bool(retrain and level >= 2 and not dq), "alerts": base.get("alerts", []),
         "normal_basis": gauge.get("basis")}
    return v


def _gauge(key, label, value, thr, unit, explain, basis) -> dict:
    return {"key": key, "label": label, "value": _f(value, 3), "threshold": _f(thr, 3), "unit": unit,
            "share_of_threshold": _f(value / thr, 3) if value is not None and thr else None, "explain": explain, "basis": basis}


# ------------------------------------------------------------------ Model 3
@lru_cache(maxsize=1)
def _m3_baseline() -> dict:
    try:
        return json.loads(repo_path("reports/phase3/live_m3_baseline.json").read_text(encoding="utf-8"))["meters"]
    except (OSError, KeyError, ValueError):
        return {}


def m3_verdict(base: dict, building_id: str, meter: str, hours: list[dict], latest: pd.Timestamp, fallback_rate: Optional[float]) -> dict:
    b = _m3_baseline().get(meter, {}).get(building_id)
    if b:
        normal, line = b
        basis = "this building's own weeks in 2017 H1 (stored Model 3 scores): typical week and the 95th percentile"
    else:
        normal, line = fallback_rate, (2 * fallback_rate if fallback_rate else None)
        basis = "no stored weeks for this building: portfolio false-alarm rate from the planted-anomaly test, alert at 2x"
    ts = pd.DatetimeIndex([pd.Timestamp(h["timestamp"]) for h in hours])
    fl = np.array([bool(h["is_anomaly"]) for h in hours])
    ratios, rate_now = [], None
    for back in CHECK_DAYS:
        end = latest - pd.Timedelta(days=back)
        sel = (ts > end - pd.Timedelta(hours=168)) & (ts <= end)
        r = float(fl[sel].mean()) if sel.sum() >= 120 else None
        ratios.append(r / line if r is not None and line else None)
        rate_now = r
    g = _gauge("anomaly_rate", "Hours flagged in the last 7 days", None if rate_now is None else 100 * rate_now,
               None if not line else 100 * line, "%",
               f"Share of the last week's hours Model 3 flagged. This building's typical week: {100 * (normal or 0):.1f}%; "
               f"the alert line is its unusual-week level ({100 * (line or 0):.1f}%).", basis)
    words = {0: "OK: Model 3 flags no more hours than in this building's normal weeks.",
             1: "Watch: more hours flagged than in a typical week, though not yet an unusual week.",
             2: "Medium: Model 3 flags more hours than in an unusual week. Either the building really has a problem, "
                "or it has changed and the detector now calls the new normal an anomaly. Check the episodes below.",
             3: "High: the detector keeps flagging for days. If the building changed for good (new equipment, new "
                "schedule), refit the detector; if not, fix the cause.",
             4: "Critical: the detector flags at least 3 times as many hours as in this building's unusual weeks; its alerts are no "
                "longer useful until the cause is fixed or it is refitted."}
    v = model_verdict(base, ratios, g, words, retrain=True)
    if v["retrain_offered"]:
        v["headline"] += " A quick refit on the recent weeks is available below."
    v["flag_rate_7d"], v["normal_flag_rate"], v["alert_flag_rate"] = _f(rate_now), _f(normal), _f(line)
    return v


# ------------------------------------------------------------------ Model 4
def daily(idx: pd.DatetimeIndex, y: np.ndarray, air: np.ndarray) -> pd.DataFrame:
    """Daily totals the way the pipeline makes them (unified.py): sum of the hours present, NaN under daily_min_hours."""
    mh = int(load_config()["data"]["daily_min_hours"])
    h = pd.DataFrame({"y": y, "t": air}, index=idx)
    g = h.groupby(idx.normalize())
    out = pd.DataFrame({"total": g["y"].sum(min_count=1), "hours": g["y"].count(), "temp": g["t"].mean(), "th": g["t"].count()})
    out.loc[out["hours"] < mh, "total"] = np.nan
    out.loc[out["th"] < mh, "temp"] = np.nan
    out["weekend"] = (out.index.dayofweek >= 5).astype(float)
    return out


def _card(building_id: str, meter: str):
    from src.green_building.models.performance import model as m4
    c = m4_card(building_id, meter)
    return (c, m4.card_fit(pd.Series(c))) if c and c.get("model_form") else (None, None)


def _expected(fit: dict, d: pd.DataFrame) -> np.ndarray:
    from src.green_building.models.performance import model as m4
    ok = d["temp"].notna().to_numpy()
    e = np.full(len(d), np.nan)
    if ok.any():
        e[ok] = np.maximum(m4.predict_cp(fit, d["temp"].to_numpy()[ok], d["weekend"].to_numpy()[ok]), 0)
    return e


def _gap(d: pd.DataFrame, e: np.ndarray, end: pd.Timestamp, days: int = 7) -> Optional[float]:
    sel = (d.index > end - pd.Timedelta(days=days)) & (d.index <= end) & d["total"].notna().to_numpy() & np.isfinite(e)
    if sel.sum() < 5 or np.sum(e[sel]) <= 0:
        return None
    return float(np.sum(d["total"].to_numpy()[sel] - e[sel]) / np.sum(e[sel]))


@lru_cache(maxsize=512)
def m4_line(building_id: str, site_id: str, meter: str) -> Optional[tuple[float, float]]:
    """(typical, 95th percentile) of |7-day weather-adjusted gap| over real 2017 H1 weeks."""
    _, fit = _card(building_id, meter)
    if fit is None:
        return None
    full = D.building_hourly(building_id, site_id).loc[CAL[0]:CAL[1] - pd.Timedelta(hours=1)]
    air = D.site_weather(site_id).reindex(full.index)["airTemperature"].to_numpy(dtype=float)
    d = daily(full.index, full[meter].to_numpy(dtype=float), air)
    e = _expected(fit, d)
    gaps = [abs(g) for g in (_gap(d, e, t) for t in d.index[6:]) if g is not None]
    return (float(np.median(gaps)), float(np.quantile(gaps, 0.95))) if len(gaps) >= 30 else None


def m4_block(base: dict, building_id: str, site_id: str, meter: str, unit: str, idx: pd.DatetimeIndex, y1: np.ndarray, y0: np.ndarray,
             air1: np.ndarray, latest: pd.Timestamp) -> dict[str, Any]:
    card, fit = _card(building_id, meter)
    if fit is None:
        return {"available": False, "reason": f"no Model 4 change-point model for {building_id} ({meter})"}
    last_day = (latest + pd.Timedelta(hours=1)).normalize() - pd.Timedelta(days=1)     # last complete day
    d = daily(idx, y1, air1)
    d = d[d.index <= last_day]
    d0 = daily(idx, y0, air1)
    d0 = d0[d0.index <= last_day]
    e = _expected(fit, d)
    line = m4_line(building_id, site_id, meter)
    gaps = [_gap(d, e, last_day - pd.Timedelta(days=b)) for b in CHECK_DAYS]
    ratios = [None if g is None or not line else abs(g) / line[1] for g in gaps]
    now = gaps[-1]
    basis = ("this building's own weeks in 2017 H1 (real data): the 95th percentile of the weekly gap" if line
             else "not enough real 2017 H1 weeks to measure a normal gap")
    g = _gauge("perf_gap", "Weather-adjusted gap, last 7 days", None if now is None else 100 * abs(now),
               None if not line else 100 * line[1], "%",
               "How far the last week's use is from what this building's 2016 model expects at the temperatures that "
               f"actually happened (up or down). Its typical week is {100 * line[0]:.0f}% off." if line else
               "How far the last week's use is from the 2016 model at the actual temperatures.", basis)
    words = {0: "OK: the building performs the way its 2016 model expects for this weather.",
             1: "Watch: the gap to the 2016 model is growing, but is still within this building's normal weeks.",
             2: "Medium: weather-adjusted, the building uses clearly {} than its 2016 model; something in the building changed.",
             3: "High: the weather-adjusted gap has lasted for days. Look for the cause below; the 2016 model may need refitting "
                "once the change is confirmed as permanent.",
             4: "Critical: use is far from anything the 2016 model expects."}
    if now is not None:
        words[2] = words[2].format("more" if now > 0 else "less")
    v = model_verdict(base, ratios, g, words)
    # where the gap is: does it grow with cooling / heating degrees (equipment efficiency) or sit everywhere (base load)?
    rec = (d.index > last_day - pd.Timedelta(days=14)) & d["total"].notna().to_numpy() & np.isfinite(e)
    where = None
    if rec.sum() >= 7 and now is not None:
        T = d["temp"].to_numpy()[rec]
        res = d["total"].to_numpy()[rec] - e[rec]
        deg = np.zeros_like(T)
        if card.get("cooling_balance_c") is not None:
            deg = deg + np.maximum(0, T - card["cooling_balance_c"])
        if card.get("heating_balance_c") is not None:
            deg = deg + np.maximum(0, card["heating_balance_c"] - T)
        if np.std(deg) > 0.5:
            slope = float(np.polyfit(deg, res, 1)[0])
            base_share = abs(float(np.mean(res - slope * deg)))
            weather_part = abs(slope * float(np.mean(deg)))
            where = ("Where the gap is: mostly weather-driven: the gap grows on hotter or colder days, which points at heating or cooling "
                     "equipment (indicative, from the last 14 days)" if weather_part > base_share else
                     "Where the gap is: about the same on every day, mild or not, which points at base load: equipment running all the time "
                     "(indicative, from the last 14 days)")
        else:
            where = "Where the gap is: the last 14 days had too little heating or cooling demand to tell weather-driven use from base load"
    days = [{"date": f"{t:%Y-%m-%d}", "temp_c": _f(r.temp, 1), "actual": _f(r.total, 1),
             "real": _f(d0["total"].get(t), 1), "expected": _f(x, 1)} for (t, r), x in zip(d.iterrows(), e)]
    last = days[-1] if days else None
    say = None
    if last and last["actual"] is not None and last["expected"]:
        p = 100 * (last["actual"] / last["expected"] - 1)
        say = (f"On {pd.Timestamp(last['date']):%a %d %b} (mean {last['temp_c']:.0f} °C) the 2016 model expected "
               f"{last['expected']:,.0f} {unit} for the day; the building used {last['actual']:,.0f} ({p:+.0f}%).")
    week = None
    if now is not None:
        week = (f"Over the last 7 days, weather-adjusted, it used {abs(100 * now):.0f}% {'more' if now > 0 else 'less'} than "
                f"its 2016 model expects" + (f" (a normal week is about {100 * line[0]:.0f}% off)." if line else "."))
    skill = None
    if card.get("test_cvrmse") is not None:
        skill = (f"On the 2017 H2 test days a single day's estimate is off by about {100 * card['test_cvrmse']:.0f}% (CV(RMSE)); "
                 f"using the 2016 average instead would be {100 * card['test_baseline_cvrmse']:.0f}% off. Over a week the "
                 "day-to-day misses mostly cancel, which is why the weekly gap is the drift measure.")
    curve_t = np.linspace(np.nanmin([np.nanmin(d["temp"]) if d["temp"].notna().any() else 0, 0]) - 2, max(32, np.nanmax(d["temp"]) + 2 if d["temp"].notna().any() else 32), 30)
    from src.green_building.models.performance import model as m4
    curve = {"temp_c": [_f(t, 1) for t in curve_t],
             "weekday": [_f(max(0, x), 1) for x in m4.predict_cp(fit, curve_t, np.zeros_like(curve_t))]}
    return {"available": True, "days": days[-28:], "say": say, "week": week, "where": where, "skill": skill, "curve": curve,
            "card": {k: card.get(k) for k in ("model_form", "baseload_daily", "weekend_offset_daily", "heating_balance_c",
                                               "heating_slope_per_c_day", "cooling_balance_c", "cooling_slope_per_c_day",
                                               "test_cvrmse", "test_r2", "model_reliable")},
            "verdict": v, "gap_7d": _f(now)}


# ------------------------------------------------------------------ Model 1
def _eff() -> pd.DataFrame:
    return stored("efficiency", "efficiency.parquet")


def _peers(row: pd.Series) -> np.ndarray:
    e = _eff()
    p = e[(e["meter_type"] == row["meter_type"]) & (e["peer_group"] == row["peer_group"]) & (e["efficiency_band"] != "check_data")]
    return p["intensity_per_sqm_yr"].dropna().to_numpy()


def _ref_dates(end: pd.Timestamp) -> tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp, pd.Timestamp]:
    """The last 28 complete days to `end`, and the same weekdays one year earlier inside 2016 (or the same days, in 2016)."""
    hi = end
    lo = hi - pd.Timedelta(days=M1_DAYS)
    shift = pd.Timedelta(days=364) if lo.year >= 2017 else pd.Timedelta(0)
    return lo, hi, lo - shift, hi - shift


def projected(full: pd.DataFrame, meter: str, idx: pd.DatetimeIndex, y: np.ndarray, end: pd.Timestamp, i2016: float) -> Optional[float]:
    lo, hi, rlo, rhi = _ref_dates(end)
    cur = y[(idx >= lo) & (idx < hi)]
    ref = full.loc[rlo:rhi - pd.Timedelta(hours=1), meter].to_numpy(dtype=float)
    if np.isfinite(cur).sum() < 0.6 * M1_DAYS * 24 or np.isfinite(ref).sum() < 0.6 * M1_DAYS * 24:
        return None
    r = np.nanmean(ref)
    return float(i2016 * np.nanmean(cur) / r) if r > 0 else None


@lru_cache(maxsize=512)
def m1_line(building_id: str, site_id: str, meter: str) -> Optional[tuple[float, float]]:
    """(typical, 95th percentile) of |projected percentile - 2016 percentile| at real 2017 H1 days (weekly)."""
    from src.green_building.models.efficiency import model as m1
    row = _row(building_id, meter)
    if row is None:
        return None
    full = D.building_hourly(building_id, site_id)
    peers = _peers(row)
    ch = []
    for end in pd.date_range(CAL[0] + pd.Timedelta(days=M1_DAYS), CAL[1], freq="7D"):
        x = projected(full, meter, full.index, full[meter].to_numpy(dtype=float), end, row["intensity_per_sqm_yr"])
        if x is not None:
            ch.append(abs(float(m1.percentile_in(peers, x)[0]) - row["efficiency_percentile"]))
    return (float(np.median(ch)), float(np.quantile(ch, 0.95))) if len(ch) >= 10 else None


def _row(building_id: str, meter: str) -> Optional[pd.Series]:
    e = _eff()
    r = e[(e["building_id"] == building_id) & (e["meter_type"] == meter)]
    if r.empty or r.iloc[0]["efficiency_band"] == "check_data" or not np.isfinite(r.iloc[0]["intensity_per_sqm_yr"]):
        return None
    return r.iloc[0]


BAND_WORDS = {"efficient": "efficient (uses less than most of its peers)", "typical": "typical",
              "inefficient": "inefficient (uses more than most of its peers)"}


def m1_block(base: dict, building_id: str, site_id: str, meter: str, unit: str, idx: pd.DatetimeIndex, y1: np.ndarray,
             latest: pd.Timestamp) -> dict[str, Any]:
    from src.green_building.models.efficiency import model as m1
    try:
        row = _row(building_id, meter)
    except (FileNotFoundError, OSError, ValueError) as exc:
        return {"available": False, "reason": f"Model 1 ratings are not available here ({type(exc).__name__})"}
    if row is None:
        return {"available": False, "reason": f"{building_id} has no Model 1 rating for {meter} (no 2016 rating, or 'check data')"}
    cuts = load_config()["efficiency"]["bands"]
    full = D.building_hourly(building_id, site_id)
    peers = _peers(row)
    end = (latest + pd.Timedelta(hours=1)).normalize()
    pts = []
    for b in CHECK_DAYS:
        x = projected(full, meter, idx, y1, end - pd.Timedelta(days=b), row["intensity_per_sqm_yr"])
        pts.append(None if x is None else (x, float(m1.percentile_in(peers, x)[0])))
    line = m1_line(building_id, site_id, meter)
    p16 = float(row["efficiency_percentile"])
    band16 = row["efficiency_band"]

    def ratio(pt):
        if pt is None or not line:
            return None
        moved = abs(pt[1] - p16) / line[1]
        return moved if m1.band_of(np.array([pt[1]]), cuts)[0] != band16 else min(moved, 0.99)   # an alert needs a band change
    ratios = [ratio(p) for p in pts]
    now = pts[-1]
    band_now = None if now is None else str(m1.band_of(np.array([now[1]]), cuts)[0])
    basis = ("this building's own 2017 H1 weeks (real data): the 95th percentile of how far its rank moves"
             if line else "not enough real 2017 H1 weeks to measure normal movement")
    g = _gauge("rank_move", "Peer rank moved since the 2016 rating", None if now is None else abs(now[1] - p16),
               None if not line else line[1], "points",
               f"Change of the percentile among {int(row['peer_n'])} {row['peer_group']} peers, at the current rate vs the "
               f"2016 rating ({p16:.0f}). Raises an alert only when the band also changes.", basis)
    words = {0: "OK: at the current rate the building keeps its 2016 rating.",
             1: "Watch: its rank among peers is moving, but it keeps its band.",
             2: f"Medium: at the current rate the rating would change from {band16} to {band_now}.",
             3: f"High: for days the building has been rated {band_now} instead of {band16} at the current rate. "
                "The 2016 rating no longer describes it; re-rate it on a full year of new data.",
             4: "Critical: the building's use is far from its 2016 rating."}
    v = model_verdict(base, ratios, g, words)
    say = None
    if now is not None:
        say = (f"At the current rate (the last {M1_DAYS} days, compared with the same days of 2016) this building would use "
               f"{now[0]:,.0f} {unit}/m² a year. Its {int(row['peer_n'])} peers ({row['peer_group']}) have a median of "
               f"{row['peer_median_intensity']:,.0f}; {now[1]:.0f}% of them use more per m² than it would: {BAND_WORDS.get(band_now, band_now)}.")
    rating = (f"2016 rating: {row['intensity_per_sqm_yr']:,.0f} {unit}/m² a year, percentile {p16:.0f}, {band16} "
              f"(confidence {row['confidence_level']}).")
    return {"available": True, "say": say, "rating": rating, "percentile_now": _f(now[1], 1) if now else None,
            "intensity_now": _f(now[0], 1) if now else None, "band_now": band_now, "band_2016": band16, "percentile_2016": p16,
            "intensity_2016": _f(row["intensity_per_sqm_yr"], 1), "peer_median": _f(row["peer_median_intensity"], 1),
            "peer_n": int(row["peer_n"]), "peer_group": row["peer_group"], "cuts": cuts,
            "peer_p33_p67": [_f(np.quantile(peers, 1 - cuts[1] / 100), 1), _f(np.quantile(peers, 1 - cuts[0] / 100), 1)],
            "history": [{"date": f"{(end - pd.Timedelta(days=b)):%Y-%m-%d}", "percentile": _f(p[1], 1) if p else None,
                         "band": str(m1.band_of(np.array([p[1]]), cuts)[0]) if p else None} for b, p in zip(CHECK_DAYS, pts)],
            "basis": "current rate = 2016 intensity x (mean use of the last 28 days / mean use of the same weekdays in 2016)",
            "verdict": v}
