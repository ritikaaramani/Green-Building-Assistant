"""Live drift check of one building-meter week (POST /api/v1/monitoring/check) and the shared threshold loading used by
scripts/drift_live_demo.py.

The checks and messages are the batch ones (`run.week_alerts`), with the calibrated thresholds of the batch run
(configs/monitoring.yaml `rule`): per building data quality, dead meter, level, schedule and own error, plus the site
weather KS of the building's site. Pooled meter-level detectors (KS over all buildings, prediction PSI, error ratio) and
the portfolio alert need every building of the meter and are not computed for one building.

The 2016 reference comes from files the Vercel deployment already has: daily totals and observed hours per meter
(`unified/building_daily.parquet`, which equal the hourly sums exactly) and the hourly site weather
(`unified/weather_hourly.parquet`). Per-building thresholds: reports/phase3/building_thresholds.json; site thresholds:
reports/phase3/site_thresholds.json; each building's own 2017 H1 Model 2 error: reports/phase3/live_reference.json.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import yaml

from src.green_building.runtime_files import repo_path
from src.green_building.config import ROOT, load_config, path
from src.green_building.monitoring import compute as c
from src.green_building.monitoring import drift
from src.green_building.monitoring import run as R

REF_START, REF_END = pd.Timestamp("2016-01-01"), pd.Timestamp("2017-01-01")
YEAR_SHIFT = c.YEAR_SHIFT
WEEK_H = 168
NO_PORTFOLIO = 10 ** 9   # the portfolio alert needs all buildings of the meter; never fires here


class LiveError(Exception):
    def __init__(self, status: int, msg: str):
        super().__init__(msg)
        self.status = status


@lru_cache(maxsize=1)
def thresholds(root: str = str(ROOT)) -> dict:
    """Calibrated thresholds of the batch run (rule from configs/monitoring.yaml)."""
    r = Path(root)
    cfg = yaml.safe_load((r / "configs" / "monitoring.yaml").read_text(encoding="utf-8"))
    rule = cfg["rule"]
    rep = (r / "reports" / "phase3") if root != str(ROOT) else repo_path("reports/phase3")   # Vercel: runtime copy
    rd = lambda f: json.loads((rep / f).read_text(encoding="utf-8"))  # noqa: E731
    return {"rule": rule, "config": cfg, "building": rd("building_thresholds.json")[rule], "site": rd("site_thresholds.json")[rule],
            "live": rd("live_reference.json")}


def meter_thresholds(meter: str, buildings: list[str], sites: list[str], pooled: bool = True, root: str = str(ROOT)) -> dict:
    """Thresholds in the shape run.week_alerts expects, for a subset of a meter's buildings. pooled=False switches the
    meter-level detectors off (one building cannot be pooled)."""
    t = thresholds(root)
    cfg = t["config"]
    bt = t["building"].get(meter, {})
    nan = float("nan")
    seasonal = {"ks_stat": {f: (cfg["ks_stat"][meter].get(f) if pooled else None) for f in c.FEATURES},
                "prediction_psi": cfg["prediction_psi"][meter] if pooled else None,
                "error_ratio": cfg["error_ratio"][meter] if pooled else None}
    return {"seasonal": seasonal,
            "building": {k: np.array([bt.get(k, {}).get(b, nan) for b in buildings], dtype=float)
                         for k in [*R.DQ_CHECKS, *R.BUILDING_CHECKS]},
            "portfolio": {k: NO_PORTFOLIO for k in [*R.BUILDING_CHECKS, "data_quality"]},
            "site": {s: t["site"][s] for s in sorted(set(sites)) if s in t["site"]}}


def reference_span(start: pd.Timestamp) -> tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp]:
    """The window's start mapped into 2016 by whole 364-day years (weekday kept) and the reference span around it:
    the same weeks of 2016 +-2, clipped to 2016 (as compute.reference_span for the 2017 weeks)."""
    k = max(1, int(np.floor((start - REF_START).days / 364)))
    w16 = start - k * YEAR_SHIFT
    while w16 >= REF_END:
        w16 -= YEAR_SHIFT
    lo = max(w16 - pd.Timedelta(days=c.SEASONAL_PAD_DAYS), REF_START)
    hi = min(w16 + pd.Timedelta(days=7 + c.SEASONAL_PAD_DAYS), REF_END)
    return w16, lo, hi


@lru_cache(maxsize=256)
def _daily(building_id: str, meter: str, root: str) -> pd.DataFrame:
    f = path("unified", load_config()) / "building_daily.parquet" if root == str(ROOT) else \
        Path(root) / "data" / "processed" / "unified" / "building_daily.parquet"
    if not f.exists():
        raise LiveError(503, "building_daily.parquet is not available in this deployment")
    d = pq.read_table(f, columns=["date", f"{meter}_hours", f"{meter}_total"],
                      filters=[("building_id", "=", building_id), ("date", "<", REF_END)]).to_pandas()
    return d.rename(columns={f"{meter}_hours": "hours", f"{meter}_total": "total"})


@lru_cache(maxsize=64)
def _site_weather_2016(site: str, root: str) -> pd.DataFrame:
    f = path("unified", load_config()) / "weather_hourly.parquet" if root == str(ROOT) else \
        Path(root) / "data" / "processed" / "unified" / "weather_hourly.parquet"
    if not f.exists():
        raise LiveError(503, "weather_hourly.parquet is not available in this deployment")
    w = pq.read_table(f, columns=["timestamp", *c.WEATHER_FEATURES],
                      filters=[("site_id", "=", site), ("timestamp", "<", REF_END)]).to_pandas()
    return w.set_index("timestamp").sort_index()


def _reference_level_schedule(daily: pd.DataFrame, lo: pd.Timestamp, hi: pd.Timestamp) -> tuple[float, float]:
    """Mean reading and weekend/weekday ratio over [lo, hi) from daily totals and observed hours (same minimum
    coverage as compute._level_and_schedule: half the span's hours, 24 weekend and 60 weekday hours)."""
    d = daily[(daily["date"] >= lo) & (daily["date"] < hi)]
    h, tot = d["hours"].fillna(0).to_numpy(float), d["total"].fillna(0).to_numpy(float)
    span_h = int((hi - lo) / pd.Timedelta(hours=1))
    level = tot.sum() / h.sum() if h.sum() >= int(c.MIN_LEVEL_FRAC * span_h) and h.sum() > 0 else np.nan
    we = d["date"].dt.dayofweek.to_numpy() >= 5
    w_mean = tot[we].sum() / h[we].sum() if h[we].sum() >= c.MIN_WEEKEND_H else np.nan
    d_mean = tot[~we].sum() / h[~we].sum() if h[~we].sum() >= c.MIN_WEEKDAY_H else np.nan
    sched = w_mean / d_mean if np.isfinite(d_mean) and d_mean > 0 else np.nan
    return level, sched


def building_week_values(start: pd.Timestamp, readings: np.ndarray, forecasts: Optional[np.ndarray], daily: pd.DataFrame,
                         h1_nmae: float) -> dict[str, np.ndarray]:
    """run/compute building_week for one building from 168 hourly readings (+ forecasts) and the daily 2016 reference."""
    idx = pd.date_range(start, periods=WEEK_H, freq="h")
    y = np.asarray(readings, dtype="float32")[:, None]
    pred = (np.asarray(forecasts, dtype="float32") if forecasts is not None else np.full(WEEK_H, np.nan, "float32"))[:, None]
    md = c.MeterData("live", idx, ["b"], np.array(["s"]), y, np.ones(1, "float32"), np.zeros(1, int), {}, pred)
    lc, sc = c._level_and_schedule(md, 0, WEEK_H)
    _, lo, hi = reference_span(start)
    lr, sr = _reference_level_schedule(daily, lo, hi)
    with np.errstate(invalid="ignore", divide="ignore"):
        level = np.where((lc > 0) & (lr > 0), np.log(lc / lr), np.nan)
        err = c.building_nmae(md, 0, WEEK_H) / h1_nmae
    return {"level": level, "schedule": sc - sr, "error": err, **drift.longest_runs(y), "dead_hours": drift.dead_hours(y)}


def site_week_values(start: pd.Timestamp, site: str, weather: Optional[pd.DataFrame], root: str) -> dict[str, float]:
    """KS per weather feature of the window's site weather vs the site's 2016 reference span (as compute.site_week)."""
    if weather is None:
        return {}
    ref = _site_weather_2016(site, root)
    _, lo, hi = reference_span(start)
    r = ref[(ref.index >= lo) & (ref.index < hi)]
    cur = weather.reindex(pd.date_range(start, periods=WEEK_H, freq="h"))
    return {f: drift.ks(r[f].to_numpy(float), cur[f].to_numpy(float) if f in cur else np.array([]))[0]
            for f in c.WEATHER_FEATURES}


def check_week(building_id: str, meter: str, site: str, start: pd.Timestamp, readings: np.ndarray,
               weather: Optional[pd.DataFrame], forecasts: Optional[np.ndarray], root: str = str(ROOT)) -> dict:
    """Scores and alerts of one building-meter week (alerts carry recommended_action; a single window has no previous
    weeks, so its streak is 1: never investigate_building, and the pooled error ratio is not computed here)."""
    t = thresholds(root)
    bt = t["building"].get(meter, {})
    if building_id not in bt.get("missing_run", {}):
        raise LiveError(404, f"{building_id} has no {meter} meter with drift thresholds")
    h1 = t["live"].get(meter, {}).get("h1_nmae", {}).get(building_id, float("nan"))
    bv = building_week_values(start, readings, forecasts, _daily(building_id, meter, root), h1)
    sv = site_week_values(start, site, weather, root)
    thr = meter_thresholds(meter, [building_id], [site], pooled=False, root=root)
    nan = float("nan")
    wk = {"seasonal": {"features": {f: {"ks_stat": nan, "psi": nan} for f in c.FEATURES}, "prediction_psi": nan, "error": nan},
          "bld": bv, "site": {site: sv} if sv else {}}
    alerts = R.week_alerts(meter, [building_id], wk, thr, nan)
    for a in alerts:
        a.pop("key", None)
        a["recommended_action"] = R.recommended_action(a, streak=1)
    b = {k: thr["building"][k][0] for k in thr["building"]}
    f = lambda x: None if x is None or not np.isfinite(x) else round(float(x), 4)  # noqa: E731
    w16, lo, hi = reference_span(start)
    return {
        "building_id": building_id, "meter": meter, "site_id": site, "window_start": start.to_pydatetime(),
        "window_end": (start + pd.Timedelta(hours=WEEK_H - 1)).to_pydatetime(), "rule": t["rule"],
        "reference": {"from": str(lo.date()), "to": str((hi - pd.Timedelta(days=1)).date()),
                      "note": "same calendar weeks of 2016 +-2 weeks"},
        "scores": {
            "level_ratio": f(np.exp(bv["level"][0])), "level_threshold_ratio": f(np.exp(b["level"])),
            "schedule_change": f(bv["schedule"][0]), "schedule_threshold": f(b["schedule"]),
            "error_ratio": f(bv["error"][0]), "error_threshold": f(b["error"]),
            "error_note": None if forecasts is not None else "not computed: send Model 2 t+1 h forecasts for the window",
            "stuck_hours": int(bv["stuck_value"][0]), "zero_run_hours": int(bv["zero_run"][0]),
            "missing_run_hours": int(bv["missing_run"][0]),
            "dq_thresholds_hours": {k: int(b[k]) for k in R.DQ_CHECKS},
            "dead_hours": int(bv["dead_hours"][0]), "dead_meter_min_hours": R.DEAD_MIN_HOURS,
            "site_weather_ks": {k: f(v) for k, v in sv.items()} if sv else None,
            "site_weather_thresholds": thr["site"].get(site),
            "site_weather_note": None if sv else "not computed: send the site weather for the window"},
        "alerts": alerts,
        "not_computed": "pooled meter-level detectors and the portfolio alert (they need every building of the meter)",
    }
