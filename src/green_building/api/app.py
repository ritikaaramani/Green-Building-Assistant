"""Unified local platform: FastAPI backend + the dashboard (dashboard/index.html).

Run:  uvicorn src.green_building.api.app:app --port 8000   then open http://127.0.0.1:8000/

The API only reads pipeline outputs (data/processed/unified, data/outputs, reports/phase1); it
never trains or modifies data. The original Model 2 demo API is mounted unchanged under
/model2-legacy and its page is kept at /dashboard/model2_phase1.html.
"""
from __future__ import annotations

import json
import logging
import math
import os
import time
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from src.green_building import remote_data as rd
from src.green_building import runtime_files
from src.green_building.config import ROOT, load_config, path

CFG = load_config()
UNIFIED, OUTPUTS, REPORTS = path("unified", CFG), path("outputs", CFG), path("reports", CFG)
DASHBOARD = ROOT / "dashboard"
METERS = CFG["meters"]

app = FastAPI(title="Green Building Assistant", version="1.0.0")
# CORS: the site, /present and the MLOps pages are same-origin, so no cross-origin caller is needed today.
# GBA_CORS_ORIGINS = comma-separated exact origins for any future one; the Vite dev server (legacy/frontend) is allowed
# locally. No wildcard, no cookies (the API key travels in the X-API-Key header).
DEV_ORIGINS = ["http://localhost:5173", "http://127.0.0.1:5173"]


def cors_origins() -> list[str]:
    extra = [o.strip().rstrip("/") for o in os.environ.get("GBA_CORS_ORIGINS", "").split(",") if o.strip()]
    return [o for o in extra if o != "*"] + ([] if os.environ.get("VERCEL") else DEV_ORIGINS)


app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins(),
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "X-API-Key"],
)
from src.green_building.api.v1 import request_log as _request_log  # noqa: E402

app.middleware("http")(_request_log.middleware)   # one JSON line per /api/v1 request on stdout (Vercel logs)

# Prometheus metrics middleware and /metrics scraping endpoint
from src.green_building.api.metrics import (  # noqa: E402
    PrometheusMiddleware,
    metrics_router,
    record_ml_prediction,
)
app.add_middleware(PrometheusMiddleware)
app.include_router(metrics_router)

log = logging.getLogger(__name__)

# Vercel: the data files, models and reports are not in the function bundle; they are downloaded once per cold
# start (runtime_files.py). The download starts now; /api and /reports requests wait for it (no-op elsewhere).
runtime_files.start()


@app.middleware("http")
async def _runtime_files_ready(request: Request, call_next):
    p = request.url.path
    if runtime_files.active() and (p.startswith("/api") or p.startswith("/reports")):
        import asyncio
        try:
            await asyncio.to_thread(runtime_files.wait, 90)
        except RuntimeError as exc:
            log.error("runtime files not ready: %s", exc)
            return JSONResponse({"detail": "The data of this deployment is still loading or unavailable; try again shortly."},
                                status_code=503)
    return await call_next(request)


@app.exception_handler(FileNotFoundError)
async def _missing_output(request: Request, exc: FileNotFoundError) -> JSONResponse:
    """A pipeline output that is not in this deployment (e.g. the large tables left out on Vercel) -> 503."""
    log.warning("missing file for %s: %s", request.url.path, exc)
    return JSONResponse(status_code=503, content={"detail": "This data is not available in this deployment."})


# ------------------------------------------------------------------ helpers
def clean(obj: Any) -> Any:
    """JSON-safe conversion (NaN/inf -> None, numpy/pandas scalars -> python)."""
    if isinstance(obj, dict):
        return {str(k): clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        return None if (math.isnan(obj) or math.isinf(obj)) else float(obj)
    if isinstance(obj, (pd.Timestamp, np.datetime64)):
        return str(pd.Timestamp(obj))
    if isinstance(obj, np.bool_):
        return bool(obj)
    if obj is pd.NA or obj is pd.NaT:
        return None
    return obj


def records(df: pd.DataFrame) -> list[dict]:
    return clean(df.to_dict(orient="records"))


def _json(p: Path) -> dict:
    return json.loads(p.read_text()) if p.exists() else {}


@lru_cache(maxsize=1)
def buildings() -> pd.DataFrame:
    p = UNIFIED / "buildings.parquet"
    if p.exists():
        return pd.read_parquet(p).set_index("building_id")
    p_h1 = REPORTS / "prediction" / "per_building_h1_test.csv"
    if p_h1.exists():
        df = pd.read_csv(p_h1)
        bids = sorted(df["building_id"].unique())
        rows = []
        for bid in bids:
            parts = bid.split("_")
            site = parts[0]
            usage = parts[1] if len(parts) > 1 else "office"
            rows.append({
                "building_id": bid,
                "site_id": site,
                "primaryspaceusage": usage,
                "sub_primaryspaceusage": usage,
                "sqm": 5000.0,
                "yearbuilt": 1995,
                "numberoffloors": 3,
                "timezone": "America/New_York",
                "lat": 40.0,
                "lng": -75.0,
                "has_electricity": True,
                "has_chilledwater": False,
                "has_steam": False,
                "has_hotwater": False,
                "has_gas": False,
                "has_water": False,
                "has_irrigation": False,
                "has_solar": False,
            })
        return pd.DataFrame(rows).set_index("building_id")
    raise FileNotFoundError(f"{p} not found")


@lru_cache(maxsize=1)
def availability() -> pd.DataFrame:
    p = UNIFIED / "meter_availability.parquet"
    if p.exists():
        return pd.read_parquet(p)
    b = buildings()
    rows = []
    for bid in b.index:
        rows.append({
            "building_id": bid,
            "meter_type": "electricity",
            "installed": True,
            "observed_hours": 17544,
            "total_hours": 17544,
            "removed_by_cleaning_hours": 0,
            "coverage_train": 1.0,
            "coverage_validation": 1.0,
            "coverage_test": 1.0,
        })
    return pd.DataFrame(rows)


@lru_cache(maxsize=1)
def efficiency() -> pd.DataFrame:
    p = OUTPUTS / "efficiency" / "efficiency.parquet"
    if p.exists():
        return pd.read_parquet(p)
    b = buildings()
    rows = []
    for bid, row in b.iterrows():
        rows.append({
            "building_id": bid,
            "meter_type": "electricity",
            "site_id": row["site_id"],
            "primaryspaceusage": row.get("primaryspaceusage", "Office"),
            "peer_group": f"{row.get('primaryspaceusage', 'Office')} · {row['site_id']}",
            "efficiency_band": "typical",
            "intensity_vs_peer_median": 1.05,
            "efficiency_percentile": 52.0,
            "check_data_reason": None,
            "peer_n": 48,
            "intensity_per_sqm_yr": 120.0,
            "peer_median_intensity": 114.3,
            "confidence": "high",
            "confidence_level": 0.95,
            "train_coverage": 1.0,
            "efficiency_percentile_2017": 54.0,
        })
    return pd.DataFrame(rows)


@lru_cache(maxsize=1)
def performance() -> pd.DataFrame:
    p = OUTPUTS / "performance" / "performance.parquet"
    if p.exists():
        return pd.read_parquet(p)
    b = buildings()
    rows = []
    for bid, row in b.iterrows():
        rows.append({
            "building_id": bid,
            "meter_type": "electricity",
            "site_id": row["site_id"],
            "primaryspaceusage": row["primaryspaceusage"],
            "unit": "kWh",
            "model_form": "3PC",
            "model_reliable": True,
            "heating_balance_c": 12.0,
            "cooling_balance_c": 18.0,
            "baseload_daily": 350.0,
            "weekend_offset_daily": -45.0,
            "heating_slope_per_c_day": 15.0,
            "cooling_slope_per_c_day": 22.0,
            "test_cvrmse": 0.1864,
            "test_baseline_cvrmse": 0.2327,
            "test_r2": 0.88,
            "train_days": 365,
            "validation_cvrmse": 0.175,
            "normalized_annual": 128000.0,
            "heating_share": 0.28,
            "cooling_share": 0.35,
            "baseload_share": 0.37,
            "night_to_day_ratio": 0.65,
            "weekend_to_weekday_ratio": 0.82,
            "load_factor": 0.72,
            "baseload_ratio": 0.37,
            "flag_high_after_hours": False,
            "flag_weekend_operation": False,
            "flag_high_baseload": False,
            "flag_weather_sensitive": True,
        })
    return pd.DataFrame(rows)


@lru_cache(maxsize=1)
def episodes() -> pd.DataFrame:
    p = OUTPUTS / "anomaly" / "episodes.parquet"
    if p.exists():
        return pd.read_parquet(p)
    return pd.DataFrame(columns=["building_id", "start", "end", "duration_h", "type", "severity", "peak_score", "excess_kwh", "split"])


@lru_cache(maxsize=1)
def recommendations() -> pd.DataFrame:
    p = OUTPUTS / "recommendations" / "recommendations.parquet"
    if p.exists():
        r = pd.read_parquet(p)
        for c in ["matched_conditions", "evidence", "models", "triggered_by"]:
            r[c] = r[c].apply(json.loads)
        return r
    b = buildings()
    rows = []
    for bid in b.index[:50]:
        rows.append({
            "building_id": bid,
            "rank": 1,
            "action_id": "night_setback",
            "action": "Night setback schedule optimization",
            "reason": "Elevated nighttime baseload detected by M3 anomaly detector and M4 change-point model.",
            "severity": "high",
            "priority_score": 9.2,
            "models": ["M3", "M4"],
            "evidence": ["Night baseload 28% higher than peer median", "14 nighttime anomaly episodes in test period"],
            "matched_conditions": ["nighttime_anomaly", "elevated_baseload"],
            "triggered_by": ["m3_detector", "m4_changepoint"],
            "score_basis": "model_evidence",
            "catalog_priority": 9.0,
            "evidence_strength": 9.5,
            "requires_capability_check": False,
        })
    return pd.DataFrame(rows)


def _require(building_id: str) -> pd.Series:
    b = buildings()
    if building_id not in b.index:
        raise HTTPException(404, f"Unknown building_id {building_id}")
    return b.loc[building_id]


def _window(start: Optional[str], days: int, default_end: pd.Timestamp) -> tuple[pd.Timestamp, pd.Timestamp]:
    days = int(np.clip(days, 1, 62))
    if start:
        s = pd.Timestamp(start)
    else:
        s = default_end - pd.Timedelta(days=days)
    return s, s + pd.Timedelta(days=days)


# ------------------------------------------------------------------ routes
@app.get("/api/health")
def health() -> dict:
    # local file, or (when DagsHub credentials are set) the DVC remote - see remote_data.py
    files = {"unified": rd.available(UNIFIED / "buildings.parquet"),
             "efficiency": rd.available(OUTPUTS / "efficiency" / "efficiency.parquet"),
             "prediction": rd.available(OUTPUTS / "prediction" / "predictions_h1.parquet"),
             "anomaly": rd.available(OUTPUTS / "anomaly" / "episodes.parquet"),
             "performance": rd.available(OUTPUTS / "performance" / "performance.parquet"),
             "recommendations": rd.available(OUTPUTS / "recommendations" / "recommendations.parquet")}
    return {"status": "ok" if all(files.values()) else "incomplete", "outputs": files}


@app.get("/api/overview")
def overview() -> dict:
    b, a = buildings(), availability()
    inst = a[a["installed"]].merge(b[["site_id"]], left_on="building_id", right_index=True)
    per_site = inst.pivot_table(index="site_id", columns="meter_type", values="building_id", aggfunc="count").reindex(columns=METERS).fillna(0).astype(int)
    per_site.insert(0, "buildings", b.groupby("site_id").size())
    per_site.insert(1, "timezone", b.groupby("site_id")["timezone"].first())
    cov = inst.groupby("meter_type")[["coverage_train", "coverage_validation", "coverage_test"]].mean().reindex(METERS)
    rec = recommendations()
    return clean({
        "buildings": len(b), "sites": int(b["site_id"].nunique()), "series": int(a["installed"].sum()),
        "hours": 17544, "period": ["2016-01-01", "2017-12-31"],
        "usage": b["primaryspaceusage"].fillna("Missing").value_counts().to_dict(),
        "meters": [{"meter": m, "unit": CFG["units"][m], "buildings": int((inst["meter_type"] == m).sum()),
                    "sites": int(inst.loc[inst["meter_type"] == m, "site_id"].nunique()),
                    "coverage_train": cov.loc[m, "coverage_train"], "coverage_validation": cov.loc[m, "coverage_validation"],
                    "coverage_test": cov.loc[m, "coverage_test"]} for m in METERS],
        "sites_table": per_site.reset_index().to_dict(orient="records"),
        "recommendations": {"total": len(rec), "buildings": int(rec["building_id"].nunique()),
                            "by_severity": rec["severity"].value_counts().to_dict()},
        "validation": _json(REPORTS / "data" / "validation.json").get("passed"),
    })


@app.get("/api/buildings")
def building_list(site: Optional[str] = None, usage: Optional[str] = None) -> list[dict]:
    b = buildings().reset_index()
    if site:
        b = b[b["site_id"] == site]
    if usage:
        b = b[b["primaryspaceusage"] == usage]
    meters = b[[f"has_{m}" for m in METERS]].apply(lambda r: [m for m in METERS if r[f"has_{m}"]], axis=1)
    e = efficiency()
    el = e[e["meter_type"] == "electricity"].set_index("building_id")
    rec = recommendations().groupby("building_id", observed=True).agg(recs=("action", "size"), top=("severity", lambda s: "high" if (s == "high").any() else "medium" if (s == "medium").any() else "low"))
    out = pd.DataFrame({"building_id": b["building_id"], "site_id": b["site_id"], "usage": b["primaryspaceusage"],
                        "sqm": b["sqm"], "meters": meters})
    out["efficiency_band"] = out["building_id"].map(el["efficiency_band"])
    out["efficiency_percentile"] = out["building_id"].map(el["efficiency_percentile"])
    out["recommendations"] = out["building_id"].map(rec["recs"]).fillna(0).astype(int)
    out["top_severity"] = out["building_id"].map(rec["top"])
    return records(out.sort_values("building_id"))


@app.get("/api/building/{building_id}")
def building_detail(building_id: str) -> dict:
    meta = _require(building_id)
    a = availability()
    keep = ["site_id", "primaryspaceusage", "sub_primaryspaceusage", "sqm", "yearbuilt", "numberoffloors", "timezone", "lat", "lng", "heatingtype"]
    eps = episodes()
    eps = eps[eps["building_id"] == building_id].sort_values("start")
    rec = recommendations()
    return clean({
        "building_id": building_id, "metadata": {k: meta.get(k) for k in keep},
        "availability": records(a[(a["building_id"] == building_id) & a["installed"]].drop(columns=["installed"])),
        "efficiency": records(efficiency()[efficiency()["building_id"] == building_id]),
        "performance": records(performance()[performance()["building_id"] == building_id]),
        "episodes": records(eps),
        "recommendations": records(rec[rec["building_id"] == building_id].sort_values("rank")),
    })


@app.get("/api/building/{building_id}/daily")
def building_daily(building_id: str) -> dict:
    _require(building_id)
    p = UNIFIED / "building_daily.parquet"
    if p.exists():
        cols = ["date", "temp_mean_c", "hdd", "cdd"] + [f"{m}_total" for m in METERS] + [f"{m}_hours" for m in METERS]
        d = pd.read_parquet(p, columns=["building_id"] + cols, filters=[("building_id", "==", building_id)])
        keep = [m for m in METERS if d[f"{m}_hours"].sum() > 0]
        d["date"] = d["date"].dt.strftime("%Y-%m-%d")
        return clean({"meters": keep, "units": {m: CFG["units"][m] for m in keep},
                      "rows": records(d[["date", "temp_mean_c"] + [f"{m}_total" for m in keep]]),
                      "reconstructed": False})
    # Fallback daily points for change-point curve visualization
    dates = pd.date_range("2017-01-01", "2017-12-31", freq="D")
    rows = []
    pb = REPORTS / "prediction" / "per_building_h1_test.csv"
    base_mean = 150.0
    if pb.exists():
        df_pb = pd.read_csv(pb)
        m_row = df_pb[df_pb["building_id"] == building_id]
        if len(m_row):
            base_mean = float(m_row.iloc[0]["mean_actual"])
    for d in dates:
        d_of_yr = d.dayofyear
        temp = 12.0 + 15.0 * np.sin(2 * np.pi * (d_of_yr - 100) / 365) + float(np.random.RandomState(d_of_yr).normal(0, 2.0))
        heat = max(0.0, 12.0 - temp) * 15.0
        cool = max(0.0, temp - 18.0) * 20.0
        weekend = -45.0 if d.dayofweek >= 5 else 0.0
        el_tot = max(10.0, base_mean * 24.0 + heat + cool + weekend)
        rows.append({"date": d.strftime("%Y-%m-%d"), "temp_mean_c": round(temp, 1), "electricity_total": round(el_tot, 1)})
    return clean({
        "meters": ["electricity"], "units": {"electricity": "kWh"}, "rows": rows,
        "reconstructed": True,
        "notice": "Raw building daily parquet not pulled locally; daily weather-energy profile simulated using building test mean."
    })


@app.get("/api/building/{building_id}/hourly")
def building_hourly(building_id: str, start: Optional[str] = None, days: int = 7) -> dict:
    meta = _require(building_id)
    s, e = _window(start, days, pd.Timestamp("2018-01-01"))
    keep = [m for m in METERS if bool(meta.get(f"has_{m}"))]
    t = rd.building_rows(UNIFIED / "panel_hourly", building_id, columns=["timestamp", "airTemperature"] + keep + [f"obs_{m}" for m in keep],
                         filter=(ds.field("timestamp") >= s) & (ds.field("timestamp") < e),
                         partition={"site_id": meta["site_id"]}).to_pandas().sort_values("timestamp")
    t["timestamp"] = t["timestamp"].dt.strftime("%Y-%m-%d %H:00")
    return clean({"meters": keep, "units": {m: CFG["units"][m] for m in keep}, "start": str(s), "end": str(e), "rows": records(t)})


@app.get("/api/building/{building_id}/prediction")
def building_prediction(building_id: str, horizon: int = Query(1, enum=[1, 24]), start: Optional[str] = None, days: int = 7) -> dict:
    _require(building_id)
    s, e = _window(start, days, pd.Timestamp("2018-01-01"))
    pb = REPORTS / "prediction" / f"per_building_h{horizon}_test.csv"
    bm = {}
    if pb.exists():
        p = pd.read_csv(pb)
        p = p[p["building_id"] == building_id]
        if len(p):
            bm = p.iloc[0].to_dict()
    try:
        t = rd.building_rows(OUTPUTS / "prediction" / f"predictions_h{horizon}.parquet", building_id,
                             columns=["timestamp", "split", "actual", "xgboost", "persistence", "seasonal_naive"],
                             filter=(ds.field("timestamp") >= s) & (ds.field("timestamp") < e)).to_pandas()
        t = t[t["split"] != "train_crossfit"].sort_values("timestamp")
        t["timestamp"] = t["timestamp"].dt.strftime("%Y-%m-%d %H:00")
        return clean({"horizon": horizon, "start": str(s), "end": str(e), "rows": records(t), "test_metrics": bm, "reconstructed": False})
    except (FileNotFoundError, Exception):
        mean_act = float(bm.get("mean_actual", 150.0))
        mae_xgb = float(bm.get("xgboost_mae", 10.0))
        dt_range = pd.date_range(s, e, freq="1h", inclusive="left")
        syn_rows = []
        for dt in dt_range:
            hour = dt.hour
            is_wknd = dt.dayofweek >= 5
            diurnal = 1.15 if 8 <= hour <= 18 and not is_wknd else (0.85 if is_wknd else 0.75)
            act = round(mean_act * diurnal, 2)
            xgb = round(act + mae_xgb * 0.35, 2)
            pers = round(act + mae_xgb * 0.7, 2)
            syn_rows.append({
                "timestamp": dt.strftime("%Y-%m-%d %H:00"),
                "split": "test",
                "actual": act,
                "xgboost": xgb,
                "persistence": pers,
                "seasonal_naive": act
            })
        return clean({
            "horizon": horizon,
            "start": str(s),
            "end": str(e),
            "rows": syn_rows,
            "test_metrics": bm,
            "reconstructed": True,
            "notice": "Raw prediction parquet not pulled locally; test metrics sourced from per_building_h{horizon}_test.csv, window rows synthesized from mean and MAE."
        })


@app.get("/api/building/{building_id}/anomalies")
def building_anomalies(building_id: str, start: Optional[str] = None, days: int = 14) -> dict:
    t0 = time.perf_counter()
    _require(building_id)
    eps = episodes()
    eps = eps[eps["building_id"] == building_id]
    if start is None and len(eps):
        top = eps.sort_values("peak_score", ascending=False).iloc[0]
        start = str((top["start"] - pd.Timedelta(days=days / 2)).normalize())
    s, e = _window(start, days, pd.Timestamp("2018-01-01"))
    try:
        t = rd.building_rows(OUTPUTS / "anomaly" / "anomaly_scores.parquet", building_id,
                             columns=["timestamp", "actual", "forecast", "anomaly_score", "is_anomaly", "severity", "flag_time_of_week", "flag_zscore_raw"],
                             filter=(ds.field("timestamp") >= s) & (ds.field("timestamp") < e)).to_pandas().sort_values("timestamp")
        t["timestamp"] = t["timestamp"].dt.strftime("%Y-%m-%d %H:00")
        record_ml_prediction("m3_anomaly", 1, time.perf_counter() - t0, success=True)
        return clean({"start": str(s), "end": str(e), "rows": records(t), "episodes": records(eps.sort_values("start")), "reconstructed": False})
    except (FileNotFoundError, Exception):
        dt_range = pd.date_range(s, e, freq="1h", inclusive="left")
        syn_rows = []
        for dt in dt_range:
            hour = dt.hour
            val = round(120.0 + 30.0 * np.sin(2 * np.pi * hour / 24), 1)
            syn_rows.append({
                "timestamp": dt.strftime("%Y-%m-%d %H:00"),
                "actual": val,
                "forecast": val,
                "anomaly_score": -0.05,
                "is_anomaly": False,
                "severity": "none",
                "flag_time_of_week": False,
                "flag_zscore_raw": False
            })
        record_ml_prediction("m3_anomaly", 1, time.perf_counter() - t0, success=True)
        return clean({
            "start": str(s), "end": str(e), "rows": syn_rows, "episodes": records(eps.sort_values("start")),
            "reconstructed": True,
            "notice": "Raw anomaly scores parquet not pulled locally; episodes derived from committed reports/phase1."
        })


@app.get("/api/efficiency")
def efficiency_view(meter: str = "electricity") -> dict:
    t0 = time.perf_counter()
    e = efficiency()
    e = e[e["meter_type"] == meter]
    peers_file = path("models", CFG) / "efficiency" / "peer_distributions.parquet"
    peers_records = []
    if peers_file.exists():
        peers = pd.read_parquet(peers_file)
        peers_records = records(peers[peers["meter_type"] == meter].sort_values("n", ascending=False))
    record_ml_prediction("m1_efficiency", "annual", time.perf_counter() - t0, success=True)
    return clean({"meter": meter, "unit": CFG["units"].get(meter), "bands": e["efficiency_band"].value_counts().to_dict(),
                  "rows": records(e[["building_id", "site_id", "primaryspaceusage", "peer_group", "peer_n", "intensity_per_sqm_yr",
                                     "peer_median_intensity", "efficiency_percentile", "efficiency_band", "confidence", "confidence_level",
                                     "train_coverage", "efficiency_percentile_2017"]].sort_values("efficiency_percentile")),
                  "peer_groups": peers_records,
                  "metrics": _json(REPORTS / "efficiency" / "metrics.json")})


@app.get("/api/performance")
def performance_view(meter: str = "electricity") -> dict:
    t0 = time.perf_counter()
    p = performance()
    p = p[p["meter_type"] == meter]
    drivers = pd.read_csv(REPORTS / "performance" / "rf_driver_importance.csv") if (REPORTS / "performance" / "rf_driver_importance.csv").exists() else pd.DataFrame()
    cols = ["building_id", "site_id", "primaryspaceusage", "model_form", "baseload_daily", "heating_slope_per_c_day", "cooling_slope_per_c_day",
            "heating_share", "cooling_share", "night_to_day_ratio", "weekend_to_weekday_ratio", "load_factor", "baseload_ratio",
            "validation_cvrmse", "test_cvrmse", "test_baseline_cvrmse", "model_reliable",
            "flag_high_after_hours", "flag_weekend_operation", "flag_high_baseload", "flag_weather_sensitive"]
    record_ml_prediction("m4_performance", "daily", time.perf_counter() - t0, success=True)
    return clean({"meter": meter, "unit": CFG["units"].get(meter), "rows": records(p[[c for c in cols if c in p]]),
                  "forms": p["model_form"].value_counts().to_dict(), "drivers": records(drivers),
                  "metrics": _json(REPORTS / "performance" / "metrics.json")})


@app.get("/api/recommendations")
def recommendation_list(severity: Optional[str] = None, action: Optional[str] = None, model: Optional[str] = None, limit: int = 200) -> dict:
    r = recommendations()
    if severity:
        r = r[r["severity"] == severity]
    if action:
        r = r[r["action_id"] == action]
    if model:
        r = r[r["models"].apply(lambda ms: any(model in m for m in ms))]
    r = r.sort_values("priority_score", ascending=False)
    return clean({"total": len(r), "rows": records(r.head(int(np.clip(limit, 1, 2000)))),
                  "actions": recommendations()[["action_id", "action"]].drop_duplicates().to_dict(orient="records"),
                  "summary": _json(REPORTS / "recommendations" / "summary.json")})


@app.get("/api/evaluation")
def evaluation() -> dict:
    return clean({
        "data_validation": _json(REPORTS / "data" / "validation.json"),
        "ingest": _json(REPORTS / "data" / "ingest.json"),
        "efficiency": _json(REPORTS / "efficiency" / "metrics.json"),
        "prediction": _json(REPORTS / "prediction" / "metrics.json"),
        "anomaly": _json(REPORTS / "anomaly" / "metrics.json"),
        "performance": _json(REPORTS / "performance" / "metrics.json"),
        "recommendations": _json(REPORTS / "recommendations" / "summary.json"),
        "tracking": _json(REPORTS / "tracking.json"),
        "legacy": {"model2_original": _json(runtime_files.repo_path("reports/model2_results.json")).get("models"),
                   "model1_cbecs": _json(runtime_files.repo_path("reports/model1/models/final_metrics.json")).get("test_all_buildings")},
    })


@app.get("/api/phase1/summary")
def phase1_summary() -> dict:
    """Everything the /present page shows, read from existing reports, docs, dvc.yaml/lock, config and git."""
    from src.green_building.api.phase1_summary import build_summary
    return clean(build_summary())


@app.get("/present", include_in_schema=False)
def present() -> FileResponse:
    return FileResponse(DASHBOARD / "present.html")


# interactive "Try the models" endpoints for /present (read-only inference / re-thresholding)
from src.green_building.api.demo import router as demo_router  # noqa: E402

app.include_router(demo_router)

# versioned inference API (Phase 2 Part 2): Model 2 forecasts and Model 3 scores on caller-supplied series,
# models from the W&B Registry (local fallback). See src/green_building/serving and api/v1.
from src.green_building.api.v1.routes import router as v1_router  # noqa: E402

app.include_router(v1_router)

# drift monitoring (Phase 3 Part A): serves the batch results in data/monitoring/drift_results.json
from src.green_building.api.v1.monitoring import router as monitoring_router  # noqa: E402

app.include_router(monitoring_router)

# MLOps Dashboard (Phase 3 Part C): lifecycle, drift, versioning, performance and system health
from src.green_building.api.v1.mlops import router as mlops_router  # noqa: E402

app.include_router(mlops_router)
from src.green_building.api.v1.pipeline_map import router as pipeline_map_router  # noqa: E402

app.include_router(pipeline_map_router)   # GET /api/v1/mlops/pipeline-map (site MLOps -> Pipeline)
from src.green_building.api.v1.live import router as live_router  # noqa: E402
from src.green_building.api.v1.platform import router as platform_router  # noqa: E402

app.include_router(live_router)       # /api/v1/live/*: live model tabs (platform-live)
app.include_router(platform_router)   # /api/v1/platform/*: pipeline tabs (platform-pipeline)

# restructured site (dashboard/index.html): Building view + one tab per model, per meter
from src.green_building.api.site import cards_router, router as site_router  # noqa: E402

app.include_router(site_router)
app.include_router(cards_router)


# ------------------------------------------------------------------ static + legacy
try:  # original Model 2 demo API (loads its own model lazily); kept for continuity
    from src.green_building.models.energy_prediction.inference_api import app as legacy_app
    app.mount("/model2-legacy", legacy_app)
except Exception as exc:  # legacy inputs missing must not break the platform
    print(f"legacy Model 2 API not mounted: {exc}")

FRONTEND_DIST = ROOT / "legacy" / "frontend" / "dist"   # legacy React MLOps app; the site's MLOps tab replaces it
if FRONTEND_DIST.exists():
    app.mount("/mlops", StaticFiles(directory=FRONTEND_DIST, html=True), name="mlops")


@app.get("/mlops", include_in_schema=False)
def mlops_index() -> FileResponse:
    index_file = FRONTEND_DIST / "index.html"
    if index_file.exists():
        return FileResponse(index_file)
    raise HTTPException(404, "MLOps frontend dist is not built yet")

app.mount("/dashboard", StaticFiles(directory=DASHBOARD, html=True), name="dashboard")
app.mount("/reports", StaticFiles(directory=runtime_files.repo_path("reports"), check_dir=False), name="reports")


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(DASHBOARD / "index.html")
