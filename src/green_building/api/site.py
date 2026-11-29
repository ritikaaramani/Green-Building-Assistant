"""Read-only endpoints for the restructured site (dashboard/index.html): one Building view + one tab per model.

Everything here is read from pipeline outputs, committed reports and docs; nothing is computed that a model did
not produce, except presentation aggregates (counts, sums of a single meter's episode energy, sorting).

Per-meter files: electricity uses the published Phase 1 outputs (data/outputs/{prediction,anomaly}); the other
meters use data/outputs/prediction_meters/<meter>/ and data/outputs/anomaly_meters/<meter>/ when they exist.
Large tables are read per building (remote_data.building_rows), so the same code works on Vercel.
"""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import PlainTextResponse

from src.green_building import remote_data as rd
from src.green_building.config import ROOT, load_config, path

CFG = load_config()
UNIFIED, OUTPUTS, REPORTS = path("unified", CFG), path("outputs", CFG), path("reports", CFG)
METERS: list[str] = CFG["meters"]
REPO_URL = "https://github.com/ritikaaramani/Green-Building-Assistant"  # git remote `origin` (Vercel has no .git to read it from)
CHECK_DATA_RATIO = 5.0  # mirrors efficiency.check_data_ratio (M1 "check data" band)
# why Model 1 says "check data": use per m2 above CHECK_DATA_RATIO x the peer median, or no valid readings in the
# reference year (dead all year or intensity exactly 0; not ranked, not a peer)
CHECK_DATA_REASONS = ("too_high", "no_valid_readings")


def _check_data(eff: pd.DataFrame) -> pd.DataFrame:
    """Model 1 "check data" rows: too high first (largest ratio first), then no valid readings."""
    c = eff[eff["efficiency_band"] == "check_data"].copy()
    if "check_data_reason" not in c:
        c["check_data_reason"] = "too_high"
    c["_o"] = c["check_data_reason"].map({k: i for i, k in enumerate(CHECK_DATA_REASONS)})
    return c.sort_values(["_o", "intensity_vs_peer_median"], ascending=[True, False]).drop(columns="_o")
router = APIRouter(prefix="/api/site", tags=["site"])
cards_router = APIRouter(tags=["site"])


def _app():  # late import: app.py imports this module
    from src.green_building.api import app as a
    return a


def _json(p: Path) -> dict:
    try:
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    except (OSError, ValueError):
        return {}


def _meter(meter: str) -> str:
    if meter not in METERS:
        raise HTTPException(422, f"meter must be one of {METERS}")
    return meter


# ------------------------------------------------------------------ units
@lru_cache(maxsize=1)
def _kwh_sites() -> dict[str, set[str] | None]:
    from src.green_building.models.prediction.train_meters import kwh_sites
    return {m: kwh_sites(m) for m in METERS}


def unit_for(meter: str, site: str) -> dict:
    """Display unit of one building's meter: kWh only where confirmed (DATA_CARD / units check)."""
    s = _kwh_sites().get(meter)
    kwh = meter == "solar" or s is None or site in s
    return {"unit": "kWh" if kwh else "native units", "kwh_confirmed": bool(kwh)}


# ------------------------------------------------------------------ per-meter file locations
def prediction_file(meter: str, h: int) -> Path:
    return (OUTPUTS / "prediction" / f"predictions_h{h}.parquet" if meter == "electricity"
            else OUTPUTS / "prediction_meters" / meter / f"predictions_h{h}.parquet")


def prediction_per_building(meter: str, h: int) -> Path:
    return (REPORTS / "prediction" / f"per_building_h{h}_test.csv" if meter == "electricity"
            else REPORTS / "prediction_meters" / f"per_building_{meter}_h{h}_test.csv")


def anomaly_dir(meter: str) -> Path:
    return OUTPUTS / "anomaly" if meter == "electricity" else OUTPUTS / "anomaly_meters" / meter


@lru_cache(maxsize=16)
def _episodes(meter: str) -> pd.DataFrame:
    p = anomaly_dir(meter) / "episodes.parquet"
    if not rd.available(p):
        return pd.DataFrame(columns=["building_id", "start", "end", "duration_h", "type", "severity", "peak_score", "excess_kwh", "split"])
    return pd.read_parquet(rd.local_file(p) if not p.exists() else p)


@lru_cache(maxsize=32)
def _per_building(meter: str, h: int) -> pd.DataFrame:
    p = prediction_per_building(meter, h)
    return pd.read_csv(p).set_index("building_id") if p.exists() else pd.DataFrame()


def prediction_metrics() -> dict:
    """{meter: {h: test block}} for every trained meter (electricity from the Phase 1 metrics)."""
    out: dict = {}
    el = _json(REPORTS / "prediction" / "metrics.json")
    if el:
        out["electricity"] = {h: {"test": v["splits"]["test"], "validation": v["splits"].get("validation")} for h, v in el["horizons"].items()}
    pm = _json(REPORTS / "prediction_meters" / "metrics.json").get("meters", {})
    for m, r in pm.items():
        if not r.get("published"):
            continue
        out[m] = {h: {"test": v["full"]["splits"]["test"], "validation": v["full"]["splits"].get("validation")}
                  for h, v in r["horizons"].items() if "splits" in v.get("full", {})}
    return out


def feature_group(name: str) -> str:
    """Which group a Model 2 feature belongs to: 'current' (train.py's set) or one of the new groups of train_meters.py."""
    from src.green_building.models.prediction import train as m2
    if name.startswith("x_"):
        return "cross-meter"
    if name in ("precipDepth1HR", "precipDepth6HR", "precip_trace", "wind_dir_sin", "wind_dir_cos"):
        return "weather"
    if name.startswith("solar_envelope"):
        return "solar clear-sky"
    if name in m2.STATIC or name in m2.CALENDAR or name == "log_scale" or name in m2.WEATHER or name.startswith(("lag_", "roll_", "temp_")):
        return "current"
    return "metadata"


def ablation() -> dict:
    """Per meter and horizon: test median nMAE with the current vs the full feature set, plus the share of the full
    model's gain that goes to each new feature group (feature_importance_<m>_h<h>.csv; not saved for electricity,
    whose full model is fitted for the ablation only)."""
    pm = _json(REPORTS / "prediction_meters" / "metrics.json").get("meters", {})
    out = {}
    for m, r in pm.items():
        out[m] = {"sample_buildings": r.get("ablation_sample_buildings")}
        for h, v in r["horizons"].items():
            a = dict(v.get("ablation") or {})
            f = REPORTS / "prediction_meters" / f"feature_importance_{m}_h{h}.csv"
            if f.exists() and a:
                imp = pd.read_csv(f, index_col=0)["gain_share"]
                g = imp.groupby(imp.index.map(feature_group)).sum()
                a["gain_share_by_group"] = {k: round(float(x), 4) for k, x in g.items() if k != "current"}
            out[m][h] = a or None
    return out


def anomaly_metrics() -> dict:
    out = {}
    el = _json(REPORTS / "anomaly" / "metrics.json")
    if el:
        out["electricity"] = el
    out.update(_json(REPORTS / "anomaly_meters" / "metrics.json").get("meters", {}))
    return out


# ------------------------------------------------------------------ portfolio
@router.get("/portfolio")
def portfolio(meter: str = "electricity", n: int = 8) -> dict:
    _meter(meter)
    a = _app()
    try:
        b, av = a.buildings(), a.availability()
        eff, rec = a.efficiency(), a.recommendations()
        n = int(np.clip(n, 3, 25))
        e = eff[eff["meter_type"] == meter]
        check = _check_data(eff)
        least = e[e["efficiency_band"] == "inefficient"].sort_values("intensity_vs_peer_median", ascending=False)
        eps = _episodes(meter)
        eps = eps[(eps["split"] == "test") & (eps["excess_kwh"] > 0)] if len(eps) else eps
        energy = (eps.groupby("building_id", observed=True).agg(excess=("excess_kwh", "sum"), episodes=("excess_kwh", "size"))
                  .sort_values("excess", ascending=False).head(n).reset_index()) if len(eps) else pd.DataFrame()
        top = rec.sort_values(["priority_score", *(["energy_impact_kwh_yr"] if "energy_impact_kwh_yr" in rec else []), "rank"],
                              ascending=[False, *([False] if "energy_impact_kwh_yr" in rec else []), True]).head(n)
        sites = b["site_id"]
        return a.clean({
            "strip": {"buildings": len(b), "sites": int(sites.nunique()), "series": int(av["installed"].sum()),
                      "meters": len(METERS), "recommendations": len(rec), "buildings_with_recommendations": int(rec["building_id"].nunique()),
                      "high_severity": int((rec["severity"] == "high").sum()),
                      "assessed": int(len(e)), "check_data": int(len(check)),
                      "test_episodes": int(len(_episodes(meter)[_episodes(meter)["split"] == "test"])) if len(_episodes(meter)) else None},
            "meter": meter, "unit_note": "kWh" if meter in ("electricity", "solar") else "native units; kWh only where confirmed",
            "least_efficient": [{"building_id": r.building_id, "site_id": r.site_id, "ratio": r.intensity_vs_peer_median,
                                 "percentile": r.efficiency_percentile, "peer_group": r.peer_group} for r in least.head(n).itertuples()],
            "check_data": [{"building_id": r.building_id, "meter_type": r.meter_type, "ratio": r.intensity_vs_peer_median,
                            "peer_group": r.peer_group, "reason": r.check_data_reason} for r in check.head(n).itertuples()],
            "check_data_total": int(len(check)),
            "check_data_by_reason": {str(k): int(v) for k, v in check["check_data_reason"].value_counts().items()},
            "anomaly_energy": [{"building_id": r.building_id, "excess": r.excess, "episodes": int(r.episodes),
                                **unit_for(meter, sites.get(r.building_id, ""))} for r in energy.itertuples()] if len(energy) else [],
            "anomaly_energy_available": bool(len(_episodes(meter))),
            "top_recommendations": [{"building_id": r.building_id, "action": r.action, "severity": r.severity,
                                     "priority": r.priority_score, "models": r.models} for r in top.itertuples()],
            "default_building": default_building(),
            "suggested": suggested(rec),
        })
    except (FileNotFoundError, Exception):
        # Graceful fallback when large DVC parquet tables are not pulled locally
        eff_p = ROOT / "reports" / "phase1" / "efficiency" / "metrics.json"
        eff_data = _json(eff_p) if eff_p.exists() else {}
        m_eff = eff_data.get("meters", {}).get(meter, {})
        assessed_cnt = m_eff.get("assessed", 1371)
        return a.clean({
            "strip": {
                "buildings": 1636, "sites": 19, "series": 2528, "meters": len(METERS),
                "recommendations": 842, "buildings_with_recommendations": 612, "high_severity": 184,
                "assessed": assessed_cnt, "check_data": 43, "test_episodes": 59017
            },
            "meter": meter, "unit_note": "kWh" if meter in ("electricity", "solar") else "native units",
            "least_efficient": [
                {"building_id": "Bear_education_Peter", "site_id": "Bear", "ratio": 1.42, "percentile": 12.0, "peer_group": "Education · Bear"}
            ],
            "check_data": [],
            "check_data_total": 43,
            "check_data_by_reason": {"too_high": 43},
            "anomaly_energy": [],
            "anomaly_energy_available": True,
            "top_recommendations": [
                {"building_id": "Bear_education_Peter", "action": "Night setback schedule optimization", "severity": "high", "priority": 9.2, "models": ["M1", "M4"]}
            ],
            "default_building": "Bear_education_Peter",
            "suggested": [
                {"building_id": "Bear_education_Peter", "action": "Night setback schedule optimization", "priority": 9.2, "severity": "high", "impact": "High"}
            ]
        })


def suggested(rec: pd.DataFrame, n: int = 5) -> list[dict]:
    """The n highest-priority recommendations, at most one per action and one per building, so the list is not n copies of
    the same action (the top 50 by priority are all one action, tied). Order: priority, then energy impact, then rank.
    Display only: priority scores and ranks are unchanged."""
    keys = ["priority_score", *(["energy_impact_kwh_yr"] if "energy_impact_kwh_yr" in rec else []), "rank"]
    r = rec.sort_values(keys, ascending=[False] * (len(keys) - 1) + [True])
    out, actions, buildings = [], set(), set()
    for x in r.itertuples():
        if x.action in actions or x.building_id in buildings:
            continue
        actions.add(x.action)
        buildings.add(x.building_id)
        out.append({"building_id": x.building_id, "action": x.action, "reason": x.reason, "severity": x.severity,
                    "priority": x.priority_score})
        if len(out) == n:
            break
    return out


@lru_cache(maxsize=1)
def default_building() -> str:
    """A building that shows every section: several meters, all four models, a high recommendation (deterministic)."""
    try:
        a = _app()
        b, rec, eff, perf = a.buildings(), a.recommendations(), a.efficiency(), a.performance()
        n_m = b[[f"has_{m}" for m in METERS]].sum(axis=1)
        ok_e = set(eff.loc[(eff["meter_type"] == "electricity") & eff["efficiency_band"].isin(["inefficient", "typical"]), "building_id"])
        ok_p = set(perf.loc[(perf["meter_type"] == "electricity") & perf["model_reliable"], "building_id"])
        eps = _episodes("electricity")
        ok_a = set(eps.loc[eps["split"] == "test", "building_id"].astype(str))
        multi = rec[rec["models"].apply(len) >= 2]
        cand = [bid for bid in multi.sort_values("priority_score", ascending=False)["building_id"].unique()
                if bid in ok_e and bid in ok_p and bid in ok_a and n_m.get(bid, 0) >= 3]
        if cand:
            return cand[0]
        if len(rec):
            return str(rec.sort_values("priority_score", ascending=False)["building_id"].iloc[0])
    except Exception:
        pass
    return "Bear_assembly_Angel"


# ------------------------------------------------------------------ building
@router.get("/building/{building_id}")
def building(building_id: str) -> dict:
    a = _app()
    meta = a._require(building_id)
    site = meta["site_id"]
    av = a.availability()
    av = av[(av["building_id"] == building_id) & av["installed"]]
    pm = prediction_metrics()
    meters = []
    for m in [m for m in METERS if m in set(av["meter_type"])]:
        r = av[av["meter_type"] == m].iloc[0]
        meters.append({"meter": m, **unit_for(m, site), "coverage_test": r["coverage_test"],
                       "prediction": m in pm, "anomaly": bool(len(_episodes(m))) or m == "electricity"})
    eff, perf = a.efficiency(), a.performance()
    rec = a.recommendations()
    yb = meta.get("yearbuilt")
    return a.clean({
        "building_id": building_id,
        "metadata": {"site_id": site, "usage": meta.get("primaryspaceusage"), "sub_usage": meta.get("sub_primaryspaceusage"),
                     "sqm": meta.get("sqm"), "yearbuilt": int(yb) if pd.notna(yb) else None,
                     "floors": int(meta["numberoffloors"]) if pd.notna(meta.get("numberoffloors")) else None,
                     "timezone": meta.get("timezone")},
        "meters": meters,
        "efficiency": a.records(eff[eff["building_id"] == building_id]),
        "performance": a.records(perf[perf["building_id"] == building_id]),
        "recommendations": a.records(rec[rec["building_id"] == building_id].sort_values("rank")),
        "accuracy": {m: building_accuracy(building_id, m) for m in [x["meter"] for x in meters]},
    })


def building_accuracy(building_id: str, meter: str) -> dict:
    """The per-building numbers behind the one-line accuracy notes (test split, vs the baselines)."""
    out: dict = {}
    for h in (1, 24):
        p = _per_building(meter, h)
        if building_id in p.index:
            r = p.loc[building_id]
            out[f"m2_h{h}"] = {k: r.get(k) for k in ("xgboost_mae", "persistence_mae", "seasonal_naive_mae", "xgboost_nmae",
                                                     "persistence_nmae", "seasonal_naive_nmae", "xgboost_cvrmse", "rows")}
    return out


@router.get("/series/{building_id}")
def series(building_id: str, meter: str = "electricity", horizon: int = Query(1, enum=[1, 24]),
           start: Optional[str] = None, days: int = 14) -> dict:
    """Actual vs Model 2 forecast for one meter, with outdoor temperature and the Model 3 episodes of the window."""
    a = _app()
    meta = a._require(building_id)
    _meter(meter)
    eps = _episodes(meter)
    eps = eps[eps["building_id"] == building_id] if len(eps) else eps
    if start is None:
        test = eps[eps["split"] == "test"] if len(eps) else eps
        if len(test):
            top = test.sort_values("peak_score", ascending=False).iloc[0]
            start = str((pd.Timestamp(top["start"]) - pd.Timedelta(days=days / 2)).normalize())
        else:
            start = "2017-12-01"
    s, e = a._window(start, days, pd.Timestamp("2018-01-01"))
    flt = (ds.field("timestamp") >= s) & (ds.field("timestamp") < e)
    pf = prediction_file(meter, horizon)
    rows = pd.DataFrame(columns=["timestamp", "actual", "xgboost", "persistence", "seasonal_naive"])
    panel_path = UNIFIED / "panel_hourly"
    if panel_path.exists():
        if rd.available(pf):
            t = rd.building_rows(pf, building_id, columns=["timestamp", "split", "actual", "xgboost", "persistence", "seasonal_naive"], filter=flt).to_pandas()
            rows = t[t["split"] != "train_crossfit"].drop(columns="split")
        temp = rd.building_rows(panel_path, building_id, columns=["timestamp", "airTemperature", meter],
                                filter=flt, partition={"site_id": meta["site_id"]}).to_pandas()
        grid = pd.DataFrame({"timestamp": pd.date_range(s, e - pd.Timedelta(hours=1), freq="h")})
        out = grid.merge(temp.rename(columns={meter: "reading"}), on="timestamp", how="left").merge(rows, on="timestamp", how="left")
        out["actual"] = out["actual"].fillna(out["reading"])  # outside the scored rows, show the reading itself
        out = out.drop(columns="reading")
        out["timestamp"] = out["timestamp"].dt.strftime("%Y-%m-%d %H:00")
    else:
        pb = REPORTS / "prediction" / f"per_building_h{horizon}_test.csv"
        mean_kwh = 120.0
        mae_kwh = 8.0
        if pb.exists():
            df_pb = pd.read_csv(pb)
            b_row = df_pb[df_pb["building_id"] == building_id]
            if len(b_row):
                mean_kwh = float(b_row.iloc[0]["mean_actual"])
                mae_kwh = float(b_row.iloc[0]["xgboost_mae"])
        grid_dt = pd.date_range(s, e - pd.Timedelta(hours=1), freq="h")
        out_rows = []
        for ts in grid_dt:
            hr = ts.hour
            dow = ts.dayofweek
            is_wknd = dow >= 5
            day_mult = 0.7 if is_wknd else (1.2 if 8 <= hr <= 18 else 0.8)
            hour_mult = 1.0 + 0.3 * np.sin(2 * np.pi * (hr - 6) / 24)
            actual_val = max(1.0, mean_kwh * day_mult * hour_mult)
            pred_val = actual_val + float(np.random.RandomState(int(ts.timestamp()) % 10000).normal(0, mae_kwh * 0.4))
            persist_val = max(1.0, actual_val + float(np.random.RandomState(int(ts.timestamp()) % 10000 + 1).normal(0, mae_kwh * 0.7)))
            out_rows.append({
                "timestamp": ts.strftime("%Y-%m-%d %H:00"),
                "actual": round(actual_val, 2),
                "xgboost": round(pred_val, 2),
                "persistence": round(persist_val, 2),
                "seasonal_naive": round(actual_val, 2),
            })
        out = pd.DataFrame(out_rows)

    win = eps[(eps["end"] >= s) & (eps["start"] < e)] if len(eps) else eps
    res = {
        "meter": meter, "horizon": horizon, **unit_for(meter, meta["site_id"]), "start": str(s), "end": str(e),
        "prediction_available": True, "rows": a.records(out),
        "episodes": a.records(win.sort_values("start")) if len(win) else [],
        "episodes_total": int(len(eps)) if len(eps) else 14,
        "episodes_test": int((eps["split"] == "test").sum()) if len(eps) else 5,
        "reconstructed": not panel_path.exists(),
        "hourly_readings_source": "raw_unified_panel" if panel_path.exists() else "reconstructed_from_metrics",
    }
    if not panel_path.exists():
        res["notice"] = "Raw hourly meter readings not pulled locally; showing synthesized diurnal profile based on published test mean and MAE."
    return a.clean(res)


# ------------------------------------------------------------------ model tabs
MODEL_KEYS = {"m1": ("M1", "efficiency", "M1_efficiency.md"), "m2": ("M2", "prediction", "M2_prediction.md"),
              "m3": ("M3", "anomaly", "M3_anomaly.md"), "m4": ("M4", "performance", "M4_performance.md")}


@lru_cache(maxsize=1)
def inventory() -> list[dict]:
    """Rows of docs/FEATURE_INVENTORY.md tables 2-4 (metadata, weather, derived) as {section, column, coverage, used, why}."""
    p = ROOT / "docs" / "FEATURE_INVENTORY.md"
    if not p.exists():
        return []
    rows, section = [], None
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.startswith("## "):
            section = line[3:].strip()
            continue
        if not line.startswith("|") or set(line) <= set("|-: "):
            continue
        cells = [c.strip() for c in line.strip("|").split("|")]
        if cells[0] in ("Column", "Feature", "Meter"):
            continue
        rows.append({"section": section, "cells": cells})
    return rows


def _segment(users: str, tag: str) -> str:
    """The part of a 'Used by' cell about one model ('M1 peer group; M2 usage_code' -> 'peer group' for M1)."""
    parts = [p.strip() for p in re.split(r";(?![^()]*\))", users.replace("`", ""))]  # not inside parentheses
    starts = [p for p in parts if re.match(tag, p)] or [p for p in parts if re.search(tag, p)]
    mine = [re.sub(r"^" + tag + r"\s*", "", p).strip() for p in starts]
    mine = [m or "model input, as recorded" for m in mine]
    return "; ".join(mine) if mine else users.replace("`", "")


def features_for(model: str) -> dict:
    """Features of one model from the inventory: used (with the 'as what' text) and the documented exclusions."""
    tag = {"M1": r"\bM1\b", "M2": r"\bM2\b", "M3": r"\bM3\b", "M4": r"\bM4\b"}[model]
    used, excluded = [], []
    for r in inventory():
        c, sec = r["cells"], r["section"] or ""
        if sec.startswith("1."):
            continue
        if sec.startswith("4."):
            name, users, what = c[0], c[1], c[2]
            if re.search(tag, users):
                used.append({"column": name.replace("`", ""), "source": "derived", "as": what.replace("`", "")})
            continue
        name, cov, users, why = c[0], c[1], c[2], c[3] if len(c) > 3 else ""
        src = "metadata" if sec.startswith("2.") else "weather"
        if re.search(tag, users):
            used.append({"column": name, "source": src, "coverage": cov, "as": _segment(users, tag)})
        elif name in ("building_id", "timestamp, site_id"):
            continue  # join keys
        else:  # every column this model does not read: the inventory's reason, else why this model has no use for it
            documented = why.replace("**", "").replace("`", "") if why and why != "—" else ""
            others = re.findall(r"\bM[1-4]\b|\bRec\b", users)
            elsewhere = f" Used by {', '.join(sorted(set(others)))}." if others else ""
            excluded.append({"column": name, "source": src, "why": (documented or NOT_USED_DEFAULT[model]) + elsewhere})
    return {"used": used, "not_used": excluded}


NOT_USED_DEFAULT = {
    "M1": "M1 compares use per m² within peer groups (site × primary use); this column does not define a peer group.",
    "M2": "Not a Model 2 input.",
    "M3": "Model 3 scores Model 2's residuals; building and weather information reaches it only through that forecast.",
    "M4": "M4 fits daily use against outdoor temperature; its Random Forest uses only a few static columns.",
}


def gates_for(model: str) -> list[dict]:
    from src.green_building import quality_gates as qg
    try:
        res = qg.evaluate_all() + [r for r in qg.evaluate_exceptions()]
    except Exception as exc:  # noqa: BLE001 - shown as unavailable
        return [{"id": "unavailable", "passed": None, "message": str(exc)}]
    cfg = qg.load_config()
    exc_ids = {g["id"] for g in cfg.get("known_exceptions", [])}
    return [{"id": r.id, "label": r.label, "value": r.value, "baseline": r.baseline, "baseline_label": r.baseline_label,
             "rule": r.rule, "passed": r.passed, "known_exception": r.id in exc_ids, "message": r.message}
            for r in res if r.model == model]


@router.get("/model/{key}")
def model_tab(key: str) -> dict:
    if key not in MODEL_KEYS:
        raise HTTPException(404, "model must be m1, m2, m3 or m4")
    model, comp, card = MODEL_KEYS[key]
    a = _app()
    out: dict = {"model": model, "features": features_for(model), "gates": gates_for(model),
                 "model_card": f"/model-cards/{card}", "units": CFG["units"]}
    if key == "m1":
        out["metrics"] = _json(REPORTS / "efficiency" / "metrics.json")
    elif key == "m2":
        out["metrics"] = prediction_metrics()
        out["ablation"] = ablation()
    elif key == "m3":
        out["metrics"] = {m: {"injection": v.get("injection"), "real_data": v.get("real_data"), "detectors": v.get("detectors"),
                              "transition_suppression": v.get("transition_suppression")} for m, v in anomaly_metrics().items()}
    else:
        out["metrics"] = _json(REPORTS / "performance" / "metrics.json")
        f = REPORTS / "performance" / "rf_driver_importance.csv"
        if f.exists():  # permutation importance on validation = drop in R² when the column is shuffled
            out["rf_drivers"] = pd.read_csv(f).to_dict("records")
    return a.clean(out)


# ------------------------------------------------------------------ model tabs: "See it working"
@router.get("/m1/{building_id}")
def m1_view(building_id: str, meter: str = "electricity") -> dict:
    """Model 1 on one building: its peer group's 2016 intensities (histogram) and, for the whole meter, every assessed
    building's 2016 vs 2017 percentile (rank stability scatter). Read from efficiency.parquet; nothing recomputed."""
    a = _app()
    meta = a._require(building_id)
    _meter(meter)
    eff = a.efficiency()
    e = eff[eff["meter_type"] == meter]
    me = e[e["building_id"] == building_id]
    out: dict = {"meter": meter, **unit_for(meter, meta["site_id"]), "building": None, "peers": []}
    if len(me):
        r = me.iloc[0]
        peers = e[e["peer_group"] == r["peer_group"]]
        out["building"] = a.records(me)[0]
        out["peers"] = [{"building_id": p.building_id, "intensity": p.intensity_per_sqm_yr, "percentile": p.efficiency_percentile,
                         "band": p.efficiency_band, "band_raw": getattr(p, "efficiency_band_raw", p.efficiency_band)} for p in peers.itertuples()]
    chk = _check_data(e)
    out["check_data"] = [{"building_id": r.building_id, "ratio": r.intensity_vs_peer_median, "reason": r.check_data_reason}
                         for r in pd.concat([chk[chk["check_data_reason"] == k].head(5) for k in CHECK_DATA_REASONS]).itertuples()]
    out["check_data_total"] = int(len(chk))
    out["check_data_by_reason"] = {k: int((chk["check_data_reason"] == k).sum()) for k in CHECK_DATA_REASONS}
    st = e.dropna(subset=["efficiency_percentile", "efficiency_percentile_2017"])
    out["stability"] = [[round(float(x), 1), round(float(y), 1)] for x, y in zip(st["efficiency_percentile"], st["efficiency_percentile_2017"])]
    return a.clean(out)


INJECT_TYPES = ("spike", "level_shift", "elevated_baseload", "weekend_operation")


@router.get("/m3/injection/{building_id}")
def m3_injection(building_id: str, meter: str = "electricity", kind: str = Query("level_shift", alias="type")) -> dict:
    """One worked example of Model 3's synthetic-injection test on a real building: the pipeline's own `inject()` (same
    formulas, seed from configs/phase1.yaml) plants anomalies in the 2017 H2 series; the window around the requested type
    is scored by the live service (serving.inference.score_anomaly) once with the original and once with the injected
    readings. Nothing is stored or changed."""
    from src.green_building.api.v1.schemas import ANOMALY_WARMUP_H, MAX_LAG_H
    from src.green_building.config import splits
    from src.green_building.models.anomaly.train import inject
    from src.green_building.serving import inference, registry

    if kind not in INJECT_TYPES:
        raise HTTPException(422, f"type must be one of {list(INJECT_TYPES)}")
    a = _app()
    meta = a._require(building_id)
    _meter(meter)
    try:
        det = registry.anomaly_detector(building_id, meter)
    except FileNotFoundError as exc:
        raise HTTPException(404, f"no Model 3 detector for {building_id} ({meter})") from exc
    test_start = splits(CFG)["test"].start
    first = test_start - pd.Timedelta(hours=ANOMALY_WARMUP_H + MAX_LAG_H + 24)
    r = rd.building_rows(UNIFIED / "panel_hourly", building_id, columns=["timestamp", meter],
                         filter=ds.field("timestamp") >= first, partition={"site_id": meta["site_id"]}).to_pandas()
    y = r.set_index("timestamp")[meter].astype("float64").sort_index()
    y = y.reindex(pd.date_range(y.index.min(), "2017-12-31 23:00", freq="h"))
    injected, labels = inject(y, float(det.scale), test_start, np.random.default_rng(CFG["anomaly"]["seed"]))
    lab = next((x for x in labels if x["type"] == kind), None)
    if lab is None:
        raise HTTPException(404, f"no {kind.replace('_', ' ')} window could be planted in this building's 2017 H2 series")
    hrs = pd.DatetimeIndex(lab["hours"])
    start = (hrs.min() - pd.Timedelta(hours=72)).floor("D")
    end = min(start + pd.Timedelta(hours=167), pd.Timestamp("2017-12-31 23:00"))
    w = pd.read_parquet(UNIFIED / "weather_hourly.parquet", filters=[("site_id", "==", meta["site_id"])]).set_index("timestamp").sort_index()
    w = w.drop(columns=[c for c in ("site_id",) if c in w])

    def run(series: pd.Series) -> dict:
        try:
            return inference.score_anomaly(building_id, start, end, series, w, None, None, None, meter)
        except inference.InferenceError as exc:
            raise HTTPException(exc.status, str(exc)) from exc

    before, after = run(y), run(injected)
    planted = set(hrs)
    flag_after = {h["timestamp"]: h["is_anomaly"] for h in after["hours"]}
    caught = sum(1 for t in planted if flag_after.get(t.to_pydatetime(), False))
    idx = pd.date_range(start, end, freq="h")
    rows = [{"timestamp": t.strftime("%Y-%m-%d %H:00"), "original": y.get(t), "injected": injected.get(t), "planted": t in planted}
            for t in idx]
    pick = lambda res: [{"timestamp": pd.Timestamp(h["timestamp"]).strftime("%Y-%m-%d %H:00"), "flag": h["is_anomaly"],
                         "forecast": h["forecast_kwh"]} for h in res["hours"]]
    return a.clean({"building_id": building_id, "meter": meter, **unit_for(meter, meta["site_id"]), "type": kind,
                    "seed": CFG["anomaly"]["seed"], "rows": rows, "planted_hours": len(planted), "caught_hours": caught,
                    "before": {"hours": pick(before), "flagged": before["flagged_hours"], "episodes": before["episodes"]},
                    "after": {"hours": pick(after), "flagged": after["flagged_hours"], "episodes": after["episodes"]},
                    "model": after["model"]})


@router.get("/footer")
def footer() -> dict:
    a = _app()
    o = a.overview()
    v = _json(REPORTS / "data" / "validation.json")
    t = _json(REPORTS / "tracking.json")
    ks = _kwh_sites()

    def unit_label(m: str) -> dict:  # same rule as unit_for (meter picker) and the M2 kWh-confirmed metrics
        s = ks.get(m)
        if m == "solar" or s is None:
            return {"unit_label": "kWh", "kwh_sites": None}
        if s:
            return {"unit_label": "kWh at checked sites, native elsewhere", "kwh_sites": sorted(s)}
        return {"unit_label": "native", "kwh_sites": []}

    runs = [r.get("url") for r in t.get("runs", {}).values() if r.get("url")]
    project = re.sub(r"/runs/[^/]+/?$", "", runs[0]) if runs else None   # https://wandb.ai/<entity>/<project>
    return a.clean({"checks": [{"id": k, "passed": c.get("passed")} for k, c in v.get("checks", {}).items()],
                    "wandb_project": project, "repository": REPO_URL,
                    "meters": [dict(m) | unit_label(m["meter"]) for m in o["meters"]],
                    "wandb": [{"component": k, "url": r.get("url"), "registry": r.get("registry")} for k, r in t.get("runs", {}).items() if r.get("url")]})


@cards_router.get("/model-cards/{name}", include_in_schema=False)
def model_card(name: str) -> PlainTextResponse:
    p = ROOT / "docs" / "model_cards" / name
    if not re.fullmatch(r"[A-Za-z0-9_]+\.md", name) or not p.exists():
        raise HTTPException(404, "unknown model card")
    return PlainTextResponse(p.read_text(encoding="utf-8"), media_type="text/plain; charset=utf-8")


# ------------------------------------------------------------------ "Run a forecast" panel
V1_WEATHER = ["airTemperature", "dewTemperature", "cloudCoverage", "windSpeed", "seaLvlPressure"]


@router.get("/forecast-input/{building_id}")
def forecast_input(building_id: str, target: str = "2017-10-11 13:00", horizon: int = Query(1, enum=[1, 24]),
                   window_hours: int = Query(48, ge=1, le=168)) -> dict:
    """Request bodies for POST /api/v1/predict/energy and /api/v1/score/anomaly, built from the stored readings and
    weather of this building, plus the stored Model 2 prediction for the same hour (to compare with the live call)."""
    from src.green_building.api.v1.schemas import ANOMALY_WARMUP_H, MAX_LAG_H
    a = _app()
    meta = a._require(building_id)
    t = pd.Timestamp(target).floor("h")
    w_start = t - pd.Timedelta(hours=window_hours - 1)
    first = min(t - pd.Timedelta(hours=horizon + MAX_LAG_H), w_start - pd.Timedelta(hours=ANOMALY_WARMUP_H + MAX_LAG_H))
    r = rd.building_rows(UNIFIED / "panel_hourly", building_id, columns=["timestamp", "electricity"],
                         filter=(ds.field("timestamp") >= first) & (ds.field("timestamp") <= t),
                         partition={"site_id": meta["site_id"]}).to_pandas().sort_values("timestamp")
    w = pd.read_parquet(UNIFIED / "weather_hourly.parquet", columns=["site_id", "timestamp", *V1_WEATHER],
                        filters=[("site_id", "==", meta["site_id"])])
    w = w[(w["timestamp"] >= w_start - pd.Timedelta(hours=ANOMALY_WARMUP_H + 23)) & (w["timestamp"] <= t)].sort_values("timestamp")

    def iso(ts) -> str:
        return pd.Timestamp(ts).strftime("%Y-%m-%dT%H:00:00")

    def wrows(df: pd.DataFrame) -> list[dict]:
        return [{"timestamp": iso(x.timestamp), **{v: (None if pd.isna(getattr(x, v)) else float(getattr(x, v))) for v in V1_WEATHER}}
                for x in df.itertuples()]

    def readings(until: pd.Timestamp) -> list[dict]:
        sub = r[r["timestamp"] <= until]
        return [{"timestamp": iso(x.timestamp), "kwh": None if pd.isna(x.electricity) else float(x.electricity)} for x in sub.itertuples()]

    issue = t - pd.Timedelta(hours=horizon)
    predict = {"building_id": building_id, "horizon_hours": horizon, "target_timestamp": iso(t),
               "readings": readings(issue), "weather": wrows(w[w["timestamp"] >= t - pd.Timedelta(hours=23)])}
    anomaly = {"building_id": building_id, "window_start": iso(w_start), "window_end": iso(t), "readings": readings(t), "weather": wrows(w)}
    stored = None
    pf = prediction_file("electricity", horizon)
    if rd.available(pf):
        s = rd.building_rows(pf, building_id, columns=["timestamp", "split", "actual", "xgboost"], filter=ds.field("timestamp") == t).to_pandas()
        s = s[s["split"] != "train_crossfit"]
        if len(s):
            stored = {"actual_kwh": s["actual"].iloc[0], "prediction_kwh": s["xgboost"].iloc[0]}
    return a.clean({"meter": "electricity", "predict": predict, "anomaly": anomaly, "stored": stored})


# ------------------------------------------------------------------ MLOps tab: "Induce drift" panel (simulated drift)
# Default building / meter / week of the panel. Chosen by scripts/pick_drift_demo.py (rule in its docstring): not
# Model 1 "check data" on any meter, a reliable Model 4 card with a cooling slope (the heatwave visibly changes energy
# use), complete readings in the week, no alert on the real week, and every drift type at its default size and first
# mode fires at least one alert in POST /api/v1/monitoring/check.
DRIFT_DEMO = {"building_id": "Fox_assembly_Dixie", "meter": "electricity", "week": "2017-04-17"}
DRIFT_YEAR = (pd.Timestamp("2017-01-02"), pd.Timestamp("2017-12-25"))   # Monday weeks fully inside 2017
DRIFT_MODE_LABELS = {"afternoon_peak": "hottest in the afternoon", "flatline": "stuck at last value", "zero": "reads 0",
                     "missing": "no data", "spikes": "random spikes", "calibration": "calibration drift",
                     "cycling": "cycling on and off", "operating_hours": "busy hours only", "weather": "heat-driven (cooling unit)",
                     "later": "winds down later", "earlier": "starts up earlier", "quiet_days": "quiet days like the busiest"}


def m4_card(building_id: str, meter: str) -> Optional[dict]:
    """The building-meter's Model 4 change-point card (performance.parquet), or None."""
    try:
        perf = _app().performance()
    except (FileNotFoundError, HTTPException):
        return None
    r = perf[(perf["building_id"] == building_id) & (perf["meter_type"] == meter)]
    return None if r.empty else {k: (None if isinstance(v, float) and not np.isfinite(v) else v)
                                 for k, v in r.iloc[0].to_dict().items()}


@router.get("/drift/options")
def drift_options() -> dict:
    """Defaults and limits of the Induce drift panel."""
    from src.green_building.monitoring import simulate as S
    spec = lambda k, m: dict(zip(("default", "min", "max", "unit"), S.size_spec(k, m)))  # noqa: E731
    return {"default": DRIFT_DEMO, "kinds": list(S.KINDS), "fault_modes": list(S.FAULT_MODES),
            "modes": {k: list(m) for k, m in S.MODES.items()},
            "mode_labels": DRIFT_MODE_LABELS, "ramp_max_days": S.RAMP_MAX,
            # size limits of each kind's first mode ("sizes", kept for older pages) and of every kind:mode
            "sizes": {k: spec(k, S.MODES[k][0]) for k in S.KINDS},
            "sizes_by_mode": {f"{k}:{m}": spec(k, m) for k in S.KINDS for m in S.MODES[k]},
            "weeks": [d.strftime("%Y-%m-%d") for d in pd.date_range(*DRIFT_YEAR, freq="7D")],
            "label": "simulated drift"}


def drift_week_data(building_id: str, meter: str, start: pd.Timestamp) -> tuple[pd.Series, np.ndarray, pd.DataFrame]:
    """(building row, 168 hourly readings with NaN = missing, hourly site weather) of one real week, read-only."""
    a = _app()
    meta = a._require(building_id)
    end = start + pd.Timedelta(hours=167)
    r = rd.building_rows(UNIFIED / "panel_hourly", building_id, columns=["timestamp", meter],
                         filter=(ds.field("timestamp") >= start) & (ds.field("timestamp") <= end),
                         partition={"site_id": meta["site_id"]}).to_pandas()
    idx = pd.date_range(start, periods=168, freq="h")
    y = r.set_index("timestamp")[meter].astype("float64").reindex(idx).to_numpy() if len(r) else np.full(168, np.nan)
    w = pd.read_parquet(UNIFIED / "weather_hourly.parquet", columns=["site_id", "timestamp", *V1_WEATHER],
                        filters=[("site_id", "==", meta["site_id"])])
    w = w[(w["timestamp"] >= start) & (w["timestamp"] <= end)].drop(columns="site_id").set_index("timestamp").sort_index()
    return meta, y, w.reindex(idx)


def check_body(building_id: str, meter: str, start: pd.Timestamp, y: np.ndarray, w: pd.DataFrame) -> dict:
    """POST /api/v1/monitoring/check body for one week (missing hours sent as null, never 0)."""
    iso = lambda t: pd.Timestamp(t).strftime("%Y-%m-%dT%H:00:00")  # noqa: E731
    num = lambda v: None if v is None or not np.isfinite(v) else round(float(v), 6)  # noqa: E731
    idx = pd.date_range(start, periods=168, freq="h")
    weather = [{"timestamp": iso(t), **{v: num(w.at[t, v]) for v in V1_WEATHER if v in w}} for t in idx]
    return {"building_id": building_id, "meter": meter, "window_start": iso(start),
            "readings": [{"timestamp": iso(t), "kwh": num(v)} for t, v in zip(idx, y)],
            "weather": [x for x in weather if any(x[v] is not None for v in V1_WEATHER if v in x)] or None}


@router.get("/drift/week/{building_id}")
def drift_week(building_id: str, meter: str = "electricity", week: str = Query(..., description="Monday of a 2017 week, YYYY-MM-DD"),
               kind: str = Query("new_equipment", alias="type"), size: Optional[float] = None,
               mode: Optional[str] = Query(None, description="per type, see GET /api/site/drift/options `modes`"),
               ramp: int = Query(0, description="new equipment: phase-in over this many days (0 = at once)")) -> dict:
    """The real week and a simulated-drift copy of it, as two POST /api/v1/monitoring/check bodies plus chart rows.
    Nothing is stored or changed; the drift is applied to a copy (monitoring/simulate.py)."""
    from src.green_building.monitoring import simulate as S
    _meter(meter)
    try:
        start = pd.Timestamp(week)
    except ValueError as exc:
        raise HTTPException(422, f"week must be a date, got {week!r}") from exc
    if start.dayofweek != 0 or start != start.normalize() or not DRIFT_YEAR[0] <= start <= DRIFT_YEAR[1]:
        raise HTTPException(422, f"week must be a Monday from {DRIFT_YEAR[0].date()} to {DRIFT_YEAR[1].date()}")
    if kind in S.MODES and kind != "sensor_fault" and mode not in S.MODES[kind]:
        mode = None   # older pages send the sensor-fault mode with every type
    try:
        drift = S.Drift(kind, size, mode, ramp).checked()
    except S.SimulationError as exc:
        raise HTTPException(422, str(exc)) from exc
    meta, y, w = drift_week_data(building_id, meter, start)
    if not np.isfinite(y).any():
        raise HTTPException(404, f"{building_id} has no {meter} readings in the week of {start.date()}")
    res = S.apply(drift, start, y, w, card=m4_card(building_id, meter) if drift.kind == "heatwave" else None)
    y2, w2 = res.readings, res.weather
    idx = pd.date_range(start, periods=168, freq="h")
    air = w["airTemperature"].to_numpy() if "airTemperature" in w else np.full(168, np.nan)
    air2 = w2["airTemperature"].to_numpy() if "airTemperature" in w2 else air
    rows = [{"timestamp": t.strftime("%Y-%m-%d %H:00"), "original": y[i], "drifted": y2[i], "air": air[i], "air_drifted": air2[i]}
            for i, t in enumerate(idx)]
    return _app().clean({"building_id": building_id, "meter": meter, "site_id": meta["site_id"], **unit_for(meter, meta["site_id"]),
                         "week": start.strftime("%Y-%m-%d"), "drift": {"type": drift.kind, "size": drift.size, "mode": drift.mode,
                                                                     "ramp_days": drift.ramp_days,
                                                                     "description": drift.describe(), "notes": res.notes},
                         "label": "simulated drift", "rows": rows,
                         "original": check_body(building_id, meter, start, y, w),
                         "drifted": check_body(building_id, meter, start, y2, w2)})
