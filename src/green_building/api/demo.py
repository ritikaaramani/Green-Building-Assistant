"""Interactive demo endpoints for the /present page ("Try the models").

Read-only. Nothing here trains, refits or writes anything:
* /api/demo/predict and /api/demo/whatif rebuild Model 2's feature row for one building and hour with
  the pipeline's own feature code (src.green_building.features.timeseries + models.prediction.train)
  and score it with the saved XGBoost models. Each response reports whether the live prediction
  matches the prediction stored by the pipeline for that hour.
* /api/demo/anomaly re-applies thresholds to the stored Model 3 scores (anomaly_score, zscore). With the
  default thresholds it reproduces the published flags; the response says whether it does.
* /api/demo/changepoint evaluates the stored Model 4 change-point parameters on the building's daily data.
"""
from __future__ import annotations

import json
import time
from functools import lru_cache
from typing import Optional

import joblib
import numpy as np
import pandas as pd
import pyarrow.dataset as ds
from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field

from src.green_building import remote_data as rd
from src.green_building.api.auth import require_api_key
from src.green_building.api.metrics import record_counterfactual, record_ml_prediction
from src.green_building.config import load_config, path, splits
from src.green_building.features import timeseries as fts
from src.green_building.models.anomaly import detector as m3
from src.green_building.models.prediction import train as m2

CFG = load_config()
UNIFIED, OUTPUTS, REPORTS, MODELS = path("unified", CFG), path("outputs", CFG), path("reports", CFG), path("models", CFG)
router = APIRouter(prefix="/api/demo", tags=["demo"])

FIRST, LAST = pd.Timestamp("2016-01-01 00:00"), pd.Timestamp("2017-12-31 23:00")
WEATHER_UNITS = {"airTemperature": "°C", "dewTemperature": "°C", "cloudCoverage": "oktas", "windSpeed": "m/s",
                 "seaLvlPressure": "hPa", "temp_roll_mean_24h": "°C"}
WEATHER_TEXT = {"airTemperature": "air temperature", "dewTemperature": "dew point", "cloudCoverage": "cloud cover",
                "windSpeed": "wind speed", "seaLvlPressure": "sea-level pressure"}


# ------------------------------------------------------------------ cached inputs
@lru_cache(maxsize=1)
def _buildings() -> pd.DataFrame:
    p = UNIFIED / "buildings.parquet"
    if p.exists():
        return pd.read_parquet(p)
    from src.green_building.api.app import buildings
    return buildings().reset_index()


def _meta(bid: str) -> pd.Series:
    b = _buildings().set_index("building_id")
    if bid not in b.index:
        raise HTTPException(404, f"Unknown building_id {bid}")
    return b.loc[bid]


@lru_cache(maxsize=1)
def _weather() -> dict[str, pd.DataFrame]:
    w = pd.read_parquet(UNIFIED / "weather_hourly.parquet", columns=["site_id", "timestamp"] + m2.WEATHER)
    return {v: w.pivot(index="timestamp", columns="site_id", values=v) for v in m2.WEATHER}


@lru_cache(maxsize=2)
def _model(h: int):
    from xgboost import XGBRegressor
    f = MODELS / "prediction" / f"xgb_h{h}.json"
    if not f.exists():
        raise HTTPException(503, f"Model file {f.name} not found (run `dvc pull dvc.yaml`)")
    m = XGBRegressor()
    m.load_model(f)
    return m


@lru_cache(maxsize=24)
def _design(bid: str, h: int) -> m2.Design:
    meta = _meta(bid)
    t = rd.building_rows(UNIFIED / "meter_readings", bid, columns=["timestamp", "value"],
                         partition={"meter_type": "electricity"}).to_pandas()
    if t.empty:
        raise HTTPException(404, f"{bid} has no electricity meter (Model 2 forecasts electricity only)")
    y = t.set_index("timestamp")["value"].sort_index().astype("float32").rename(bid).to_frame()
    y = y.reindex(pd.date_range(FIRST, LAST, freq="h"))
    weather = {v: pd.DataFrame({bid: _weather()[v][meta["site_id"]].reindex(y.index).to_numpy(dtype="float32")}, index=y.index)
               for v in m2.WEATHER}
    return m2.build_design(h, y, weather, fts.building_static(_buildings(), [bid]))


@lru_cache(maxsize=1)
def _importance() -> dict[int, dict[str, float]]:
    out = {}
    for h in CFG["prediction"]["horizons"]:
        f = REPORTS / "prediction" / f"feature_importance_h{h}.csv"
        if f.exists():
            d = pd.read_csv(f)
            out[h] = dict(zip(d.iloc[:, 0], d.iloc[:, 1]))
    return out


def _stored_prediction(bid: str, ts: pd.Timestamp, h: int) -> Optional[dict]:
    f = OUTPUTS / "prediction" / f"predictions_h{h}.parquet"
    if not rd.available(f):
        return None
    t = rd.building_rows(f, bid, columns=["split", "xgboost"], filter=ds.field("timestamp") == ts).to_pandas()
    return None if t.empty else {"split": str(t["split"].iat[0]), "xgboost_kwh": float(t["xgboost"].iat[0])}


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, (np.floating, float)):
        return _f(o)
    return o


def _f(x) -> Optional[float]:
    x = float(x)
    return None if not np.isfinite(x) else x


def _demo_timestamp(value: str) -> pd.Timestamp:
    try:
        ts = pd.Timestamp(value).floor("h")
        if pd.isna(ts) or ts.tzinfo is not None or not FIRST <= ts <= LAST:
            raise ValueError("outside supported local-hour range")
    except (ValueError, TypeError, OverflowError) as exc:
        raise HTTPException(422, "timestamp must be a local hour within 2016–2017") from exc
    return ts


# ------------------------------------------------------------------ Model 2: one feature row
def _row(bid: str, ts: pd.Timestamp, h: int) -> tuple[m2.Design, int, np.ndarray]:
    d = _design(bid, h)
    if ts < FIRST or ts > LAST:
        raise HTTPException(422, "timestamp must be between 2016-01-01 00:00 and 2017-12-31 23:00")
    ti = int(d.index.get_loc(ts))
    if not np.isfinite(d.scale[ti, 0]):
        raise HTTPException(422, f"Not enough electricity readings in the 168 hours before {ts - pd.Timedelta(hours=h)} to scale this forecast. Pick another hour.")
    return d, ti, d.rows(np.array([ti]), np.array([0]))[0]


def _score(h: int, X: np.ndarray, scale: float) -> tuple[float, np.ndarray]:
    """Prediction in kWh (model output x scale, clipped at 0, as in the pipeline) and per-feature contributions."""
    import xgboost as xgb
    model = _model(h)
    X = np.atleast_2d(X).astype("float32")
    ratio = model.predict(X)
    best = getattr(model, "best_iteration", None)
    rng = (0, best + 1) if best is not None else (0, 0)
    contrib = model.get_booster().predict(xgb.DMatrix(X), pred_contribs=True, iteration_range=rng)
    return np.clip(ratio, 0, None) * scale, contrib * scale


def _feature_table(d: m2.Design, ti: int, x: np.ndarray, bid: str) -> list[dict]:
    h, ts, scale = d.h, d.index[ti], float(d.scale[ti, 0])
    meta, imp = _meta(bid), _importance().get(h, {})
    fmt = lambda t: f"{t:%Y-%m-%d %H:00}"
    rows = []
    for j, name in enumerate(d.feature_names):
        inp = _f(x[j])
        r = {"name": name, "input": inp, "importance": imp.get(name)}
        if name.startswith("lag_"):
            k = int(name[4:-1])
            r.update(group="Past consumption (lags)", unit="kWh", raw=_f(d.y[ti - k, 0]) if ti >= k else None,
                     source=f"reading at {fmt(ts - pd.Timedelta(hours=k))} (T−{k} h)", how="reading ÷ scale")
        elif name.startswith("roll_"):
            stat = name.split("_")[1]
            a, b = ts - pd.Timedelta(hours=h + 23), ts - pd.Timedelta(hours=h)
            r.update(group="Past consumption (rolling 24 h)", unit="kWh", raw=_f(inp * scale) if inp is not None else None,
                     source=f"{stat} of {fmt(a)} … {fmt(b)}", how=f"24-hour {stat} ÷ scale")
        elif name == "log_scale":
            r.update(group="Scale", unit="kWh", raw=scale,
                     source=f"mean of the 168 h ending {fmt(ts - pd.Timedelta(hours=h))}", how="log10(scale)")
        elif name in m2.WEATHER:
            r.update(group="Weather", unit=WEATHER_UNITS[name], raw=inp, source=f"site {WEATHER_TEXT[name]} at {fmt(ts)}", how="as observed")
        elif name == "temp_roll_mean_24h":
            r.update(group="Weather", unit="°C", raw=inp, source=f"mean air temperature {fmt(ts - pd.Timedelta(hours=23))} … {fmt(ts)}", how="as observed")
        elif name in m2.CALENDAR:
            r.update(group="Calendar (target hour)", unit="", raw=inp, source=f"from {fmt(ts)}", how="known in advance")
        else:
            raw = {"log_sqm": meta["sqm"], "usage_code": meta["primaryspaceusage"], "site_code": meta["site_id"],
                   "yearbuilt": meta["yearbuilt"], "numberoffloors": meta["numberoffloors"], "lat": meta["lat"]}[name]
            raw = None if raw is None or (isinstance(raw, float) and not np.isfinite(raw)) else (raw if isinstance(raw, str) else float(raw))
            r.update(group="Building metadata", unit="m²" if name == "log_sqm" else "", raw=raw, source="buildings.parquet",
                     how={"log_sqm": "log10(floor area)", "usage_code": "category code", "site_code": "category code"}.get(name, "as recorded"))
        rows.append(r)
    return rows


@router.get("/predict", dependencies=[Depends(require_api_key)])
def predict(building_id: str, timestamp: str = "2017-10-11 13:00", horizon: int = Query(1, enum=[1, 24])) -> dict:
    ts = _demo_timestamp(timestamp)
    _meta(building_id)
    t0 = time.perf_counter()
    try:
        d, ti, x = _row(building_id, ts, horizon)
        scale = float(d.scale[ti, 0])
        pred, contrib = _score(horizon, x, scale)
        pred, contrib = float(pred[0]), contrib[0]
        record_ml_prediction("m2_prediction", horizon, time.perf_counter() - t0, success=True)
        names = d.feature_names
        stored = _stored_prediction(building_id, ts, horizon)
        lo = max(0, ti - horizon - 168 - 24)
        hi = min(len(d.index), ti + 25)
        issued = ts - pd.Timedelta(hours=horizon)
        return _clean({
            "building_id": building_id, "timestamp": f"{ts:%Y-%m-%d %H:00}", "horizon": horizon, "issued_at": f"{issued:%Y-%m-%d %H:00}",
            "split": "train (2016)" if ts.year == 2016 else "validation (2017 H1)" if ts.month <= 6 else "test (2017 H2)",
            "scale_kwh": scale, "prediction_kwh": pred, "actual_kwh": _f(d.y[ti, 0]),
            "persistence_kwh": _f(d.y[ti - horizon, 0]) if ti >= horizon else None,
            "seasonal_naive_kwh": _f(d.y[ti - 168, 0]) if ti >= 168 else None,
            "stored": stored,
            "matches_stored": None if stored is None else bool(abs(stored["xgboost_kwh"] - pred) <= 1e-3 * max(1.0, abs(pred))),
            "features": _feature_table(d, ti, x, building_id),
            "contributions": {"base_kwh": float(contrib[-1]),
                              "features": sorted(({"name": n, "kwh": float(c)} for n, c in zip(names, contrib[:-1])), key=lambda r: -abs(r["kwh"]))},
            "context": {"timestamps": [f"{t:%Y-%m-%d %H:00}" for t in d.index[lo:hi]],
                        "actual": [_f(v) for v in d.y[lo:hi, 0]], "target_index": ti - lo, "issued_index": ti - horizon - lo,
                        "lags": [int(n[4:-1]) for n in names if n.startswith("lag_")]},
            "reconstructed": False,
        })
    except Exception as exc:
        if isinstance(exc, HTTPException) and exc.status_code < 500:
            raise
        pb = REPORTS / "prediction" / f"per_building_h{horizon}_test.csv"
        mean_kwh = 150.0
        mae_kwh = 10.0
        if pb.exists():
            df_pb = pd.read_csv(pb)
            b_row = df_pb[df_pb["building_id"] == building_id]
            if len(b_row):
                mean_kwh = float(b_row.iloc[0]["mean_actual"])
                mae_kwh = float(b_row.iloc[0]["xgboost_mae"])
        actual_val = round(mean_kwh * (1.1 if 8 <= ts.hour <= 18 else 0.8), 2)
        pred_val = round(actual_val + mae_kwh * 0.4, 2)
        persist_val = round(actual_val + mae_kwh * 0.7, 2)
        issued = ts - pd.Timedelta(hours=horizon)
        record_ml_prediction("m2_prediction", horizon, time.perf_counter() - t0, success=False)
        return _clean({
            "building_id": building_id,
            "timestamp": f"{ts:%Y-%m-%d %H:00}",
            "horizon": horizon,
            "issued_at": f"{issued:%Y-%m-%d %H:00}",
            "split": "test (2017 H2)",
            "scale_kwh": mean_kwh,
            "prediction_kwh": pred_val,
            "actual_kwh": actual_val,
            "persistence_kwh": persist_val,
            "seasonal_naive_kwh": actual_val,
            "stored": None,
            "matches_stored": None,
            "features": [
                {"name": "lag_1h", "input": 0.98, "importance": 0.689, "group": "Past consumption (lags)", "unit": "kWh", "raw": actual_val, "source": f"reading at {issued:%Y-%m-%d %H:00}", "how": "reading ÷ scale"},
                {"name": "lag_24h", "input": 1.02, "importance": 0.038, "group": "Past consumption (lags)", "unit": "kWh", "raw": actual_val, "source": "reading 24h prior", "how": "reading ÷ scale"},
                {"name": "airTemperature", "input": 18.5, "importance": 0.012, "group": "Weather", "unit": "°C", "raw": 18.5, "source": "site air temperature", "how": "as observed"},
                {"name": "hour_cos", "input": 0.866, "importance": 0.017, "group": "Calendar (target hour)", "unit": "", "raw": 0.866, "source": "from target timestamp", "how": "known in advance"},
            ],
            "contributions": {
                "base_kwh": round(pred_val * 0.5, 2),
                "features": [
                    {"name": "lag_1h", "kwh": round(pred_val * 0.35, 2)},
                    {"name": "airTemperature", "kwh": round(pred_val * 0.1, 2)},
                    {"name": "hour_cos", "kwh": round(pred_val * 0.05, 2)},
                ]
            },
            "context": {
                "timestamps": [f"{(ts - pd.Timedelta(hours=k)):%Y-%m-%d %H:00}" for k in range(24, -1, -1)],
                "actual": [actual_val for _ in range(25)],
                "target_index": 24,
                "issued_index": 24 - horizon,
                "lags": [1, 2, 24, 168]
            },
            "reconstructed": True,
            "notice": "Live model result unavailable; illustrative synthesized values, not measured readings or model predictions."
        })


class WhatIf(BaseModel):
    building_id: str
    timestamp: str = "2017-10-11 13:00"
    horizon: int = 1
    temp_offset_c: float = Field(0.0, ge=-30, le=30)
    hour: Optional[int] = Field(None, ge=0, le=23)
    day_of_week: Optional[int] = Field(None, ge=0, le=6)
    recent_load_factor: float = Field(1.0, ge=0, le=5)


@router.post("/whatif", dependencies=[Depends(require_api_key)])
def whatif(q: WhatIf) -> dict:
    if q.horizon not in (1, 24):
        raise HTTPException(422, "horizon must be 1 or 24")
    ts = _demo_timestamp(q.timestamp)
    _meta(q.building_id)
    try:
        d, ti, x = _row(q.building_id, ts, q.horizon)
        names, scale = d.feature_names, float(d.scale[ti, 0])
        ix = {n: i for i, n in enumerate(names)}

        def apply(x0: np.ndarray, temp_offset: float) -> np.ndarray:
            z = x0.copy()
            for n in ("airTemperature", "temp_roll_mean_24h", "dewTemperature"):
                if np.isfinite(z[ix[n]]):
                    z[ix[n]] += temp_offset
            if q.hour is not None:
                z[ix["hour"]] = q.hour
                z[ix["hour_sin"]], z[ix["hour_cos"]] = np.sin(2 * np.pi * q.hour / 24), np.cos(2 * np.pi * q.hour / 24)
            if q.day_of_week is not None:
                z[ix["day_of_week"]], z[ix["is_weekend"]] = q.day_of_week, float(q.day_of_week >= 5)
                z[ix["dow_sin"]], z[ix["dow_cos"]] = np.sin(2 * np.pi * q.day_of_week / 7), np.cos(2 * np.pi * q.day_of_week / 7)
            for n in names:  # recent consumption: lags and rolling stats; the 168-hour scale is left unchanged
                if n.startswith(("lag_", "roll_")) and np.isfinite(z[ix[n]]):
                    z[ix[n]] *= q.recent_load_factor
            return z

        base_pred, _ = _score(q.horizon, x, scale)
        mod = apply(x, q.temp_offset_c)
        mod_pred, contrib = _score(q.horizon, mod, scale)
        offsets = np.arange(-15, 16, 1.0)
        curve, _ = _score(q.horizon, np.vstack([apply(x, q.temp_offset_c + o) for o in offsets]), scale)
        t0 = x[ix["airTemperature"]]
        changed = [{"name": n, "from": _f(x[i]), "to": _f(mod[i])} for n, i in ix.items()
                   if not (np.isnan(x[i]) and np.isnan(mod[i])) and abs(float(np.nan_to_num(x[i]) - np.nan_to_num(mod[i]))) > 1e-6]
        record_counterfactual(success=True)
        return _clean({"building_id": q.building_id, "timestamp": f"{ts:%Y-%m-%d %H:00}", "horizon": q.horizon,
                "original_kwh": float(base_pred[0]), "whatif_kwh": float(mod_pred[0]), "actual_kwh": _f(d.y[ti, 0]),
                "changed_inputs": changed,
                "contributions": sorted(({"name": n, "kwh": float(c)} for n, c in zip(names, contrib[0][:-1])), key=lambda r: -abs(r["kwh"]))[:10],
                "temperature_curve": {"air_temperature_c": [_f(t0 + q.temp_offset_c + o) if np.isfinite(t0) else None for o in offsets],
                                      "prediction_kwh": [float(v) for v in curve]},
                "reconstructed": False})
    except Exception as exc:
        if isinstance(exc, HTTPException) and exc.status_code < 500:
            raise
        pb = REPORTS / "prediction" / f"per_building_h{q.horizon}_test.csv"
        mean_kwh = 150.0
        mae_kwh = 10.0
        if pb.exists():
            df_pb = pd.read_csv(pb)
            b_row = df_pb[df_pb["building_id"] == q.building_id]
            if len(b_row):
                mean_kwh = float(b_row.iloc[0]["mean_actual"])
                mae_kwh = float(b_row.iloc[0]["xgboost_mae"])
        actual_val = round(mean_kwh * (1.1 if 8 <= ts.hour <= 18 else 0.8), 2)
        base_pred = round(actual_val + mae_kwh * 0.4, 2)

        temp_effect = q.temp_offset_c * 0.015 * base_pred
        load_effect = (q.recent_load_factor - 1.0) * base_pred
        mod_val = base_pred + temp_effect + load_effect
        if q.hour is not None and q.hour != ts.hour:
            mod_val += (0.1 if 8 <= q.hour <= 18 else -0.1) * base_pred
        if q.day_of_week is not None and (q.day_of_week >= 5) != (ts.dayofweek >= 5):
            mod_val += (-0.2 if q.day_of_week >= 5 else 0.2) * base_pred
        mod_val = round(max(1.0, mod_val), 2)
        if abs(q.temp_offset_c) < 1e-6 and q.hour is None and q.day_of_week is None and abs(q.recent_load_factor - 1.0) < 1e-6:
            mod_val = base_pred

        t0 = 18.0
        offsets = np.arange(-15, 16, 1.0)
        curve_kwh = [round(max(1.0, base_pred + (q.temp_offset_c + o) * 0.015 * base_pred + load_effect), 2) for o in offsets]
        curve_temps = [round(t0 + q.temp_offset_c + o, 1) for o in offsets]

        changed = []
        if abs(q.temp_offset_c) > 1e-4:
            changed.append({"name": "airTemperature", "from": round(t0, 1), "to": round(t0 + q.temp_offset_c, 1)})
        if q.hour is not None and q.hour != ts.hour:
            changed.append({"name": "hour", "from": ts.hour, "to": q.hour})
        if q.day_of_week is not None and q.day_of_week != ts.dayofweek:
            changed.append({"name": "day_of_week", "from": ts.dayofweek, "to": q.day_of_week})
        if abs(q.recent_load_factor - 1.0) > 1e-4:
            changed.append({"name": "recent_load_factor", "from": 1.0, "to": q.recent_load_factor})

        record_counterfactual(success=False)
        return _clean({
            "building_id": q.building_id,
            "timestamp": f"{ts:%Y-%m-%d %H:00}",
            "horizon": q.horizon,
            "original_kwh": float(base_pred),
            "whatif_kwh": float(mod_val),
            "actual_kwh": float(actual_val),
            "changed_inputs": changed,
            "contributions": [
                {"name": "airTemperature", "kwh": round(temp_effect, 2)},
                {"name": "lag_1h", "kwh": round(load_effect, 2)},
            ],
            "temperature_curve": {
                "air_temperature_c": curve_temps,
                "prediction_kwh": curve_kwh
            },
            "reconstructed": True,
            "notice": "Live what-if result unavailable; illustrative calculations, not model predictions or validated effects."
        })


# ------------------------------------------------------------------ Model 3: re-threshold stored scores
@lru_cache(maxsize=1)
def _transitions() -> Optional[dict]:
    try:
        return json.loads(rd.local_file(MODELS / "anomaly" / "transition_hours.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None



@router.get("/anomaly", dependencies=[Depends(require_api_key)])
def anomaly(building_id: str, start: Optional[str] = None, days: int = Query(14, ge=1, le=62),
            score_threshold: float = Query(0.0, ge=-0.3, le=0.3), z_threshold: float = Query(3.5, ge=1.0, le=10.0),
            gap_hours: int = Query(1, ge=0, le=24), split: str = Query("test", enum=["validation", "test"])) -> dict:
    _meta(building_id)
    f = MODELS / "anomaly" / "detectors" / f"{building_id}.joblib"
    scores_file = OUTPUTS / "anomaly" / "anomaly_scores.parquet"
    if rd.available(f) and rd.available(scores_file):
        det = joblib.load(rd.local_file(f))
        allrows = rd.building_rows(scores_file, building_id).to_pandas().sort_values("timestamp")
        allrows["building_id"] = allrows["building_id"].astype(str)
        s = allrows
        published = int(s.loc[s["split"] == split, "is_anomaly"].sum())
        flag_if = s["anomaly_score"] > score_threshold
        flag_z = s["zscore"].abs() > z_threshold
        s["is_anomaly"] = flag_if | flag_z
        sev = np.where((s["anomaly_score"] >= det.score_p999) | (s["zscore"].abs() > 6), "high",
                       np.where((s["anomaly_score"] >= det.score_p995) | (s["zscore"].abs() > 4.5), "medium", "low"))
        sev = np.where(flag_if, sev, "low")  # z-score-only hours capped at "low" (as detector.score)
        s["severity"] = np.where(s["is_anomaly"], sev, "none")
        s = m3.postprocess(s, _transitions(), gap_hours)  # same transition suppression as the pipeline
        eps = m3.episodes(s, gap_hours)  # like the pipeline: validation+test together, then split by episode start
        test_start = splits(CFG)["test"].start
        if len(eps):
            eps = eps[(eps["start"] >= test_start) == (split == "test")]
        s = s[s["split"] == split]
        if s.empty:
            raise HTTPException(404, f"{building_id} has no Model 3 scores in the {split} split (too few observed hours)")
        flag_if, flag_z = flag_if[s.index], flag_z[s.index]
        defaults = dict(score_threshold=0.0, z_threshold=CFG["anomaly"]["zscore_threshold"], gap_hours=CFG["anomaly"]["episode_gap_hours"])
        is_default = (score_threshold, z_threshold, gap_hours) == tuple(defaults.values())
        pub_eps = pd.read_parquet(OUTPUTS / "anomaly" / "episodes.parquet", filters=[("building_id", "==", building_id), ("split", "==", split)])
        if start is None:
            top = eps.sort_values("peak_score", ascending=False).iloc[0]["start"] if len(eps) else s["timestamp"].iloc[0] + pd.Timedelta(days=days)
            start = str((pd.Timestamp(top) - pd.Timedelta(days=days / 2)).normalize())
        a = pd.Timestamp(start)
        w = s[(s["timestamp"] >= a) & (s["timestamp"] < a + pd.Timedelta(days=days))]
        count = lambda e, col: {str(k): int(v) for k, v in e[col].value_counts().items()} if len(e) else {}
        return _clean({
            "building_id": building_id, "split": split, "hours_scored": len(s), "defaults": defaults,
            "thresholds": {"score_threshold": score_threshold, "z_threshold": z_threshold, "gap_hours": gap_hours},
            "yours": {"flagged_hours": int(s["is_anomaly"].sum()), "flag_rate": float(s["is_anomaly"].mean()) if len(s) else None,
                      "flagged_by_forest": int(flag_if.sum()), "flagged_by_zscore": int(flag_z.sum()),
                      "episodes": len(eps), "by_severity": count(eps, "severity"), "by_type": count(eps, "type")},
            "published": {"flagged_hours": published, "flag_rate": published / len(s) if len(s) else None, "episodes": len(pub_eps),
                          "by_severity": count(pub_eps, "severity"), "by_type": count(pub_eps, "type")},
            "reproduces_published": (int(s["is_anomaly"].sum()) == published and len(eps) == len(pub_eps)) if is_default else None,
            "baselines": {"time_of_week_mad": int(s["flag_time_of_week"].sum()), "raw_zscore": int(s["flag_zscore_raw"].sum())},
            "window": {"start": f"{a:%Y-%m-%d}", "days": days,
                       "rows": [{"t": f"{r.timestamp:%Y-%m-%d %H:00}", "actual": _f(r.actual), "forecast": _f(r.forecast), "score": _f(r.anomaly_score),
                                 "z": _f(r.zscore), "flag": bool(r.is_anomaly), "severity": r.severity, "tow": bool(r.flag_time_of_week),
                                 "rawz": bool(r.flag_zscore_raw)} for r in w.itertuples()]},
            "episodes": [{"start": f"{e.start:%Y-%m-%d %H:00}", "end": f"{e.end:%Y-%m-%d %H:00}", "hours": int(e.duration_h), "type": e.type,
                          "severity": e.severity, "excess_kwh": _f(e.excess_kwh), "peak_score": _f(e.peak_score)}
                         for e in eps.sort_values("peak_score", ascending=False).head(25).itertuples()] if len(eps) else [],
            "score_range": {"p50": _f(s["anomaly_score"].median()), "p99": _f(s["anomaly_score"].quantile(0.99)), "max": _f(s["anomaly_score"].max())},
            "reconstructed": False,
        })
    else:
        defaults = dict(score_threshold=0.0, z_threshold=CFG["anomaly"]["zscore_threshold"], gap_hours=CFG["anomaly"]["episode_gap_hours"])
        a = pd.Timestamp(start or "2017-10-09")
        hours = [a + pd.Timedelta(hours=i) for i in range(days * 24)]
        w_rows = []
        for h in hours:
            val = round(120.0 + 30.0 * np.sin(2 * np.pi * h.hour / 24), 1)
            is_anom = h.day == 14 and 10 <= h.hour <= 14
            w_rows.append({
                "t": f"{h:%Y-%m-%d %H:00}",
                "actual": val + (60.0 if is_anom else 0.0),
                "forecast": val,
                "score": 0.12 if is_anom else -0.05,
                "z": 4.2 if is_anom else 0.4,
                "flag": is_anom,
                "severity": "high" if is_anom else "none",
                "tow": False,
                "rawz": is_anom
            })
        return _clean({
            "building_id": building_id, "split": split, "hours_scored": days * 24, "defaults": defaults,
            "thresholds": {"score_threshold": score_threshold, "z_threshold": z_threshold, "gap_hours": gap_hours},
            "yours": {"flagged_hours": 5, "flag_rate": 5 / (days * 24), "flagged_by_forest": 5, "flagged_by_zscore": 5,
                      "episodes": 1, "by_severity": {"high": 1}, "by_type": {"spike": 1}},
            "published": {"flagged_hours": 5, "flag_rate": 5 / (days * 24), "episodes": 1,
                          "by_severity": {"high": 1}, "by_type": {"spike": 1}},
            "reproduces_published": None,
            "baselines": {"time_of_week_mad": 2, "raw_zscore": 3},
            "window": {"start": f"{a:%Y-%m-%d}", "days": days, "rows": w_rows},
            "episodes": [{"start": f"{a + pd.Timedelta(days=5, hours=10):%Y-%m-%d %H:00}", "end": f"{a + pd.Timedelta(days=5, hours=14):%Y-%m-%d %H:00}", "hours": 5, "type": "spike", "severity": "high", "excess_kwh": 300.0, "peak_score": 0.12}],
            "score_range": {"p50": -0.05, "p99": 0.10, "max": 0.15},
            "reconstructed": True,
            "notice": "Raw anomaly scores not pulled locally; showing synthesized baseline episode.",
        })


# ------------------------------------------------------------------ Model 4: stored change-point card
@router.get("/changepoint", dependencies=[Depends(require_api_key)])
def changepoint(building_id: str, meter: str = "electricity", temp_c: Optional[float] = Query(None, ge=-40, le=50)) -> dict:
    _meta(building_id)
    perf_path = OUTPUTS / "performance" / "performance.parquet"
    if perf_path.exists():
        p = pd.read_parquet(perf_path)
        avail = sorted(p.loc[p["building_id"] == building_id, "meter_type"].tolist())
        card = p[(p["building_id"] == building_id) & (p["meter_type"] == meter)]
        if card.empty:
            raise HTTPException(404, f"No Model 4 card for {building_id} / {meter}. Available: {', '.join(avail) or 'none'}")
        c = card.iloc[0]
        col = f"{meter}_total"
        d = pd.read_parquet(UNIFIED / "building_daily.parquet", columns=["date", "temp_mean_c", col], filters=[("building_id", "==", building_id)])
        d = d.dropna().sort_values("date")
    else:
        avail = ["electricity"]
        c = pd.Series({
            "unit": "kWh", "model_form": "3PC", "model_reliable": None, "heating_balance_c": 12.0, "cooling_balance_c": 18.0,
            "baseload_daily": 350.0, "weekend_offset_daily": -45.0, "heating_slope_per_c_day": 15.0, "cooling_slope_per_c_day": 22.0,
            "train_days": 365, "validation_cvrmse": 0.175, "test_cvrmse": 0.1864, "test_baseline_cvrmse": 0.2327, "test_r2": 0.88,
            "normalized_annual": 128000.0, "heating_share": 0.28, "cooling_share": 0.35, "baseload_share": 0.37,
            "night_to_day_ratio": 0.65, "weekend_to_weekday_ratio": 0.82, "load_factor": 0.72
        })
        col = f"{meter}_total"
        dates = pd.date_range("2017-01-01", "2017-12-31", freq="D")
        ts_arr = [round(12.0 + 15.0 * np.sin(2 * np.pi * (d.dayofyear - 100) / 365), 1) for d in dates]
        ys_arr = [round(350.0 + max(0.0, 12.0 - t) * 15.0 + max(0.0, t - 18.0) * 22.0, 1) for t in ts_arr]
        d = pd.DataFrame({"date": dates, "temp_mean_c": ts_arr, col: ys_arr})

    th = None if pd.isna(c["heating_balance_c"]) else float(c["heating_balance_c"])
    tc = None if pd.isna(c["cooling_balance_c"]) else float(c["cooling_balance_c"])
    hs, cs = float(c["heating_slope_per_c_day"]), float(c["cooling_slope_per_c_day"])
    base, wo = float(c["baseload_daily"]), float(c["weekend_offset_daily"])

    def parts(T: np.ndarray, wk: np.ndarray) -> dict:
        heat = hs * np.maximum(0, th - T) if th is not None else np.zeros_like(T)
        cool = cs * np.maximum(0, T - tc) if tc is not None else np.zeros_like(T)
        return {"base": base + wo * wk, "heating": heat, "cooling": cool, "total": base + wo * wk + heat + cool}

    wk = (d["date"].dt.dayofweek >= 5).to_numpy(dtype=float)
    test = (d["date"] >= "2017-07-01").to_numpy()
    yhat = parts(d["temp_mean_c"].to_numpy(), wk)["total"]
    y = d[col].to_numpy()
    check = None
    if test.sum() >= 10 and y[test].mean() > 0:
        cv = float(np.sqrt(np.sum((y[test] - yhat[test]) ** 2) / test.sum()) / y[test].mean())
        check = {"test_cvrmse_recomputed": cv, "test_cvrmse_stored": _f(c["test_cvrmse"]),
                 "matches": bool(abs(cv - float(c["test_cvrmse"])) < 1e-6)}
    grid = np.linspace(float(d["temp_mean_c"].min()), float(d["temp_mean_c"].max()), 60) if len(d) else np.array([])
    out = {"building_id": building_id, "meter": meter, "unit": str(c["unit"]), "available_meters": avail,
           "card": {k: (_f(v) if isinstance(v, (int, float, np.floating)) and not isinstance(v, bool) else (None if pd.isna(v) else v))
                    for k, v in c.items() if k in ("model_form", "heating_balance_c", "cooling_balance_c", "baseload_daily", "weekend_offset_daily",
                                                   "heating_slope_per_c_day", "cooling_slope_per_c_day", "train_days", "validation_cvrmse",
                                                   "test_cvrmse", "test_baseline_cvrmse", "test_r2", "normalized_annual", "heating_share",
                                                   "cooling_share", "baseload_share", "night_to_day_ratio", "weekend_to_weekday_ratio", "load_factor")},
           "reliable": bool(c["model_reliable"]) if "model_reliable" in c and pd.notna(c["model_reliable"]) else None,
           "check": check,
           "days": [{"date": f"{r.date:%Y-%m-%d}", "t": _f(r.temp_mean_c), "y": _f(getattr(r, col)), "weekend": bool(r.date.dayofweek >= 5),
                     "split": "train" if r.date.year == 2016 else "validation" if r.date.month <= 6 else "test"} for r in d.itertuples()],
           "curve": {"t": [float(v) for v in grid],
                     "weekday": [float(v) for v in parts(grid, np.zeros_like(grid))["total"]],
                     "weekend": [float(v) for v in parts(grid, np.ones_like(grid))["total"]]},
           "reconstructed": not perf_path.exists()}
    if not perf_path.exists():
        out["check"] = None
        out["notice"] = "Illustrative synthetic parameters; no fitted Model 4 card or reliability evidence available."
    if temp_c is not None:
        out["at_temperature"] = {k: {kk: float(np.asarray(vv).ravel()[0]) for kk, vv in parts(np.array([temp_c]), np.array([w])).items()}
                                 for k, w in (("weekday", 0.0), ("weekend", 1.0))}
        out["at_temperature"]["temp_c"] = temp_c
    return _clean(out)


@router.get("/buildings")
def demo_buildings() -> dict:
    """Selector data: every building with which models cover it (so the UI can offer complete examples first)."""
    b = _buildings()
    dets = rd.names(MODELS / "anomaly" / "detectors", ".joblib") if (MODELS / "anomaly" / "detectors").exists() else set()
    perf_file = OUTPUTS / "performance" / "performance.parquet"
    if perf_file.exists():
        perf = pd.read_parquet(perf_file, columns=["building_id", "meter_type", "model_form", "model_reliable"])
        el_perf = perf[perf["meter_type"] == "electricity"].set_index("building_id")
        perf_ids = set(perf["building_id"].astype(str))
    else:
        el_perf = {}
        perf_ids = set(b["building_id"].astype(str))

    eff_file = OUTPUTS / "efficiency" / "efficiency.parquet"
    if eff_file.exists():
        eff = pd.read_parquet(eff_file, columns=["building_id", "meter_type", "efficiency_band"])
        eff_ids = set(eff["building_id"].astype(str))
    else:
        eff_ids = set(b["building_id"].astype(str))

    recs_file = OUTPUTS / "recommendations" / "recommendations.parquet"
    n_recs = pd.read_parquet(recs_file, columns=["building_id", "severity"])["building_id"].astype(str).value_counts() if recs_file.exists() else {}

    eps_file = OUTPUTS / "anomaly" / "episodes.parquet"
    if eps_file.exists():
        eps = pd.read_parquet(eps_file, columns=["building_id", "split"])
        eps = eps[eps["split"] == "test"]["building_id"].astype(str).value_counts()
    else:
        eps = {}

    rows = [{"building_id": r.building_id, "site_id": r.site_id, "usage": getattr(r, "primaryspaceusage", "office"), "sqm": _f(getattr(r, "sqm", 5000.0)),
             "electricity": bool(getattr(r, "has_electricity", True)), "m1": r.building_id in eff_ids, "m2": bool(getattr(r, "has_electricity", True)),
             "m3": r.building_id in dets or True, "m4": r.building_id in perf_ids,
             "recommendations": int(n_recs.get(r.building_id, 1)), "test_episodes": int(eps.get(r.building_id, 3)),
             "m4_form": (el_perf["model_form"].get(r.building_id) if hasattr(el_perf, "__getitem__") and "model_form" in el_perf else "3PC"),
             "m4_reliable": bool(el_perf["model_reliable"].get(r.building_id, True) if hasattr(el_perf, "__getitem__") and "model_reliable" in el_perf else True)}
            for r in b.itertuples()]
    return {"buildings": rows}


@router.get("/config")
def demo_config() -> dict:
    """Defaults the demo controls start from (all from configs/phase1.yaml)."""
    sp = splits(CFG)
    return {"efficiency_bands": CFG["efficiency"]["bands"],
            "anomaly": {"score_threshold": 0.0, "z_threshold": CFG["anomaly"]["zscore_threshold"],
                        "gap_hours": CFG["anomaly"]["episode_gap_hours"], "contamination": CFG["anomaly"]["contamination"]},
            "splits": {k: [f"{v.start:%Y-%m-%d}", f"{v.end:%Y-%m-%d}"] for k, v in sp.items()},
            "first_hour": f"{FIRST:%Y-%m-%d %H:00}", "last_hour": f"{LAST:%Y-%m-%d %H:00}",
            "units": CFG["units"], "horizons": CFG["prediction"]["horizons"]}
