"""Inference on caller-supplied hourly series, with the Phase 1 feature code unchanged.

* Model 2: ``m2.build_design`` turns the readings and weather into the same T x 1 design the pipeline
  built for every building, ``m2.eligible`` applies the pipeline's row rule, and the saved XGBoost model
  (loaded by ``registry``) predicts the ratio to the 168-hour scale; ``m2.predict_kwh`` turns it into kWh.
* Model 3: ``m3.score`` applies the saved per-building detector to (actual, Model 2 forecast) rows and
  ``m3.episodes`` groups flagged hours, exactly as ``models/anomaly/train.py`` did for 2017.

Static building features come from the unified ``buildings.parquet``; without it the service cannot
encode a building and answers 503.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Any, Optional

import numpy as np
import pandas as pd

from src.green_building.config import load_config, path
from src.green_building.features import timeseries as fts
from src.green_building.models.anomaly import detector as m3
from src.green_building.models.prediction import train as m2
from src.green_building.serving import registry

SEASONAL_LAG_H = 168
ANOMALY_WARMUP_H = 24


class InferenceError(Exception):
    """A request that cannot be served; ``status`` is the HTTP status to answer with."""

    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


def _f(x) -> Optional[float]:
    x = float(x)
    return x if np.isfinite(x) else None


@lru_cache(maxsize=1)
def buildings_table() -> pd.DataFrame:
    p = path("unified", load_config()) / "buildings.parquet"
    if not p.exists():
        raise InferenceError(503, "building metadata table data/processed/unified/buildings.parquet is not available (run `dvc pull dvc.yaml`)")
    return pd.read_parquet(p)


def static_features(building_id: str) -> pd.DataFrame:
    b = buildings_table()
    row = b[b["building_id"] == building_id]
    if row.empty:
        raise InferenceError(404, f"unknown building_id {building_id!r}")
    if not bool(row["has_electricity"].iat[0]):
        raise InferenceError(422, f"{building_id} has no electricity meter; Model 2 forecasts electricity only")
    return fts.building_static(b, [building_id])


def design(building_id: str, horizon: int, readings: pd.Series, weather: pd.DataFrame, end: pd.Timestamp) -> m2.Design:
    """Hourly grid from the earliest supplied hour to ``end`` (NaN where nothing was supplied)."""
    start = min(readings.index.min(), weather.index.min())
    idx = pd.date_range(start, end, freq="h")
    y = pd.DataFrame({building_id: readings.reindex(idx).to_numpy(dtype="float32")}, index=idx)
    w = {v: pd.DataFrame({building_id: pd.to_numeric(weather[v], errors="coerce").reindex(idx).to_numpy(dtype="float32")}, index=idx)
         if v in weather else pd.DataFrame({building_id: np.full(len(idx), np.nan, dtype="float32")}, index=idx)
         for v in m2.WEATHER}
    return m2.build_design(horizon, y, w, static_features(building_id))


def _xgb(horizon: int):
    try:
        return registry.xgb_model(horizon)
    except FileNotFoundError as exc:
        raise InferenceError(503, f"Model 2 is not available: {exc}") from exc


# ------------------------------------------------------------------ Model 2
def predict_energy(building_id: str, horizon: int, target: pd.Timestamp, readings: pd.Series, weather: pd.DataFrame) -> dict[str, Any]:
    d = design(building_id, horizon, readings, weather, target)
    ti = int(d.index.get_loc(target))
    scale = float(d.scale[ti, 0])
    issued = target - pd.Timedelta(hours=horizon)
    if not np.isfinite(scale):
        raise InferenceError(422, f"fewer than 84 observed readings in the 168 hours ending at {issued:%Y-%m-%d %H:%M}, so the forecast cannot be scaled")
    model = _xgb(horizon)
    ti_a, bi_a = np.array([ti]), np.array([0])
    x = d.rows(ti_a, bi_a)[0]
    pred = float(m2.predict_kwh(model, d, ti_a, bi_a)[0])
    features = {n: _f(v) for n, v in zip(d.feature_names, x)}
    return {
        "building_id": building_id, "horizon_hours": horizon, "target_timestamp": target.to_pydatetime(),
        "issued_at": issued.to_pydatetime(), "prediction_kwh": pred, "scale_kwh": scale,
        "baselines": {"persistence_kwh": _f(d.y[ti - horizon, 0]) if ti >= horizon else None,
                      "seasonal_naive_kwh": _f(d.y[ti - SEASONAL_LAG_H, 0]) if ti >= SEASONAL_LAG_H else None},
        "features": features, "missing_inputs": [n for n, v in features.items() if v is None],
        "model": registry.public_info("prediction"),
    }


# ------------------------------------------------------------------ Model 3
def _forecast_frame(building_id: str, readings: pd.Series, weather: pd.DataFrame, score_start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Model 2 t+1h forecasts for every hour in [score_start, end] that the pipeline would have scored."""
    d = design(building_id, 1, readings, weather, end)
    mask_t = np.asarray((d.index >= score_start) & (d.index <= end))
    ok = m2.eligible(d, mask_t)
    ti = np.flatnonzero(ok[:, 0])
    if len(ti) == 0:
        raise InferenceError(422, "no hour in the window can be forecast: each hour needs an observed reading, the readings 1 and 168 hours earlier, and at least 84 observed hours in the 168 before it")
    bi = np.zeros(len(ti), dtype=int)
    return pd.DataFrame({"building_id": building_id, "timestamp": d.index[ti], "actual": d.y[ti, bi],
                         "xgboost": m2.predict_kwh(_xgb(1), d, ti, bi).astype("float32")})


def score_anomaly(building_id: str, start: pd.Timestamp, end: pd.Timestamp, readings: pd.Series,
                  weather: Optional[pd.DataFrame], forecasts: Optional[pd.Series],
                  zscore_threshold: Optional[float], episode_gap_hours: Optional[int]) -> dict[str, Any]:
    cfg = load_config()
    ac = dict(cfg["anomaly"])
    if zscore_threshold is not None:
        ac["zscore_threshold"] = float(zscore_threshold)
    gap = int(ac["episode_gap_hours"] if episode_gap_hours is None else episode_gap_hours)
    static_features(building_id)  # 404 / 422 before touching the detector
    if not registry.has_detector(building_id):
        try:
            registry.anomaly_index()
        except FileNotFoundError as exc:
            raise InferenceError(503, f"Model 3 is not available: {exc}") from exc
        raise InferenceError(404, f"no Model 3 detector for {building_id} (needs an electricity meter with enough 2016 data)")
    try:
        det = registry.anomaly_detector(building_id)
    except FileNotFoundError as exc:
        raise InferenceError(503, f"Model 3 is not available: {exc}") from exc

    score_start = start - pd.Timedelta(hours=ANOMALY_WARMUP_H)
    forecast_model = None
    if forecasts is None:
        frame = _forecast_frame(building_id, readings, weather, score_start, end)
        forecast_model = registry.public_info("prediction")
    else:
        idx = pd.date_range(score_start, end, freq="h")
        both = pd.DataFrame({"actual": readings.reindex(idx), "xgboost": forecasts.reindex(idx)}, index=idx).dropna()
        if both.empty:
            raise InferenceError(422, "no hour in the window has both a reading and a forecast")
        frame = pd.DataFrame({"building_id": building_id, "timestamp": both.index, "actual": both["actual"].to_numpy(dtype="float32"),
                              "xgboost": both["xgboost"].to_numpy(dtype="float32")})

    scored = m3.postprocess(m3.score(det, frame, {"anomaly": ac}), registry.anomaly_transitions(), gap)
    scored = scored[(scored["timestamp"] >= start) & (scored["timestamp"] <= end)].reset_index(drop=True)
    if scored.empty:
        raise InferenceError(422, "no hour inside the window could be scored (readings or forecasts missing there)")
    eps = m3.episodes(scored, gap)
    hours = [{"timestamp": r.timestamp.to_pydatetime(), "actual_kwh": float(r.actual), "forecast_kwh": float(r.forecast),
              "residual_norm": float(r.residual_norm), "anomaly_score": float(r.anomaly_score), "zscore": float(r.zscore),
              "is_anomaly": bool(r.is_anomaly), "severity": str(r.severity)} for r in scored.itertuples()]
    episodes = [{"start": e.start.to_pydatetime(), "end": e.end.to_pydatetime(), "duration_h": int(e.duration_h),
                 "flagged_hours": int(e.flagged_hours), "type": str(e.type), "severity": str(e.severity),
                 "peak_score": float(e.peak_score), "excess_kwh": float(e.excess_kwh)} for e in eps.itertuples()] if len(eps) else []
    flagged = int(scored["is_anomaly"].sum())
    return {
        "building_id": building_id, "window_start": start.to_pydatetime(), "window_end": end.to_pydatetime(),
        "hours_scored": len(scored), "flagged_hours": flagged, "flag_rate": flagged / len(scored),
        "thresholds": {"score_threshold": 0.0, "zscore_threshold": float(ac["zscore_threshold"]), "episode_gap_hours": gap},
        "hours": hours, "episodes": episodes,
        "model": registry.public_info("anomaly"), "forecast_model": forecast_model,
    }
