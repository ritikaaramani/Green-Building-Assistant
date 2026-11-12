"""Inference on caller-supplied hourly series, with the Phase 1 feature code unchanged.

* Model 2: ``m2.build_design`` turns the readings and weather into the same T x 1 design the pipeline
  built for every building, ``m2.eligible`` applies the pipeline's row rule, and the saved XGBoost model
  (loaded by ``registry``) predicts the ratio to the 168-hour scale; ``m2.predict_kwh`` turns it into kWh.
* Model 3: ``m3.score`` applies the saved per-building detector to (actual, Model 2 forecast) rows and
  ``m3.episodes`` groups flagged hours, exactly as ``models/anomaly/train.py`` did for 2017.

Other meters (``meter`` != electricity): the same steps with ``train_meters.build_design_x`` (full feature set,
cross-meter features from ``other_readings``) and that meter's saved model; the rebuilt feature names must equal
the saved ``features_h<h>.json`` or the service answers 503.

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
from src.green_building.models.prediction import train_meters as tm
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


def _row(building_id: str, meter: str = "electricity") -> pd.DataFrame:
    b = buildings_table()
    row = b[b["building_id"] == building_id]
    if row.empty:
        raise InferenceError(404, f"unknown building_id {building_id!r}")
    col = f"has_{meter}"
    if col not in row or not bool(row[col].iat[0]):
        what = "Model 2 forecasts electricity only" if meter == "electricity" else f"there is no {meter} series to model"
        raise InferenceError(422, f"{building_id} has no {meter} meter; {what}")
    return row


def static_features(building_id: str, meter: str = "electricity") -> pd.DataFrame:
    _row(building_id, meter)
    if meter == "electricity":
        return fts.building_static(buildings_table(), [building_id])
    return tm.full_static(buildings_table(), [building_id], load_config()["meters"])


def unit(building_id: str, meter: str) -> str:
    """kWh where confirmed (electricity, solar, chilledwater/hotwater at the verified sites); else native units."""
    if meter in ("electricity", "solar"):
        return "kWh"
    site = str(_row(building_id, meter)["site_id"].iat[0])
    return "kWh" if site in (tm.kwh_sites(meter) or set()) else "native (unconfirmed)"


def _check_meter(meter: str) -> None:
    trained = registry.trained_meters("prediction")
    if meter != "electricity" and meter not in trained:
        raise InferenceError(404, f"no Model 2 for meter {meter!r}; trained meters: {', '.join(['electricity', *trained])}")


def _grid(building_id: str, s: Optional[pd.Series], idx: pd.DatetimeIndex) -> pd.DataFrame:
    vals = s.reindex(idx).to_numpy(dtype="float32") if s is not None else np.full(len(idx), np.nan, dtype="float32")
    return pd.DataFrame({building_id: vals}, index=idx)


def _feature_names(horizon: int, meter: str) -> list[str]:
    try:
        return registry.feature_names(horizon, meter)
    except FileNotFoundError as exc:
        raise InferenceError(503, f"Model 2 ({meter}) is not available: {exc}") from exc


def design(building_id: str, horizon: int, readings: pd.Series, weather: pd.DataFrame, end: pd.Timestamp,
           meter: str = "electricity", other: Optional[dict[str, pd.Series]] = None) -> m2.Design:
    """Hourly grid from the earliest supplied hour to ``end`` (NaN where nothing was supplied)."""
    start = min(readings.index.min(), weather.index.min())
    idx = pd.date_range(start, end, freq="h")
    y = _grid(building_id, readings, idx)
    wvars = list(m2.WEATHER) if meter == "electricity" else list(m2.WEATHER) + tm.EXTRA_WEATHER + ["windDirection"]
    w = {v: _grid(building_id, pd.to_numeric(weather[v], errors="coerce") if v in weather else None, idx) for v in wvars}
    if meter == "electricity":
        return m2.build_design(horizon, y, w, static_features(building_id))
    names = _feature_names(horizon, meter)
    others = {o: _grid(building_id, (other or {}).get(o), idx) for o in load_config()["meters"]
              if o != meter and f"x_{o}_lag" in names}
    d = tm.build_design_x(horizon, meter, "full", y, w, static_features(building_id, meter), others)
    if d.feature_names != names:
        raise InferenceError(503, f"rebuilt {meter} features do not match the saved model's features_h{horizon}.json")
    return d


def _xgb(horizon: int, meter: str = "electricity"):
    try:
        return registry.xgb_model(horizon, meter)
    except FileNotFoundError as exc:
        label = "" if meter == "electricity" else f" ({meter})"
        raise InferenceError(503, f"Model 2{label} is not available: {exc}") from exc


# ------------------------------------------------------------------ Model 2
def predict_energy(building_id: str, horizon: int, target: pd.Timestamp, readings: pd.Series, weather: pd.DataFrame,
                   meter: str = "electricity", other: Optional[dict[str, pd.Series]] = None) -> dict[str, Any]:
    _check_meter(meter)
    d = design(building_id, horizon, readings, weather, target, meter, other)
    ti = int(d.index.get_loc(target))
    scale = float(d.scale[ti, 0])
    issued = target - pd.Timedelta(hours=horizon)
    if not np.isfinite(scale):
        raise InferenceError(422, f"fewer than 84 observed readings in the 168 hours ending at {issued:%Y-%m-%d %H:%M}, so the forecast cannot be scaled")
    model = _xgb(horizon, meter)
    ti_a, bi_a = np.array([ti]), np.array([0])
    x = d.rows(ti_a, bi_a)[0]
    pred = float(m2.predict_kwh(model, d, ti_a, bi_a)[0])
    features = {n: _f(v) for n, v in zip(d.feature_names, x)}
    return {
        "building_id": building_id, "meter": meter, "unit": unit(building_id, meter), "horizon_hours": horizon, "target_timestamp": target.to_pydatetime(),
        "issued_at": issued.to_pydatetime(), "prediction_kwh": pred, "scale_kwh": scale,
        "baselines": {"persistence_kwh": _f(d.y[ti - horizon, 0]) if ti >= horizon else None,
                      "seasonal_naive_kwh": _f(d.y[ti - SEASONAL_LAG_H, 0]) if ti >= SEASONAL_LAG_H else None},
        "features": features, "missing_inputs": [n for n, v in features.items() if v is None],
        "model": registry.public_info(registry.component("prediction", meter)),
    }


# ------------------------------------------------------------------ Model 3
def _forecast_frame(building_id: str, readings: pd.Series, weather: pd.DataFrame, score_start: pd.Timestamp, end: pd.Timestamp,
                    meter: str = "electricity", other: Optional[dict[str, pd.Series]] = None) -> pd.DataFrame:
    """Model 2 t+1h forecasts for every hour in [score_start, end] that the pipeline would have scored."""
    d = design(building_id, 1, readings, weather, end, meter, other)
    mask_t = np.asarray((d.index >= score_start) & (d.index <= end))
    ok = m2.eligible(d, mask_t)
    ti = np.flatnonzero(ok[:, 0])
    if len(ti) == 0:
        raise InferenceError(422, "no hour in the window can be forecast: each hour needs an observed reading, the readings 1 and 168 hours earlier, and at least 84 observed hours in the 168 before it")
    bi = np.zeros(len(ti), dtype=int)
    return pd.DataFrame({"building_id": building_id, "timestamp": d.index[ti], "actual": d.y[ti, bi],
                         "xgboost": m2.predict_kwh(_xgb(1, meter), d, ti, bi).astype("float32")})


def score_anomaly(building_id: str, start: pd.Timestamp, end: pd.Timestamp, readings: pd.Series,
                  weather: Optional[pd.DataFrame], forecasts: Optional[pd.Series],
                  zscore_threshold: Optional[float], episode_gap_hours: Optional[int],
                  meter: str = "electricity", other: Optional[dict[str, pd.Series]] = None) -> dict[str, Any]:
    cfg = load_config()
    ac = dict(cfg["anomaly"])
    if zscore_threshold is not None:
        ac["zscore_threshold"] = float(zscore_threshold)
    gap = int(ac["episode_gap_hours"] if episode_gap_hours is None else episode_gap_hours)
    trained = registry.trained_meters("anomaly")
    if meter != "electricity" and meter not in trained:
        raise InferenceError(404, f"no Model 3 for meter {meter!r}; trained meters: {', '.join(['electricity', *trained])}")
    _row(building_id, meter)  # 404 / 422 before touching the detector
    if not registry.has_detector(building_id, meter):
        try:
            registry.anomaly_index(meter)
        except FileNotFoundError as exc:
            raise InferenceError(503, f"Model 3 is not available: {exc}") from exc
        article = "an" if meter[0] in "aeiou" else "a"
        raise InferenceError(404, f"no Model 3 detector for {building_id} (needs {article} {meter} meter with enough 2016 data)")
    try:
        det = registry.anomaly_detector(building_id, meter)
    except FileNotFoundError as exc:
        raise InferenceError(503, f"Model 3 is not available: {exc}") from exc

    score_start = start - pd.Timedelta(hours=ANOMALY_WARMUP_H)
    forecast_model = None
    if forecasts is None:
        _check_meter(meter)
        frame = _forecast_frame(building_id, readings, weather, score_start, end, meter, other)
        forecast_model = registry.public_info(registry.component("prediction", meter))
    else:
        idx = pd.date_range(score_start, end, freq="h")
        both = pd.DataFrame({"actual": readings.reindex(idx), "xgboost": forecasts.reindex(idx)}, index=idx).dropna()
        if both.empty:
            raise InferenceError(422, "no hour in the window has both a reading and a forecast")
        frame = pd.DataFrame({"building_id": building_id, "timestamp": both.index, "actual": both["actual"].to_numpy(dtype="float32"),
                              "xgboost": both["xgboost"].to_numpy(dtype="float32")})

    scored = m3.postprocess(m3.score(det, frame, {"anomaly": ac}), registry.anomaly_transitions(meter), gap)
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
        "building_id": building_id, "meter": meter, "unit": unit(building_id, meter), "window_start": start.to_pydatetime(), "window_end": end.to_pydatetime(),
        "hours_scored": len(scored), "flagged_hours": flagged, "flag_rate": flagged / len(scored),
        "thresholds": {"score_threshold": 0.0, "zscore_threshold": float(ac["zscore_threshold"]), "episode_gap_hours": gap},
        "hours": hours, "episodes": episodes,
        "model": registry.public_info(registry.component("anomaly", meter)), "forecast_model": forecast_model,
    }
