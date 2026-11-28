
"""/api/v1 inference routes: Model 2 energy forecasts and Model 3 anomaly scores on caller-supplied data.

Models come from src.green_building.serving.registry (W&B Registry alias, local fallback); the feature
code is the Phase 1 training code (see serving.inference). The read-only /api/* endpoints are untouched.

Protected inference endpoints require a valid X-API-Key header.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from fastapi import APIRouter, Depends, HTTPException

from src.green_building.api.auth import require_api_key
from src.green_building.api.v1 import request_log
from src.green_building.api.v1 import schemas as S
from src.green_building.api.metrics import record_ml_prediction, record_ml_error
from src.green_building.serving import inference, registry

router = APIRouter(prefix="/api/v1", tags=["v1 inference"])


def _series(items, value: str = "kwh") -> pd.Series:
    """Hourly values indexed by timestamp (None -> NaN, never 0)."""
    s = pd.Series({pd.Timestamp(i.timestamp): (np.nan if getattr(i, value) is None else float(getattr(i, value))) for i in items}, dtype="float64")
    return s.sort_index()


def _weather_frame(items) -> pd.DataFrame:
    rows = {pd.Timestamp(w.timestamp): {k: (np.nan if v is None else float(v)) for k, v in w.model_dump(exclude={"timestamp"}).items()} for w in items}
    return pd.DataFrame.from_dict(rows, orient="index").sort_index()


def _others(req) -> Optional[dict]:
    return {m: _series(items) for m, items in req.other_readings.items()} if req.other_readings else None


def _serve(fn, *args):
    try:
        return fn(*args)
    except inference.InferenceError as exc:
        raise HTTPException(exc.status, str(exc)) from exc
    except FileNotFoundError as exc:  # name the file, not its absolute server path
        name = Path(exc.filename).name if exc.filename else "a required file"
        raise HTTPException(503, f"model files not available: {name} is missing") from exc


@router.post(
    "/predict/energy",
    dependencies=[Depends(require_api_key)],
    response_model=S.EnergyPredictResponse,
    summary="Model 2 forecast for one hour (electricity by default; `meter` picks another trained meter)",
    responses={
        401: {"description": "Missing or invalid API key"},
        404: {"description": "unknown building"},
        422: {"description": "invalid or insufficient inputs"},
        503: {"description": "authentication not configured or model or building table not available"},
    },
)
def predict_energy(req: S.EnergyPredictRequest) -> dict:
    request_log.note(building_id=req.building_id, meter=req.meter, horizon=req.horizon_hours)
    t0 = time.perf_counter()
    try:
        res = _serve(inference.predict_energy, req.building_id, req.horizon_hours, pd.Timestamp(req.target_timestamp),
                     _series(req.readings), _weather_frame(req.weather), req.meter, _others(req))
        record_ml_prediction("m2_prediction", req.horizon_hours, time.perf_counter() - t0, success=True)
    except Exception as e:
        record_ml_prediction("m2_prediction", req.horizon_hours, time.perf_counter() - t0, success=False)
        record_ml_error("m2_prediction", type(e).__name__)
        raise
    request_log.note_model(res.get("model"))
    request_log.note(prediction=round(float(res["prediction_kwh"]), 4), unit=res.get("unit"))
    return res


@router.post(
    "/score/anomaly",
    dependencies=[Depends(require_api_key)],
    response_model=S.AnomalyScoreResponse,
    summary="Model 3 anomaly scores and flags for a window of hours",
    responses={
        401: {"description": "Missing or invalid API key"},
        404: {"description": "unknown building or no detector for it"},
        422: {"description": "invalid or insufficient inputs"},
        503: {"description": "authentication not configured or model or building table not available"},
    },
)
def score_anomaly(req: S.AnomalyScoreRequest) -> dict:
    forecasts: Optional[pd.Series] = _series(req.forecasts) if req.forecasts is not None else None
    weather = _weather_frame(req.weather) if req.weather else None
    request_log.note(building_id=req.building_id, meter=req.meter)
    t0 = time.perf_counter()
    try:
        res = _serve(inference.score_anomaly, req.building_id, pd.Timestamp(req.window_start), pd.Timestamp(req.window_end),
                     _series(req.readings), weather, forecasts, req.zscore_threshold, req.episode_gap_hours,
                     req.meter, _others(req))
        record_ml_prediction("m3_anomaly", 1, time.perf_counter() - t0, success=True)
    except Exception as e:
        record_ml_prediction("m3_anomaly", 1, time.perf_counter() - t0, success=False)
        record_ml_error("m3_anomaly", type(e).__name__)
        raise
    request_log.note_model(res.get("model"))
    request_log.note(flagged_hours=res.get("flagged_hours"))
    return res


@router.get("/models", response_model=S.ModelsResponse, summary="Where each model is loaded from")
def models() -> dict:
    return registry.describe()


@router.get("/versions", response_model=S.VersionsResponse, summary="Version history of every registry collection (or one: ?model=)",
            responses={404: {"description": "unknown collection"}, 503: {"description": "version history not available"}})
def versions(model: Optional[str] = None) -> dict:
    from src.green_building import versioning as V
    try:
        data = V.load()
    except (OSError, ValueError) as exc:
        raise HTTPException(503, f"version history not available: {type(exc).__name__}") from exc
    names = V.collections(data)
    if not names:
        raise HTTPException(503, "version history not available: no records")
    if model is not None and model not in names:
        raise HTTPException(404, f"unknown model {model!r}; collections: {', '.join(names)}")
    request_log.note(model=model)
    prod = {n: ((V.production(data, n) or {}).get("label")) for n in names}
    return {"model": model, "collections": names, "production": prod if model is None else {model: prod[model]},
            "versions": [V.public(r) for r in V.records(data, model)],
            "events": [e for e in data["events"] if model is None or e.get("model") == model]}
