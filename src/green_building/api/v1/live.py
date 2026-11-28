"""Live model tabs (/api/v1/live/*): replay 2017 data hour by hour as if live, with simulated drift, detection, verdict
and quick retrain. Owner: platform-live session. Stateless: the browser holds the clock and the drift settings and asks
for the next few hours; every response is recomputed from the request (src/green_building/live/)."""
from __future__ import annotations

import time
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from src.green_building.api.auth import require_api_key

router = APIRouter(prefix="/api/v1/live", tags=["live"])
LIVE_MODELS = ("m1", "m2", "m3", "m4")

DEFAULT = {"building_id": "Fox_assembly_Dixie", "meter": "electricity", "start": "2017-07-03T00:00",
           "drift": {"factors": [{"key": "equipment_added", "intensity": 40, "onset": "2017-07-06T00:00", "ramp_hours": 48,
                                  "mode": "timer"}]},
           "why": "A building with a reliable Model 4 weather card and a clear daily pattern. With this default drift (a pump "
                  "on a timer, phased in over 2 days) the verdict goes from OK to Medium to High within about 8 simulated "
                  "days, and a quick retrain learns the new pattern."}


class FactorIn(BaseModel):
    key: str = Field(..., description="drift factor, see GET /api/v1/live/factors")
    intensity: Optional[float] = Field(None, description="in the factor's unit; default from the catalogue")
    onset: Optional[str] = Field(None, description="local hour the drift starts, e.g. 2017-07-06T00:00")
    ramp_hours: int = Field(0, ge=0, description="hours to reach full strength; 0 = sudden")
    mode: Optional[str] = None


class DriftIn(BaseModel):
    factors: list[FactorIn] = Field(default_factory=list, max_length=6)
    seed: Optional[int] = Field(None, description="same seed + same settings = the same simulated drift")


class StepIn(BaseModel):
    model: str = Field("m2", description="m2 (prediction); m1, m3, m4 follow")
    building_id: str
    meter: str = "electricity"
    sim_time: str = Field(..., description="first hour to return, local time, e.g. 2017-07-03T00:00")
    hours: int = Field(6, ge=1, le=168)
    drift: Optional[DriftIn] = None


class RetrainIn(BaseModel):
    model: str = "m2"
    building_id: str
    meter: str = "electricity"
    latest: str = Field(..., description="the replay's current hour; the last 48 hours up to it are held out")
    drift: Optional[DriftIn] = None


def _run(fn, *a):
    from src.green_building.live import step as S
    try:
        return fn(*a)
    except S.StepError as exc:
        raise HTTPException(exc.status, str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(503, f"{exc.filename or 'a data file'} is not available in this deployment".split("/")[-1]) from exc


@router.get("/factors")
def factors() -> dict:
    """The drift factor catalogue: group, data vs concept drift vs data quality, unit, range, default, modes."""
    from src.green_building.live import factors as F
    return {**F.catalog(), "default": DEFAULT,
            "urgency": [{"level": "OK", "when": "no alert"},
                        {"level": "Watch", "when": "inputs or behaviour changed, forecasts still within normal"},
                        {"level": "Medium", "when": "forecast error above this building's calibrated threshold now"},
                        {"level": "High", "when": "that for 72 hours (all four daily checkpoints), or error at least 2x the threshold"},
                        {"level": "Critical", "when": "the meter itself is failing (stuck, zeros, missing, dead), or error at least 3x the threshold"}]}


@router.post("/step", dependencies=[Depends(require_api_key)])
def live_step(body: StepIn) -> dict:
    """The next replay window for one of the four models, including its model-specific inference and verdict."""
    from src.green_building.live import step as S
    if body.model not in LIVE_MODELS:
        raise HTTPException(422, f"model must be one of {', '.join(LIVE_MODELS)}")
    t0 = time.perf_counter()
    out = _run(S.step, body.building_id, body.meter, body.sim_time, body.hours, body.drift.model_dump() if body.drift else None, body.model)
    out["seconds"] = round(time.perf_counter() - t0, 2)
    return out


@router.post("/retrain", dependencies=[Depends(require_api_key)])
def live_retrain(body: RetrainIn) -> dict:
    """Quick retrain of Model 2 or Model 3 for this building and meter on its recent (drifted) data; a candidate only."""
    from src.green_building.live import anomaly as A
    from src.green_building.live import retrain as R
    fn = {"m2": R.quick_retrain, "m3": A.quick_retrain}.get(body.model)
    if fn is None:
        raise HTTPException(422, "quick retrain is available for m2 and m3 only")
    return _run(fn, body.building_id, body.meter, body.latest, body.drift.model_dump() if body.drift else None)


