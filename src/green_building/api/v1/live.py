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




# ------------------------------------------------------------------ Recommendations tab (read-only, stored results)
REC_FIELDS = ["building_id", "action_id", "action", "description", "reason", "evidence", "triggered_by", "models", "priority_score",
              "severity", "energy_by_meter", "energy_share_of_meter_use", "evidence_count", "confidence", "score_basis",
              "requires_capability_check", "rank"]


@router.get("/recommendations")
def recommendations(building_id: Optional[str] = None, meter: Optional[str] = None, severity: Optional[str] = None,
                    action: Optional[str] = None, model: Optional[str] = None, limit: int = 25) -> dict:
    """The stored recommendations (data/outputs/recommendations), ordered by priority, then by the energy at stake as a
    share of that meter's own annual use (unit-free), then by how many models agree. With a meter filter the second key
    is that meter's figure instead (ranked within the meter). Energy is per meter, in that meter's unit, never added or
    compared across meters. 479 recommendations share the top priority score; the portfolio list also shows the best
    one per action so one action cannot fill it."""
    import numpy as np

    from src.green_building.api import site
    app = site._app()
    r = app.recommendations().copy()
    total_all = len(r)
    if building_id:
        r = r[r["building_id"] == building_id]
    if severity:
        r = r[r["severity"] == severity]
    if action:
        r = r[r["action_id"] == action]
    if model:
        r = r[r["models"].apply(lambda ms: any(model in m for m in ms))]
    if meter:
        r = r[r["triggered_by"].apply(lambda ts: any((t or {}).get("meter") == meter for t in ts))]
    import json
    if "energy_by_meter" not in r:
        raise HTTPException(503, "the stored recommendations predate per-meter energy figures; re-run the recommendations stage")
    ebm = r["energy_by_meter"].apply(lambda v: json.loads(v) if isinstance(v, str) else (v if isinstance(v, list) else []))
    r = r.assign(energy_by_meter=ebm)
    if meter:   # rank within the meter: that meter's own figure, never another meter's
        key = ebm.apply(lambda xs: next((x["value"] for x in xs if x["meter"] == meter), -1.0))
        order = f"priority score, then the {meter} energy at stake (ranked within {meter} only), then number of models agreeing"
    else:
        key = r["energy_share_of_meter_use"].fillna(-1.0)
        order = ("priority score, then energy at stake as a share of that meter's own annual use (unit-free), "
                 "then number of models agreeing")
    r = r.assign(_e=key, _n=r["models"].apply(len)).sort_values(["priority_score", "_e", "_n"], ascending=False)
    top_priority = float(app.recommendations()["priority_score"].max())
    tied = int((app.recommendations()["priority_score"] == top_priority).sum())
    per_action = r.drop_duplicates("action_id") if not building_id else r.iloc[0:0]
    cols = [c for c in REC_FIELDS if c in r.columns]
    rows = r.head(int(np.clip(limit, 1, 200)))[cols]
    return app.clean({"total": len(r), "total_all": total_all, "rows": app.records(rows), "best_per_action": app.records(per_action[cols]),
                      "order": order,
                      "energy_note": ("Energy at stake is shown per meter, in that meter's own unit: kWh for electricity, kWh (converted) "
                                      "for chilled and hot water at the sites whose conversion was checked, and BDG2 native units "
                                      "otherwise. Different meters are never added or compared; each figure is ranked only "
                                      "against the same meter. It is the use above the expected level, not a savings estimate."),
                      "tie": {"top_priority": top_priority, "recommendations_at_top_priority": tied},
                      "facets": {"severity": r["severity"].value_counts().to_dict(),
                                 "action": r.drop_duplicates("action_id").set_index("action_id")["action"].to_dict()},
                      "summary": app._json(app.REPORTS / "recommendations" / "summary.json")})
