"""GET /api/v1/monitoring: drift results for one scenario and meter, served from data/monitoring/drift_results.json.
POST /api/v1/monitoring/check: live drift check of one building-meter week sent by the caller.

Drift is computed in batch (src/green_building/monitoring, `dvc repro drift`); GET only reads the file, so it is cheap
enough for Vercel. POST runs the per-building and site checks of the batch with its calibrated thresholds on the week
it receives (monitoring/live.py; reference = 2016 daily totals and site weather, both in the Vercel data). Response
shapes = the contract agreed with the dashboard (docs/DRIFT.md "Contract").
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from datetime import datetime, timedelta
from typing import Any, Optional

import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.green_building.api.v1 import request_log
from src.green_building.api.v1.schemas import METER_FIELD_DESC, Forecast, Meter, Reading, WeatherHour, _fmt, _no_duplicates, _on_the_hour

router = APIRouter(prefix="/api/v1", tags=["v1 monitoring"])

RESULTS = Path("data") / "monitoring" / "drift_results.json"
SCENARIOS = ["none", "heatwave", "sensor_fault", "new_equipment", "schedule_change"]
_cache: dict[str, Any] = {"key": None, "data": None}


def results_file() -> Path:
    if os.environ.get("GBA_ROOT"):
        return Path(os.environ["GBA_ROOT"]) / RESULTS
    from src.green_building.runtime_files import repo_path
    return repo_path(RESULTS.as_posix())


def _load() -> dict:
    f = results_file()
    gz = f.with_name(f.name + ".gz")   # Vercel stores the file gzipped (deployment/vercel/fetch_data.py)
    if not f.exists() and gz.exists():
        f = gz
    if not f.exists():
        try:  # Vercel: DVC outputs missing locally are read from DagsHub when credentials are set
            from src.green_building import remote_data as rd
            if rd.enabled() and rd.available(RESULTS):
                f = rd.local_file(RESULTS)
        except Exception:  # pragma: no cover - remote access is optional
            pass
    if not f.exists():
        raise HTTPException(503, "drift results not available in this deployment (data/monitoring/drift_results.json)")
    key = (str(f), f.stat().st_mtime_ns)
    if _cache["key"] != key:
        if f.suffix == ".gz":
            import gzip
            with gzip.open(f, "rt", encoding="utf-8") as fh:
                _cache["data"] = json.load(fh)
        else:
            _cache["data"] = json.loads(f.read_text(encoding="utf-8"))
        _cache["key"] = key
    return _cache["data"]


@router.get("/monitoring")
def monitoring(scenario: str = Query("none", description="none | heatwave | sensor_fault | new_equipment | schedule_change"),
               meter: str = Query("electricity", description="meter type, e.g. electricity, chilledwater, steam")) -> dict:
    request_log.note(scenario=scenario, meter=meter)
    data = _load()
    sc: Optional[dict] = data.get("scenarios", {}).get(scenario)
    if sc is None:
        raise HTTPException(404, f"unknown scenario '{scenario}'; one of {', '.join(data.get('scenarios', {}) or SCENARIOS)}")
    by_meter = sc.get("by_meter", {})
    if meter not in by_meter:
        raise HTTPException(404, f"no drift results for meter '{meter}'; one of {', '.join(sorted(by_meter))}")
    return {"reference": sc["reference"], "scenario": sc["scenario"], "drift_start": sc["drift_start"],
            "windows": [w for w in sc["windows"] if w["meter"] == meter],
            "summary": by_meter[meter]["summary"], "thresholds": by_meter[meter]["thresholds"]}


# ------------------------------------------------------------------ POST /api/v1/monitoring/check
WEEK_H = 168


class MonitoringCheckRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", json_schema_extra={"example": {
        "building_id": "Bear_education_Wm", "meter": "electricity", "window_start": "2017-10-02T00:00:00",
        "readings": [{"timestamp": "2017-10-02T00:00:00", "kwh": 412.0}, "... one per hour to 2017-10-08T23:00:00"],
        "weather": [{"timestamp": "2017-10-02T00:00:00", "airTemperature": 17.8, "dewTemperature": 11.1,
                     "windSpeed": 2.6, "cloudCoverage": 2}, "..."]}})
    building_id: str = Field(min_length=1, description="BDG2 building id with drift thresholds for `meter`.")
    meter: Meter = Field("electricity", description=METER_FIELD_DESC)
    window_start: datetime = Field(description=f"First hour of the {WEEK_H}-hour window, site-local, naive, at midnight, "
                                               "2017-01-01 or later (the reference is the same weeks of 2016).")
    readings: list[Reading] = Field(min_length=1, description=f"Hourly readings of `meter` in the window (at most {WEEK_H}). "
                                                              "Omitted or null hours count as missing, never as 0.")
    weather: Optional[list[WeatherHour]] = Field(None, description="Site weather by hour in the window; needed for the site "
                                                                   "weather check (air temperature, dew point, wind, cloud cover).")
    forecasts: Optional[list[Forecast]] = Field(None, description="Optional Model 2 t+1 h forecasts for hours of the window "
                                                                  "(e.g. from /api/v1/score/anomaly); needed for the error check.")

    @model_validator(mode="after")
    def _consistent(self) -> "MonitoringCheckRequest":
        _on_the_hour(self.window_start, "window_start")
        if self.window_start.hour:
            raise ValueError(f"window_start must be at midnight (the 2016 reference is built from whole days), got {_fmt(self.window_start)}")
        if self.window_start < datetime(2017, 1, 1):
            raise ValueError("window_start must be 2017-01-01 or later: the reference is the same weeks of 2016")
        end = self.window_start + timedelta(hours=WEEK_H)
        for what, items in (("readings", self.readings), ("weather", self.weather or []), ("forecasts", self.forecasts or [])):
            _no_duplicates(items, what)
            out = [i.timestamp for i in items if not self.window_start <= i.timestamp < end]
            if out:
                raise ValueError(f"{what}: {len(out)} hour(s) outside the window {_fmt(self.window_start)} … "
                                 f"{_fmt(end - timedelta(hours=1))}, e.g. {_fmt(out[0])}")
        return self


def _hourly(items, start: pd.Timestamp, value: str = "kwh") -> np.ndarray:
    idx = pd.date_range(start, periods=WEEK_H, freq="h")
    s = pd.Series({pd.Timestamp(i.timestamp): (np.nan if getattr(i, value) is None else float(getattr(i, value))) for i in items},
                  dtype="float64")
    return s.reindex(idx).to_numpy()


@router.post("/monitoring/check", summary="Live drift check of one building-meter week (per-building and site checks)",
             responses={404: {"description": "unknown building or no thresholds for the meter"},
                        422: {"description": "invalid inputs"}, 503: {"description": "reference data not available"}})
def monitoring_check(req: MonitoringCheckRequest) -> dict:
    from src.green_building.monitoring import live
    from src.green_building.serving import inference
    request_log.note(building_id=req.building_id, meter=req.meter)
    try:
        b = inference.buildings_table()
    except inference.InferenceError as exc:
        raise HTTPException(exc.status, str(exc)) from exc
    row = b[b["building_id"] == req.building_id]
    if row.empty:
        raise HTTPException(404, f"unknown building_id {req.building_id!r}")
    start = pd.Timestamp(req.window_start)
    weather = None
    if req.weather:
        weather = pd.DataFrame.from_dict({pd.Timestamp(w.timestamp): {k: (np.nan if v is None else float(v))
                                                                       for k, v in w.model_dump(exclude={"timestamp"}).items()}
                                          for w in req.weather}, orient="index").sort_index()
    try:
        res = live.check_week(req.building_id, req.meter, str(row["site_id"].iat[0]), start, _hourly(req.readings, start),
                              weather, _hourly(req.forecasts, start) if req.forecasts else None)
        request_log.note(alerts=len(res["alerts"]))
        return res
    except live.LiveError as exc:
        raise HTTPException(exc.status, str(exc)) from exc
    except FileNotFoundError as exc:
        name = Path(exc.filename).name if exc.filename else "a required file"
        raise HTTPException(503, f"drift thresholds not available: {name} is missing") from exc
