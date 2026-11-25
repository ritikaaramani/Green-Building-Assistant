"""GET /api/v1/monitoring: drift results for one scenario and meter, served from data/monitoring/drift_results.json.

Drift is computed in batch (src/green_building/monitoring, `dvc repro drift`); this route only reads the file, so it
is cheap enough for Vercel. Response shape = the contract agreed with the dashboard (docs/DRIFT.md "Contract").
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Optional

from fastapi import APIRouter, HTTPException, Query

from src.green_building.api.v1 import request_log
from src.green_building.config import ROOT

router = APIRouter(prefix="/api/v1", tags=["v1 monitoring"])

RESULTS = Path("data") / "monitoring" / "drift_results.json"
SCENARIOS = ["none", "heatwave", "sensor_fault", "new_equipment", "schedule_change"]
_cache: dict[str, Any] = {"key": None, "data": None}


def results_file() -> Path:
    return Path(os.environ.get("GBA_ROOT", ROOT)) / RESULTS


def _load() -> dict:
    f = results_file()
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
