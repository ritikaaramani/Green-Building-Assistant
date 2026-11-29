"""Readers for the assistant: the real pipeline files only.

The site's loaders in api/app.py and api/site.py build stand-in rows when a file is missing (floor area 5000 m2,
sine-wave series, 50 invented recommendations, a hardcoded 842). Nothing here goes through them: every reader
opens the real file and raises DataUnavailable when it is not there, so the assistant says the data is not
available instead of answering from invented numbers.

Paths come from config.path (repo locally, GBA_ROOT in tests, the runtime download directory on Vercel). The large
prediction table is read per building through remote_data.building_rows, as the site does.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Optional

import pandas as pd

from src.green_building import remote_data as rd
from src.green_building.config import load_config, path

CFG = load_config()
METERS: list[str] = list(CFG["meters"])
UNITS: dict = dict(CFG.get("units", {}))


class DataUnavailable(Exception):
    """A file the answer needs is not in this deployment (the message is a repo-relative path, never a secret)."""


def unified() -> Path:
    return path("unified", CFG)


def outputs() -> Path:
    return path("outputs", CFG)


def reports() -> Path:
    return path("reports", CFG)


# repo-relative labels shown as sources (the same in every environment)
FILES = {
    "buildings": "data/processed/unified/buildings.parquet",
    "daily": "data/processed/unified/building_daily.parquet",
    "efficiency": "data/outputs/efficiency/efficiency.parquet",
    "performance": "data/outputs/performance/performance.parquet",
    "episodes": "data/outputs/anomaly/episodes.parquet",
    "recommendations": "data/outputs/recommendations/recommendations.parquet",
    "m2_h1": "reports/phase1/prediction/per_building_h1_test.csv",
    "m2_h24": "reports/phase1/prediction/per_building_h24_test.csv",
    "predictions_h24": "data/outputs/prediction/predictions_h24.parquet",
    "versions": "reports/phase3/model_versions.json",
}


def _parquet(p: Path, label: str, columns: Optional[list[str]] = None) -> pd.DataFrame:
    if not p.exists():
        raise DataUnavailable(label)
    try:
        return pd.read_parquet(p, columns=columns)
    except (OSError, ValueError) as exc:
        raise DataUnavailable(label) from exc


@lru_cache(maxsize=4)
def _buildings(p: str) -> pd.DataFrame:
    return _parquet(Path(p), FILES["buildings"]).set_index("building_id")


def buildings() -> pd.DataFrame:
    return _buildings(str(unified() / "buildings.parquet"))


@lru_cache(maxsize=4)
def _efficiency(p: str) -> pd.DataFrame:
    return _parquet(Path(p), FILES["efficiency"])


def efficiency() -> pd.DataFrame:
    return _efficiency(str(outputs() / "efficiency" / "efficiency.parquet"))


@lru_cache(maxsize=4)
def _performance(p: str) -> pd.DataFrame:
    return _parquet(Path(p), FILES["performance"])


def performance() -> pd.DataFrame:
    return _performance(str(outputs() / "performance" / "performance.parquet"))


@lru_cache(maxsize=4)
def _episodes(p: str) -> pd.DataFrame:
    return _parquet(Path(p), FILES["episodes"])


def episodes() -> pd.DataFrame:
    """Model 3 episodes (electricity; the published detector)."""
    return _episodes(str(outputs() / "anomaly" / "episodes.parquet"))


@lru_cache(maxsize=4)
def _recommendations(p: str) -> pd.DataFrame:
    r = _parquet(Path(p), FILES["recommendations"])
    for c in ("models", "evidence"):
        if c in r:
            r[c] = r[c].apply(lambda v: json.loads(v) if isinstance(v, str) else (list(v) if v is not None else []))
    return r


def recommendations() -> pd.DataFrame:
    return _recommendations(str(outputs() / "recommendations" / "recommendations.parquet"))


@lru_cache(maxsize=16)
def _meter_totals(p: str, meter: str) -> pd.DataFrame:
    """Per building and year: total of one meter (its own unit) and the number of days with readings.
    Days without readings are left out (never counted as zero)."""
    cols = ["building_id", "date", f"{meter}_total", f"{meter}_hours"]
    d = _parquet(Path(p), FILES["daily"], columns=cols)
    d = d[d[f"{meter}_hours"].fillna(0) > 0].dropna(subset=[f"{meter}_total"])
    d = d.assign(year=pd.to_datetime(d["date"]).dt.year)
    g = d.groupby(["building_id", "year"]).agg(total=(f"{meter}_total", "sum"), days=("date", "size")).reset_index()
    return g


def meter_totals(meter: str) -> pd.DataFrame:
    if meter not in METERS:
        raise DataUnavailable(FILES["daily"])
    return _meter_totals(str(unified() / "building_daily.parquet"), meter)


@lru_cache(maxsize=4)
def _m2_test(p: str, label: str) -> pd.DataFrame:
    q = Path(p)
    if not q.exists():
        raise DataUnavailable(label)
    return pd.read_csv(q).set_index("building_id")


def m2_test_metrics(horizon: int) -> pd.DataFrame:
    """Model 2 per-building test-period accuracy (electricity), from the committed evaluation report."""
    return _m2_test(str(reports() / "prediction" / f"per_building_h{horizon}_test.csv"), FILES[f"m2_h{horizon}"])


def last_day_forecast(building_id: str) -> pd.DataFrame:
    """Model 2 day-ahead (t+24 h) forecasts vs actuals for the last day of BDG2 (2017-12-31), electricity."""
    import pyarrow.dataset as pds
    p = outputs() / "prediction" / "predictions_h24.parquet"
    try:
        t = rd.building_rows(p, building_id, columns=["timestamp", "split", "actual", "xgboost"],
                             filter=pds.field("timestamp") >= pd.Timestamp("2017-12-31")).to_pandas()
    except (FileNotFoundError, OSError, ValueError, RuntimeError) as exc:
        raise DataUnavailable(FILES["predictions_h24"]) from exc
    return t.sort_values("timestamp") if len(t) else t


def versions() -> dict:
    from src.green_building import versioning as V
    try:
        data = V.load()
    except (OSError, ValueError) as exc:
        raise DataUnavailable(FILES["versions"]) from exc
    names = V.collections(data)
    if not names:
        raise DataUnavailable(FILES["versions"])
    return {"collections": names,
            "production": {n: (V.production(data, n) or {}).get("label") for n in names},
            "records": {n: [{"label": r.get("label"), "status": r.get("status"), "created_at": r.get("created_at"),
                             "promoted_at": r.get("promoted_at")} for r in V.records(data, n)] for n in names}}


def clear_caches() -> None:
    for f in (_buildings, _efficiency, _performance, _episodes, _recommendations, _meter_totals, _m2_test):
        f.cache_clear()
