"""Read-only access to one building's hourly readings (every meter) and its site's hourly weather, 2016-2017.
Missing readings stay NaN; nothing is written. Local files first, DagsHub reads on Vercel (remote_data)."""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.green_building import remote_data as rd
from src.green_building.config import load_config, path

FIRST, LAST = pd.Timestamp("2016-01-01 00:00"), pd.Timestamp("2017-12-31 23:00")
GRID = pd.date_range(FIRST, LAST, freq="h")
WEATHER = ["airTemperature", "dewTemperature", "cloudCoverage", "windSpeed", "seaLvlPressure", "windDirection",
           "precipDepth1HR", "precipDepth6HR", "precip_trace"]


class LiveDataError(Exception):
    def __init__(self, status: int, msg: str):
        super().__init__(msg)
        self.status = status


def meters() -> list[str]:
    return list(load_config()["meters"])


@lru_cache(maxsize=24)
def building_hourly(building_id: str, site_id: str) -> pd.DataFrame:
    """Every meter of the building on the full 2016-2017 hourly grid (NaN = no reading or no meter)."""
    unified = path("unified", load_config())
    t = rd.building_rows(unified / "panel_hourly", building_id, columns=["timestamp", *meters()],
                         partition={"site_id": site_id}).to_pandas()
    if t.empty:
        raise LiveDataError(404, f"no hourly readings for {building_id}")
    return t.set_index("timestamp").sort_index().reindex(GRID).astype("float64")


@lru_cache(maxsize=8)
def site_weather(site_id: str) -> pd.DataFrame:
    """The site's hourly weather on the full grid (NaN where nothing was observed)."""
    f = path("unified", load_config()) / "weather_hourly.parquet"
    src = f if f.exists() else rd.local_file(f)
    cols = [c for c in WEATHER if c in pq.read_schema(src).names]
    w = pq.read_table(src, columns=["timestamp", *cols], filters=[("site_id", "=", site_id)]).to_pandas()
    return w.set_index("timestamp").sort_index().reindex(GRID).astype("float64")


def window(building_id: str, site_id: str, start: pd.Timestamp, end: pd.Timestamp) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(readings of every meter, site weather) for [start, end], copies, clipped to the data's range."""
    s, e = max(start, FIRST), min(end, LAST)
    return building_hourly(building_id, site_id).loc[s:e].copy(), site_weather(site_id).loc[s:e].copy()


def has_meter(building_id: str, site_id: str, meter: str) -> bool:
    y = building_hourly(building_id, site_id)[meter].to_numpy()
    return bool(np.isfinite(y).any())
