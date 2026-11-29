"""Model 2 (energy consumption prediction): the model.

XGBoost regressor, one per horizon (t+1h, t+24h), trained on all buildings. Input: one row per building and hour
with lags and rolling statistics of the building's electricity, each divided by the building's mean of the 168 hours
before the issue time ("scale"), plus weather at the target hour, calendar and static building features. Output: the
ratio to that scale; kWh = max(output, 0) x scale.

    from src.green_building.models.prediction import model
    m = model.load(1)                                   # artifacts/models/phase1/prediction/xgb_h1.json
    d = model.design(["Bear_assembly_Angel"], h=1)       # feature arrays for these buildings
    kwh = model.predict(m, d, ti, bi)                    # ti: hour indices into d.index, bi: building indices

Training: train.py (`python -m src.green_building.models.prediction.train`). Testing: test.py.
The per-meter models (chilledwater, steam, ...) are in train_meters.py; `load(h, meter=...)` loads them too.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.green_building.config import load_config, path
from src.green_building.features import timeseries as fts
from src.green_building.models.prediction.train import (CALENDAR, STATIC, WEATHER, Design, build_design, eligible, lag_set,
                                                        metrics, predict_kwh)

__all__ = ["CALENDAR", "STATIC", "WEATHER", "Design", "build_design", "eligible", "lag_set", "metrics",
           "model_file", "load", "design", "predict"]


def model_file(h: int, meter: str = "electricity", cfg: dict | None = None) -> Path:
    """Saved model of horizon `h`: prediction/xgb_h{h}.json (electricity) or prediction_meters/<meter>/xgb_h{h}.json."""
    base = path("models", cfg or load_config())
    return base / "prediction" / f"xgb_h{h}.json" if meter == "electricity" else base / "prediction_meters" / meter / f"xgb_h{h}.json"


def load(h: int, meter: str = "electricity", cfg: dict | None = None):
    from xgboost import XGBRegressor
    f = model_file(h, meter, cfg)
    if not f.exists():
        raise FileNotFoundError(f"{f} not found: run `dvc pull dvc.yaml` (or train.py)")
    m = XGBRegressor()
    m.load_model(f)
    return m


def design(buildings: list[str], h: int, cfg: dict | None = None) -> Design:
    """Electricity feature arrays for `buildings`, built with the pipeline's own code (same result per building as in
    training, because every feature depends only on that building's own series, its site's weather and its metadata)."""
    unified = path("unified", cfg or load_config())
    y = fts.load_meter_wide(unified, "electricity")
    missing = [b for b in buildings if b not in y.columns]
    if missing:
        raise KeyError(f"no electricity meter: {missing}")
    y = y[buildings]
    meta = pd.read_parquet(unified / "buildings.parquet")
    sites = meta.set_index("building_id").loc[buildings, "site_id"]
    weather = {v: fts.site_weather_wide(unified, v, sites, y.index) for v in WEATHER}
    return build_design(h, y, weather, fts.building_static(meta, buildings))


def predict(model, d: Design, ti: np.ndarray, bi: np.ndarray) -> np.ndarray:
    """kWh forecasts for the (hour index, building index) pairs."""
    return predict_kwh(model, d, np.asarray(ti), np.asarray(bi))
