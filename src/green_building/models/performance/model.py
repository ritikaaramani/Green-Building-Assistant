"""Model 4 (building performance analysis): the model.

A. Change-point model per building x meter (ASHRAE Guideline 14 style), fitted on 2016 daily data:
       daily use = baseload + weekend offset x weekend + heating slope x max(0, Th - T) + cooling slope x max(0, T - Tc)
   with the form (1P, 3P heating, 3P cooling, 5P) chosen by BIC and non-negative slopes. The fitted parameters are
   stored as "performance cards" (data/outputs/performance/performance.parquet) together with schedule KPIs and
   peer-relative flags.
B. Random Forest drivers model (artifacts/models/phase1/performance/rf_drivers.joblib): log10 daily electricity per m²
   from weather, calendar and building metadata, used for driver importance only.

    from src.green_building.models.performance import model
    cards = model.load_cards()
    fit = model.card_fit(cards.iloc[0])
    kwh_per_day = model.predict_cp(fit, temperature_c, weekend)    # arrays

Training: train.py (`python -m src.green_building.models.performance.train`). Testing: test.py.
"""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.green_building.config import load_config, path
from src.green_building.models.performance.analysis import MIN_DAYS, fit_changepoint, fit_stats, predict_cp

__all__ = ["MIN_DAYS", "fit_changepoint", "fit_stats", "predict_cp", "cards_file", "load_cards", "card_fit", "rf_file", "load_rf"]


def cards_file(cfg: dict | None = None) -> Path:
    return path("outputs", cfg or load_config()) / "performance" / "performance.parquet"


def load_cards(cfg: dict | None = None) -> pd.DataFrame:
    f = cards_file(cfg)
    if not f.exists():
        raise FileNotFoundError(f"{f} not found: run `dvc pull dvc.yaml` (or train.py)")
    return pd.read_parquet(f)


def card_fit(card: pd.Series) -> dict:
    """The fitted change-point model of one card, in the form predict_cp() takes."""
    th = None if pd.isna(card["heating_balance_c"]) else float(card["heating_balance_c"])
    tc = None if pd.isna(card["cooling_balance_c"]) else float(card["cooling_balance_c"])
    beta = [float(card["baseload_daily"]), float(card["weekend_offset_daily"])]
    if th is not None:
        beta.append(float(card["heating_slope_per_c_day"]))
    if tc is not None:
        beta.append(float(card["cooling_slope_per_c_day"]))
    return {"form": card["model_form"], "th": th, "tc": tc, "beta": np.array(beta)}


def rf_file(cfg: dict | None = None) -> Path:
    return path("models", cfg or load_config()) / "performance" / "rf_drivers.joblib"


def load_rf(cfg: dict | None = None) -> dict:
    """{"model": RandomForestRegressor, "features": [...], "target": ...}"""
    return joblib.load(rf_file(cfg))
