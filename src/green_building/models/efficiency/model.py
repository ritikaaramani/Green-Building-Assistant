"""Model 1 (energy efficiency assessment): the model.

A peer benchmark (no invented labels; BDG2 has no usable efficiency label). For each meter, a building's 2016 energy
use intensity (annualised monthly consumption per m² of floor area) is placed in the distribution of its peer group
(electricity: same primary use; other meters: same site and use, falling back to the site). The percentile gives the
band: efficient (< 33.3), typical, inefficient (> 66.7). Bootstrap resampling of days gives a confidence; low
confidence -> "uncertain"; more than 5x the peer median -> "check_data" (too_high); dead all of 2016 or intensity 0 -> "check_data" (no_valid_readings), not ranked and not a peer. The fitted "model" is the 2016 peer
distributions (artifacts/models/phase1/efficiency/peer_distributions.parquet: n, median, p33, p67 per group).

    from src.green_building.models.efficiency import model
    peers = model.load()                           # peer distributions
    band = model.band_of(np.array([72.0]), [33.333, 66.667])   # -> ["inefficient"]

Training: train.py (`python -m src.green_building.models.efficiency.train`). Testing: test.py.
The CBECS 2018 classifier (model1_*.py) is the separate legacy Model 1 and is not part of this model.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.green_building.config import load_config, path
from src.green_building.models.efficiency.benchmark import (BANDS, band_of, bootstrap_intensity, intensities, monthly_intensity,
                                                            percentile_in)

__all__ = ["BANDS", "band_of", "bootstrap_intensity", "intensities", "monthly_intensity", "percentile_in", "model_file", "load"]


def model_file(cfg: dict | None = None) -> Path:
    return path("models", cfg or load_config()) / "efficiency" / "peer_distributions.parquet"


def load(cfg: dict | None = None) -> pd.DataFrame:
    f = model_file(cfg)
    if not f.exists():
        raise FileNotFoundError(f"{f} not found: run `dvc pull dvc.yaml` (or train.py)")
    return pd.read_parquet(f)
