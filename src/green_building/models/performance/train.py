"""Model 4 (building performance analysis): training.

    python -m src.green_building.models.performance.train [--reuse-cards]

Fits the change-point model of every building x meter on 2016, evaluates it on 2017 H1 / H2, computes schedule KPIs
and peer flags, and trains the Random Forest drivers model. Writes data/outputs/performance/performance.parquet,
artifacts/models/phase1/performance/ and reports/phase1/performance/ (the published results: run it only to
retrain). The code is in analysis.py; this is the same as the DVC stage `performance` (`dvc repro performance`,
which runs `python -m src.green_building.models.performance.analysis`). `--reuse-cards` keeps the stored cards.
"""
from __future__ import annotations

import json
import sys

from src.green_building.models.performance.analysis import run

__all__ = ["run"]

if __name__ == "__main__":
    print(json.dumps(run(reuse_cards="--reuse-cards" in sys.argv), indent=2, default=str)[:5000])
