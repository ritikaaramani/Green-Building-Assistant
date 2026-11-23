"""Model 1 (energy efficiency assessment): training.

    python -m src.green_building.models.efficiency.train

Builds the 2016 peer distributions, scores every building (2016 percentile, band, bootstrap confidence) and its
2017 intensity against them, and evaluates stability 2016 vs 2017. Writes artifacts/models/phase1/efficiency/,
data/outputs/efficiency/efficiency.parquet and reports/phase1/efficiency/metrics.json (the published results:
run it only to retrain). The code is in benchmark.py; this is the same as the DVC stage `efficiency`
(`dvc repro efficiency`, which runs `python -m src.green_building.models.efficiency.benchmark`).
"""
from __future__ import annotations

import json

from src.green_building.models.efficiency.benchmark import run

__all__ = ["run"]

if __name__ == "__main__":
    print(json.dumps(run(), indent=2, default=str))
