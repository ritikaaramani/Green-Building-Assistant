"""Model 3 (energy anomaly detection): the model.

One detector per building (`BuildingDetector`, defined in detector.py): an Isolation Forest on features of Model 2's
t+1h residual (normalised residual, its 6-h and 24-h rolling means, deviation from the building's time-of-week
median, hour and weekend), plus a z-score rule on the normalised residual. An hour is anomalous when either rule fires;
severity comes from the detector's 99.5% / 99.9% training score quantiles. Flagged hours are merged into episodes.

    from src.green_building.models.anomaly import model
    det = model.load("Bear_assembly_Angel")                    # artifacts/models/phase1/anomaly/detectors/<id>.joblib
    scored = model.score(det, rows, cfg)                        # rows: timestamp, actual, xgboost (Model 2 forecast)
    eps = model.episodes(scored)

Training: train.py (`python -m src.green_building.models.anomaly.train [--meter steam]`). Testing: test.py.
"""
from __future__ import annotations

from pathlib import Path

from src.green_building.config import load_config
from src.green_building.models.anomaly.detector import (FEATURES, BuildingDetector, episodes, fit_building, make_features,
                                                        postprocess, score, suppress_transitions)
from src.green_building.models.anomaly.train import detector_file, dirs, load_detector

__all__ = ["FEATURES", "BuildingDetector", "episodes", "fit_building", "make_features", "postprocess", "score",
           "suppress_transitions", "model_dir", "model_file", "load"]


def model_dir(meter: str = "electricity", cfg: dict | None = None) -> Path:
    """artifacts/models/phase1/anomaly (electricity) or anomaly_meters/<meter>."""
    return dirs(cfg or load_config(), meter)[1]


def model_file(building_id: str, meter: str = "electricity", cfg: dict | None = None) -> Path:
    return detector_file(model_dir(meter, cfg), building_id)


def load(building_id: str, meter: str = "electricity", cfg: dict | None = None) -> BuildingDetector:
    f = model_file(building_id, meter, cfg)
    if not f.exists():
        raise FileNotFoundError(f"{f} not found: no detector for {building_id} ({meter}), or run `dvc pull dvc.yaml`")
    return load_detector(model_dir(meter, cfg), building_id)
