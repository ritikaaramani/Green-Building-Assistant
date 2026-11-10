from pathlib import Path

import pytest
from fastapi.testclient import TestClient

# inference_api loads the legacy Model 2 files and opens the BDG2 feature parquet at import time,
# so the module can only be imported where those DVC-tracked files exist (not in CI).
_ROOT = Path(__file__).resolve().parents[2]
_REQUIRED = [_ROOT / "data/processed/bdg2/features/features.parquet",
             _ROOT / "data/processed/bdg2/features/target.parquet",
             _ROOT / "models/energy_prediction/xgboost_model.json",
             _ROOT / "models/energy_prediction/dummy_regressor.pkl",
             _ROOT / "models/energy_prediction/feature_columns.json"]
_missing = [str(p.relative_to(_ROOT)) for p in _REQUIRED if not p.exists()]
if _missing:
    pytest.skip(f"legacy Model 2 inference files not present: {_missing}", allow_module_level=True)

from src.green_building.models.energy_prediction.inference_api import app  # noqa: E402


client = TestClient(app)


def test_health_reports_training_schema() -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["feature_columns"] == 18


def test_known_prediction_matches_saved_feature_schema() -> None:
    response = client.get("/predict", params={"building_id": "Panther_education_Janis", "timestamp": "2016-06-26 16:00:00"})
    assert response.status_code == 200
    body = response.json()
    assert body["feature_schema_matches_training"] is True
    assert body["actual_next_hour"] == 22.7624
    assert body["absolute_error"] is not None