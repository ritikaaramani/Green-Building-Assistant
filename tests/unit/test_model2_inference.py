from pathlib import Path

import pytest
from fastapi.testclient import TestClient

# inference_api loads the legacy Model 2 files and opens the BDG2 feature parquet at import time,
# so the module can only be imported where those DVC-tracked files exist (not in CI).
# The code is live: src/green_building/api/app.py mounts it at /model2-legacy, so this stays in tests/
# and is marked `data` (the parquets come from data/processed/bdg2.dvc; the model files are in Git).
_ROOT = Path(__file__).resolve().parents[2]
_REQUIRED = [_ROOT / "data/processed/bdg2/features/features.parquet",
             _ROOT / "data/processed/bdg2/features/target.parquet",
             _ROOT / "models/energy_prediction/xgboost_model.json",
             _ROOT / "models/energy_prediction/dummy_regressor.pkl",
             _ROOT / "models/energy_prediction/feature_columns.json"]
_missing = [str(p.relative_to(_ROOT)) for p in _REQUIRED if not p.exists()]
pytestmark = [pytest.mark.data,
              pytest.mark.skipif(bool(_missing), reason="needs DVC data (legacy Model 2 feature set not pulled; "
                                 f"run `dvc pull data/processed/bdg2.dvc`): missing {_missing}")]


@pytest.fixture(scope="module")
def client() -> TestClient:
    # imported lazily: the import itself opens the parquet files
    from src.green_building.models.energy_prediction.inference_api import app
    return TestClient(app)


def test_health_reports_training_schema(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["feature_columns"] == 18


@pytest.mark.parametrize("endpoint", ["/predict", "/predict_range"])
@pytest.mark.parametrize("key,status", [(None, 401), ("wrong", 401), ("test-key", 422)])
def test_legacy_prediction_auth(client, monkeypatch, endpoint, key, status):
    monkeypatch.setenv("GBA_API_KEY", "test-key")
    headers = {} if key is None else {"X-API-Key": key}
    assert client.get(endpoint, headers=headers).status_code == status


def test_known_prediction_matches_saved_feature_schema(client: TestClient, monkeypatch) -> None:
    monkeypatch.setenv("GBA_API_KEY", "test-key")
    response = client.get("/predict", headers={"X-API-Key": "test-key"}, params={"building_id": "Panther_education_Janis", "timestamp": "2016-06-26 16:00:00"})
    assert response.status_code == 200
    body = response.json()
    assert body["feature_schema_matches_training"] is True
    assert body["actual_next_hour"] == 22.7624
    assert body["absolute_error"] is not None
