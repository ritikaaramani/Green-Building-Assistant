"""Authentication contract for protected v1 inference routes."""
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from src.green_building.api.v1.routes import router


@pytest.mark.parametrize("endpoint", ["/api/v1/predict/energy", "/api/v1/score/anomaly"])
@pytest.mark.parametrize("configured, supplied, expected", [
    ("test-key", None, 401),
    ("test-key", "wrong-key", 401),
    ("test-key", "test-key", 422),
    (None, None, 503),
])
def test_authentication(monkeypatch, endpoint, configured, supplied, expected):
    if configured is None:
        monkeypatch.delenv("GBA_API_KEY", raising=False)
    else:
        monkeypatch.setenv("GBA_API_KEY", configured)
    app = FastAPI()
    app.include_router(router)
    headers = {} if supplied is None else {"X-API-Key": supplied}
    with TestClient(app) as client:
        assert client.post(endpoint, json={}, headers=headers).status_code == expected
