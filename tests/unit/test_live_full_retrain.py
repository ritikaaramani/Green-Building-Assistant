"""Full retrain (scripts/full_retrain.py, POST /api/v1/live/full-retrain) without training or W&B: the endpoint's checks,
the next version label and where a registered version's model files are read from."""
from __future__ import annotations

import os

import pytest

KEY = {"X-API-Key": "test-key"}


@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient

    from src.green_building.api.app import app
    os.environ["GBA_API_KEY"] = "test-key"
    return TestClient(app)


def test_full_retrain_needs_the_api_key_and_a_2017_h1_date(client):
    assert client.post("/api/v1/live/full-retrain", json={}).status_code in (401, 403)
    for bad in ("2017-07-01", "2016-12-01", "not-a-date"):
        assert client.post("/api/v1/live/full-retrain", json={"until": bad}, headers=KEY).status_code == 422
    assert client.get("/api/v1/live/full-retrain/nope").status_code == 404


def test_on_vercel_full_retrain_goes_to_github_actions(client, monkeypatch):
    monkeypatch.setenv("VERCEL", "1")                 # no local process; without the GitHub token it says what is missing
    monkeypatch.delenv("GBA_GITHUB_TOKEN", raising=False)
    r = client.post("/api/v1/live/full-retrain", json={"until": "2017-06-01"}, headers=KEY)
    assert r.status_code == 503 and "GitHub" in r.json()["detail"]


def test_next_label_is_one_above_the_highest_registered_version(monkeypatch, tmp_path):
    from scripts import full_retrain as F
    from scripts import train_m2_version as T
    monkeypatch.setattr(T, "dirs", lambda label: (tmp_path / "m" / label, tmp_path / "r" / label))
    hist = {"versions": [{"model": "gba-prediction", "label": x} for x in ("v0", "v1", "v3")]
            + [{"model": "gba-efficiency", "label": "v9"}]}
    assert F.next_label(hist) == "v4"
    (tmp_path / "r" / "v4").mkdir(parents=True)          # a folder already on disk is never reused
    assert F.next_label(hist) == "v5"


def test_settings_are_the_measured_ones():
    from scripts import full_retrain as F
    assert F.ROWS_PER_BUILDING == 2500 and F.MAX_ESTIMATORS == 600 and F.LEARNING_RATE == {1: 0.1, 24: 0.1}


def test_registered_model_files_are_read_from_their_own_folders_even_when_outputs_are_redirected(monkeypatch, tmp_path):
    from scripts import train_m2_version as T
    from src.green_building.config import load_config, path
    cfg = load_config()
    monkeypatch.setattr(T, "dirs", lambda label: (tmp_path / label, tmp_path / label))
    assert T._model_file("v0", 1, cfg) == path("models", cfg) / "prediction" / "xgb_h1.json"
    assert T._model_file("v3", 24, cfg, "features") == T.ROOT / "artifacts" / "models" / "phase3" / "prediction" / "v3" / "features_h24.json"
