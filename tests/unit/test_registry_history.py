"""serving/registry.py history mode (GBA_MODEL_SOURCE=history, opt-in): gba-prediction is served from the folder of the
history's production label. Offline: temporary history copy and temporary model folders (no DVC data, no W&B)."""
from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from src.green_building import versioning as V
from src.green_building.serving import registry

REPO = Path(__file__).resolve().parents[2]


@pytest.fixture
def env(monkeypatch, tmp_path):
    hist = tmp_path / "history.json"
    shutil.copy(REPO / "tests" / "fixtures" / "versioning" / "model_versions_before_wandb_run.json", hist)   # v1/v2 not logged yet
    monkeypatch.setenv(V.ENV_FILE, str(hist))
    monkeypatch.setenv("WANDB_MODE", "disabled")
    phase1, versions = tmp_path / "phase1", tmp_path / "phase3"
    for d in (phase1 / "prediction", versions / "v2"):
        d.mkdir(parents=True)
        (d / "xgb_h1.json").write_text("{}")
    real_local_root = registry._local_root
    monkeypatch.setattr(registry, "_local_root", lambda c: phase1 / "prediction" if c == "prediction" else real_local_root(c))
    monkeypatch.setattr(registry, "VERSIONS_ROOT", versions)
    registry.reset()
    yield hist, phase1 / "prediction", versions
    registry.reset()


def _promote_v2():
    data = V.load()
    V.apply_promotion(data, V.get(data, "gba-prediction", "v2"), by="t", reason="t", gates={"status": "pass"},
                      dry_run=True, wandb_result={})
    V.save(data)


def test_history_mode_serves_the_production_version_then_v0_after_rollback(env, monkeypatch):
    hist, v0_dir, versions = env
    monkeypatch.setenv("GBA_MODEL_SOURCE", "history")
    _promote_v2()
    src = registry.source("prediction")
    assert (src.source, Path(src.root), src.version) == ("history", versions / "v2", None)
    assert registry.model_file("prediction", "xgb_h1.json") == versions / "v2" / "xgb_h1.json"
    info = registry.public_info("prediction")
    assert info["source"] == "history"                                     # /api/v1/models says where it came from
    from src.green_building.api.v1.schemas import ModelInfo
    ModelInfo(**info)                                                      # and the response schema accepts it
    assert V.label_for(info["name"], info["version"], info["source"]) == "v2"
    data = V.load()
    cur, prev = V.rollback_target(data, "gba-prediction")
    V.apply_rollback(data, cur, prev, by="t", reason="t", dry_run=True, wandb_result={})
    V.save(data)
    registry.reset()                                                       # = restarting the API
    src = registry.source("prediction")
    assert (Path(src.root), src.version) == (v0_dir, "v0")
    assert V.label_for("gba-prediction", "v0", "local") == "v0"


def test_missing_folder_fails_loudly_and_is_not_cached(env, monkeypatch):
    hist, v0_dir, versions = env
    monkeypatch.setenv("GBA_MODEL_SOURCE", "history")
    _promote_v2()
    shutil.rmtree(versions / "v2")
    for _ in range(2):
        with pytest.raises(registry.HistorySourceError, match="v2 is missing; not falling back to v0"):
            registry.source("prediction")


def test_bad_label_and_no_production_fail_loudly(env, monkeypatch):
    monkeypatch.setenv("GBA_MODEL_SOURCE", "history")
    monkeypatch.setattr(V, "production", lambda data, model: {"label": "latest", "wandb_version": None})
    with pytest.raises(registry.HistorySourceError, match="is not vN"):
        registry.source("prediction")
    monkeypatch.setattr(V, "production", lambda data, model: None)
    with pytest.raises(registry.HistorySourceError, match="no production version"):
        registry.source("prediction")


@pytest.mark.parametrize("value", [None, "", "local", "History2"])
def test_unset_or_other_values_load_as_before(env, monkeypatch, value):
    hist, v0_dir, versions = env
    if value is None:
        monkeypatch.delenv("GBA_MODEL_SOURCE", raising=False)
    else:
        monkeypatch.setenv("GBA_MODEL_SOURCE", value)
    _promote_v2()                                                          # the history says v2, but mode is off
    src = registry.source("prediction")
    assert (src.source, Path(src.root)) == ("local", v0_dir)
    assert V.label_for("gba-prediction", None, "local") == "v0"


def test_history_mode_leaves_other_components_alone(env, monkeypatch):
    monkeypatch.setenv("GBA_MODEL_SOURCE", "history")
    _promote_v2()
    assert registry.source("anomaly").source == "local"
    assert registry.source("prediction_steam").source == "local"
