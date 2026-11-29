"""Model registry loader: local fallback when W&B is off or unreachable, per-file download, caching.
No data, model files or network needed."""
from __future__ import annotations

from pathlib import Path

import pytest

from src.green_building.serving import registry


@pytest.fixture(autouse=True)
def _fresh():
    registry.reset()
    yield
    registry.reset()


def test_local_fallback_when_wandb_disabled(monkeypatch, tmp_path):
    monkeypatch.setenv("WANDB_MODE", "disabled")
    monkeypatch.setattr(registry, "_local_root", lambda c: tmp_path / c)
    src = registry.source("prediction")
    assert src.source == "local" and src.version is None and src.git_sha is None
    assert "WANDB_MODE" in src.fallback_reason
    assert registry.source("prediction") is src  # resolved once per process
    with pytest.raises(FileNotFoundError, match="xgb_h1.json"):
        registry.model_file("prediction", "xgb_h1.json")
    (tmp_path / "prediction").mkdir()
    (tmp_path / "prediction" / "xgb_h1.json").write_text("{}")
    assert registry.model_file("prediction", "xgb_h1.json") == tmp_path / "prediction" / "xgb_h1.json"


def test_offline_mode_and_explicit_local_source_never_contact_wandb(monkeypatch):
    monkeypatch.setattr(registry, "_fetch_artifact", lambda c: pytest.fail("W&B must not be contacted"))
    monkeypatch.setenv("WANDB_MODE", "offline")
    assert registry.source("anomaly").source == "local"
    registry.reset()
    monkeypatch.setenv("WANDB_MODE", "online")
    monkeypatch.setenv("GBA_MODEL_SOURCE", "local")
    assert registry.source("anomaly").source == "local"


def test_falls_back_when_registry_unreachable_and_does_not_retry(monkeypatch, tmp_path):
    monkeypatch.setenv("WANDB_MODE", "online")
    monkeypatch.delenv("GBA_MODEL_SOURCE", raising=False)
    calls = []

    def boom(component):
        calls.append(component)
        raise ConnectionError("no network")

    monkeypatch.setattr(registry, "_fetch_artifact", boom)
    monkeypatch.setattr(registry, "_local_root", lambda c: tmp_path / c)
    src = registry.source("prediction")
    assert src.source == "local" and src.fallback_reason.startswith("ConnectionError: no network")
    registry.source("prediction")
    assert calls == ["prediction"]


class _Entry:
    def __init__(self, name, log):
        self.name, self.log = name, log

    def download(self, root):
        p = Path(root) / self.name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("model bytes")
        self.log.append(self.name)
        return str(p)


class _Artifact:
    version = "v7"
    metadata = {"git_sha": "abc1234"}

    def __init__(self):
        self.downloaded = []
        self.files = {"xgb_h1.json", "xgb_h24.json", "detectors/index.json"}

    def get_entry(self, name):
        if name not in self.files:
            raise KeyError(name)
        return _Entry(name, self.downloaded)


def test_wandb_source_downloads_only_the_requested_files_once(monkeypatch, tmp_path):
    art = _Artifact()
    monkeypatch.setenv("WANDB_MODE", "online")
    monkeypatch.delenv("GBA_MODEL_SOURCE", raising=False)
    monkeypatch.setattr(registry, "_fetch_artifact", lambda c: art)
    monkeypatch.setattr(registry, "CACHE_DIR", tmp_path)
    src = registry.source("prediction")
    assert (src.source, src.version, src.git_sha, src.name) == ("wandb", "v7", "abc1234", "gba-prediction:production")
    assert Path(src.root) == tmp_path / "prediction" / "v7"
    p = registry.model_file("prediction", "xgb_h1.json")
    assert p.read_text() == "model bytes" and art.downloaded == ["xgb_h1.json"]
    registry.model_file("prediction", "xgb_h1.json")
    assert art.downloaded == ["xgb_h1.json"]  # second call served from the disk cache
    with pytest.raises(FileNotFoundError, match="no file 'nope.json'"):
        registry.model_file("prediction", "nope.json")
    d = registry.describe()
    assert d["alias"] == "production"
    assert d["models"]["prediction"] == {"name": "gba-prediction", "version": "v7", "source": "registry", "gates": d["models"]["prediction"]["gates"]}
    assert d["models"]["prediction"]["gates"]["status"] == "pass" and d["models"]["prediction"]["gates"]["total"] == 2
    assert "root" not in d["models"]["prediction"] and str(tmp_path) not in str(d)


def test_gate_status_reports_unavailable_when_metrics_missing(monkeypatch, tmp_path):
    monkeypatch.setenv("GBA_METRICS_ROOT", str(tmp_path / "empty"))
    g = registry.gate_status("prediction")
    assert g["status"] == "unavailable" and g["total"] == 0 and "GateConfigError" in g["reason"]


def test_alias_override_and_unknown_component(monkeypatch):
    monkeypatch.setenv("GBA_MODEL_ALIAS", "staging")
    with pytest.raises(registry.AliasNotAllowedError):          # refused without the explicit opt-in
        registry.alias()
    monkeypatch.setenv(registry.ALLOW_ALIAS_ENV, "1")
    assert registry.alias() == "staging"
    with pytest.raises(ValueError, match="unknown component"):
        registry.source("efficiencyy")


def test_per_meter_components_are_separate_registry_entries(monkeypatch, tmp_path):
    """Electricity keeps gba-prediction / gba-anomaly and models/<component>; other meters get their own entries."""
    assert registry.component("prediction") == "prediction" and registry.component("anomaly", "electricity") == "anomaly"
    assert registry.component("prediction", "steam") == "prediction_steam"
    assert registry.registry_name("prediction") == "gba-prediction"
    assert registry.registry_name("prediction_steam") == "gba-prediction-steam"
    assert registry.registry_name("anomaly_chilledwater") == "gba-anomaly-chilledwater"
    with pytest.raises(ValueError, match="unknown component"):
        registry.registry_name("prediction_electricity")  # electricity is the Phase 1 component, never a second entry
    with pytest.raises(ValueError, match="unknown component"):
        registry.registry_name("prediction_plutonium")
    root = registry._local_root("prediction_steam")
    assert root.parts[-2:] == ("prediction_meters", "steam")
    assert registry._local_root("anomaly").name == "anomaly"
    calls = []
    monkeypatch.setenv("WANDB_MODE", "online")
    monkeypatch.delenv("GBA_MODEL_SOURCE", raising=False)

    def fetch(component):
        calls.append(component)
        raise ConnectionError("offline test")

    monkeypatch.setattr(registry, "_fetch_artifact", fetch)
    assert registry.source("prediction_steam").source == "local"
    assert calls == ["prediction_steam"]
