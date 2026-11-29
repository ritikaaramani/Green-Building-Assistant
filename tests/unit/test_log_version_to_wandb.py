"""scripts/log_version_to_wandb.py with W&B stubbed (no network, no key): track() and the read-only version lookup are
replaced; a temporary copy of the history (GBA_VERSIONS_FILE) and a temporary model folder are used."""
from __future__ import annotations

import shutil
import sys
import types
from pathlib import Path

import pytest

from scripts import log_version_to_wandb as L
from src.green_building import versioning as V

REPO = Path(__file__).resolve().parents[2]


@pytest.fixture
def env(monkeypatch, tmp_path):
    hist = tmp_path / "history.json"
    shutil.copy(REPO / "tests" / "fixtures" / "versioning" / "model_versions_before_wandb_run.json", hist)   # v1/v2 not logged yet
    monkeypatch.setenv(V.ENV_FILE, str(hist))
    monkeypatch.delenv("WANDB_MODE", raising=False)
    folder = tmp_path / "v2"
    folder.mkdir()
    (folder / "xgb_h1.json").write_text("{}")
    monkeypatch.setattr(L, "model_dir", lambda label, model="gba-prediction": folder)
    calls = []

    def fake_track(component, job_type, config, metrics, **kw):
        calls.append({"component": component, "config": config, "metrics": metrics, **kw})
        return {"status": "logged", "run_id": "run123", "registry": "wandb-registry-model/gba-prediction"}
    monkeypatch.setattr(L.wu, "track", fake_track)
    monkeypatch.setattr(L, "linked_version", lambda model, run_id: "v3")
    return hist, folder, calls


def test_logs_v2_without_alias_and_fills_the_history(env):
    hist, folder, calls = env
    assert L.main(["--model", "gba-prediction", "--label", "v2", "--by", "Ritika"]) == 0
    (c,) = calls
    assert c["component"] == "prediction" and c["registry_aliases"] == () and c["model_files"] == [folder]
    assert c["charts"] is False and "data/monitoring/scenarios" in c["data_paths"] and "new_equipment" in c["tags"]
    assert c["metrics"]["h1"]["v2"]["mae"] == pytest.approx(5.5125, abs=1e-4)
    r = V.get(V.load(), "gba-prediction", "v2")
    assert (r["wandb_version"], r["wandb_run_id"], r["status"]) == ("v3", "run123", "candidate")
    assert "wandb_version" not in r["nulls"] and "wandb_run_id" not in r["nulls"]
    ev = V.load()["events"][-1]
    assert (ev["action"], ev["label"], ev["wandb_version"], ev["by"], ev["dry_run"]) == ("log", "v2", "v3", "Ritika", False)
    assert V.label_for("gba-prediction", "v3", "registry") == "v2"            # request log label after a real promote


def test_refuses_an_already_logged_version(env, capsys):
    hist, folder, calls = env
    before = hist.read_bytes()
    assert L.main(["--model", "gba-prediction", "--label", "v0"]) == 2
    assert "already logged as W&B v0" in capsys.readouterr().err and not calls and hist.read_bytes() == before
    assert L.main(["--model", "gba-prediction", "--label", "v2"]) == 0
    assert L.main(["--model", "gba-prediction", "--label", "v2"]) == 2                 # second run refused
    assert len(calls) == 1


@pytest.mark.parametrize("case", ["unknown_label", "no_folder", "wandb_disabled", "tracking_failed"])
def test_refusals_change_nothing(env, monkeypatch, capsys, case):
    hist, folder, calls = env
    before = hist.read_bytes()
    label = "v2"
    if case == "unknown_label":
        label = "v9"
    elif case == "no_folder":
        shutil.rmtree(folder)
    elif case == "wandb_disabled":
        monkeypatch.setenv("WANDB_MODE", "disabled")
    else:
        monkeypatch.setattr(L.wu, "track", lambda *a, **k: {"status": "tracking failed: CommError"})
    assert L.main(["--model", "gba-prediction", "--label", label]) == 2
    assert capsys.readouterr().err.startswith("refused:") and hist.read_bytes() == before


def test_version_not_read_back_records_the_run_and_exits_1(env, monkeypatch):
    def boom(model, run_id):
        raise LookupError("0 versions")
    monkeypatch.setattr(L, "linked_version", boom)
    assert L.main(["--model", "gba-prediction", "--label", "v1"]) == 1
    r = V.get(V.load(), "gba-prediction", "v1")
    assert r["wandb_run_id"] == "run123" and r["wandb_version"] is None
    assert r["nulls"]["wandb_version"].startswith("logged as run run123; version not read back")


def test_linked_version_picks_the_version_of_this_run(monkeypatch):
    def art(version, run_id):
        return types.SimpleNamespace(version=version, logged_by=lambda: types.SimpleNamespace(id=run_id))

    class Api:
        def __init__(self, timeout):
            pass

        def artifacts(self, type_name, name):
            assert (type_name, name) == ("model", "wandb-registry-model/gba-prediction")
            return [art("v0", "6wmyo776"), art("v3", "run123"), art("v4", "other")]
    monkeypatch.setitem(sys.modules, "wandb", types.SimpleNamespace(Api=Api))
    assert L.linked_version("gba-prediction", "run123") == "v3"
    with pytest.raises(LookupError):
        L.linked_version("gba-prediction", "missing")
