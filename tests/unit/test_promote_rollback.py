"""scripts/promote.py writes the version history; scripts/rollback.py moves production back with one command.

W&B is never called (move_alias is stubbed) and every test works on a temporary copy of the history file, so the
committed reports/phase3/model_versions.json is never written.
"""
from __future__ import annotations

import copy
import json
import shutil
from pathlib import Path

import pytest

from scripts import promote, rollback
from src.green_building import quality_gates as qg
from src.green_building import versioning as V

REPO = Path(__file__).resolve().parents[2]
COMMITTED = REPO / "reports" / "phase3" / "model_versions.json"
COMMITTED_AT_IMPORT = COMMITTED.read_bytes()   # the tests below must leave it byte-identical


def pin_v0_production(path: Path) -> None:
    """In a TEMPORARY history copy: gba-prediction production back on v0 (the scenario these promotion and rollback
    tests are written for), whichever version the committed history currently has in production."""
    data = json.loads(path.read_text(encoding="utf-8"))
    for r in data["versions"]:
        if r["model"] == "gba-prediction":
            if r["label"] == "v0":
                r.update(status="production", aliases=["production"])
            elif r["status"] == "production":
                r.update(status="archived", aliases=[])
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(data, fh, indent=2)


def history_with_candidate(monkeypatch, tmp_path: Path, model: str, label: str) -> Path:
    """A temporary copy of the committed history (GBA_VERSIONS_FILE) plus a registered candidate `label` of `model`
    (a copy of its v0 record, so every field is filled)."""
    p = tmp_path / "history.json"
    shutil.copy(COMMITTED, p)
    pin_v0_production(p)
    monkeypatch.setenv(V.ENV_FILE, str(p))
    data = V.load()
    rec = copy.deepcopy(V.get(data, model, "v0"))
    rec.update(label=label, wandb_version=label, status="candidate", aliases=[], dry_run=False, origin="test",
               previous_version=None, promoted_at=None, promoted_by=None, promotion_reason=None, notes="test candidate")
    V.upsert(data, rec)
    V.save(data)
    return p


@pytest.fixture
def history(monkeypatch, tmp_path):
    monkeypatch.delenv(qg.ENV_ROOT, raising=False)
    return history_with_candidate(monkeypatch, tmp_path, "gba-prediction", "v1")


@pytest.fixture
def alias_calls(monkeypatch):
    calls = []

    def fake(model, version, alias, dry_run):
        calls.append((model, version, alias, dry_run))
        return {"model": model, "alias": alias, "from_version": "v0", "to_version": version, "dry_run": dry_run}
    monkeypatch.setattr(promote, "move_alias", fake)
    return calls


def _promote(*extra) -> int:
    return promote.main(["--model", "gba-prediction", "--version", "v1", "--label", "v1", "--reason", "test promotion",
                         "--by", "tester", *extra])


def test_promote_records_production_archive_and_event(history, alias_calls):
    before = len(V.load()["events"])
    assert _promote("--dry-run") == 0
    assert alias_calls == [("gba-prediction", "v1", "production", True)]
    data = V.load()
    v0, v1 = V.get(data, "gba-prediction", "v0"), V.get(data, "gba-prediction", "v1")
    assert (v1["status"], v1["aliases"], v1["previous_version"]) == ("production", ["production"], "v0")
    assert (v1["promoted_by"], v1["promotion_reason"], v1["dry_run"]) == ("tester", "test promotion", True)
    assert v1["gates"]["status"] == "pass" and v1["gates"]["total"] == 2 and v1["promoted_at"]
    assert (v0["status"], v0["aliases"]) == ("archived", [])
    ev = data["events"][-1]
    assert len(data["events"]) == before + 1 and ev["action"] == "promote" and ev["dry_run"] is True
    assert (ev["from_label"], ev["label"], ev["from_wandb_version"], ev["wandb_version"]) == ("v0", "v1", "v0", "v1")
    assert ev["gates"]["passed"] == 2 and ev["by"] == "tester"


def test_promote_refused_on_failed_gate_changes_nothing(history, alias_calls, tmp_path):
    root = tmp_path / "reports"
    shutil.copytree(REPO / "reports", root, ignore=shutil.ignore_patterns("*.parquet", "*.png", "*.txt", "*.csv", "*.log"))
    f = root / "phase1" / "prediction" / "metrics.json"
    m = json.loads(f.read_text(encoding="utf-8"))
    m["horizons"]["1"]["splits"]["test"]["xgboost"]["mae"] = m["horizons"]["1"]["splits"]["test"]["persistence"]["mae"] + 1
    f.write_text(json.dumps(m), encoding="utf-8")
    before = history.read_bytes()
    assert _promote("--dry-run", "--metrics-root", str(root)) == 2
    assert alias_calls == [] and history.read_bytes() == before


def test_promote_refuses_an_unregistered_version(history, alias_calls, capsys):
    before = history.read_bytes()
    assert promote.main(["--model", "gba-prediction", "--version", "v9", "--dry-run"]) == 2
    assert "register it first" in capsys.readouterr().err and alias_calls == [] and history.read_bytes() == before


def test_dry_run_works_without_wandb(history, monkeypatch, capsys):
    def no_wandb(*a, **k):
        raise RuntimeError("no API key")
    monkeypatch.setattr(promote, "move_alias", no_wandb)
    assert _promote("--dry-run") == 0
    assert '"from_version": "v0"' in capsys.readouterr().out
    assert V.production(V.load(), "gba-prediction")["label"] == "v1"
    before = history.read_bytes()   # a real (non dry) promotion without W&B fails and writes nothing
    with pytest.raises(RuntimeError):
        promote.main(["--model", "gba-prediction", "--version", "v0", "--label", "v0", "--reason", "r"])
    assert history.read_bytes() == before


def test_rollback_returns_production_to_the_previous_version(history, alias_calls):
    assert _promote("--dry-run") == 0
    assert rollback.main(["--model", "gba-prediction", "--reason", "v1 worse on new data", "--by", "tester", "--dry-run"]) == 0
    assert alias_calls[-1] == ("gba-prediction", "v0", "production", True)
    data = V.load()
    v0, v1 = V.get(data, "gba-prediction", "v0"), V.get(data, "gba-prediction", "v1")
    assert (v0["status"], v0["aliases"]) == ("production", ["production"])
    assert (v1["status"], v1["aliases"], v1["rollback_reason"]) == ("rolled_back", [], "v1 worse on new data")
    ev = data["events"][-1]
    assert (ev["action"], ev["from_label"], ev["label"], ev["dry_run"], ev["by"]) == ("rollback", "v1", "v0", True, "tester")
    assert [e["action"] for e in data["events"][-2:]] == ["promote", "rollback"]


def test_rollback_refused_without_a_previous_version(history, alias_calls, capsys):
    before = history.read_bytes()   # v0 is production and replaced nothing
    assert rollback.main(["--model", "gba-prediction", "--reason", "r", "--dry-run"]) == 2
    assert "no previous version" in capsys.readouterr().err and alias_calls == [] and history.read_bytes() == before


def test_rollback_refused_without_production_or_unknown_model(history, alias_calls, capsys):
    assert rollback.main(["--model", "gba-prediction-hotwater", "--reason", "r", "--dry-run"]) == 2
    assert "no production version" in capsys.readouterr().err
    assert rollback.main(["--model", "gba-nope", "--reason", "r", "--dry-run"]) == 2
    with pytest.raises(SystemExit):
        rollback.main(["--model", "gba-prediction"])          # --reason is required
    assert alias_calls == []


def test_committed_history_is_never_written_by_these_tests():
    assert COMMITTED.read_bytes() == COMMITTED_AT_IMPORT


def test_request_log_label_matches_the_history(history):
    assert V.label_for("gba-prediction", None, "local") == "v0"        # local serving = the Phase 1 files = v0
    assert V.label_for("gba-prediction", "v1", "registry") == "v1"     # registry: the record with that W&B version
    assert V.label_for("gba-prediction", "v7", "registry") is None     # not in the history: not logged
    assert V.label_for("gba-prediction-water", "v2", "registry") == "v2"


def test_request_log_line_carries_the_version_label(monkeypatch, tmp_path, capsys):
    from fastapi.testclient import TestClient

    from src.green_building.serving import inference
    from tests.unit.test_api_request_log import _fake_prediction, _lines, _request
    monkeypatch.setenv("GBA_ROOT", str(tmp_path))
    monkeypatch.setenv("GBA_REMOTE_DATA", "0")
    from src.green_building.api.app import app

    def local(*a, **k):   # same fake as the request-log test, served from local files (no W&B version)
        r = _fake_prediction(*a, **k)
        r["model"] = {**r["model"], "version": None, "source": "local"}
        return r
    monkeypatch.setattr(inference, "predict_energy", local)
    monkeypatch.setenv("GBA_API_KEY", "gba-test-only-not-a-secret")
    assert TestClient(app, headers={"X-API-Key": "gba-test-only-not-a-secret"}).post("/api/v1/predict/energy", json=_request()).status_code == 200
    (line,) = _lines(capsys.readouterr().out)
    assert line["model"] == "gba-prediction" and line["model_label"] == "v0" and "model_version" not in line


def test_dry_runs_write_the_demo_copy_not_the_committed_history(monkeypatch, tmp_path, alias_calls):
    """Without GBA_VERSIONS_FILE a dry run reads/writes the demo copy; the committed file's bytes never change."""
    monkeypatch.delenv(qg.ENV_ROOT, raising=False)
    committed = history_with_candidate(monkeypatch, tmp_path, "gba-prediction", "v1")   # stands in for the committed file
    monkeypatch.delenv(V.ENV_FILE)
    monkeypatch.setattr(V, "DEFAULT_FILE", committed)
    demo = tmp_path / "demo" / "model_versions_dryrun.json"
    monkeypatch.setattr(V, "DEMO_FILE", demo)
    before, repo_before = committed.read_bytes(), COMMITTED.read_bytes()
    assert not demo.exists()
    assert _promote("--dry-run") == 0
    assert committed.read_bytes() == before and demo.exists()
    assert V.production(V.load(demo), "gba-prediction")["label"] == "v1"
    assert rollback.main(["--model", "gba-prediction", "--reason", "demo rollback", "--dry-run"]) == 0
    assert committed.read_bytes() == before and COMMITTED.read_bytes() == repo_before
    d = V.load(demo)
    assert V.production(d, "gba-prediction")["label"] == "v0" and [e["action"] for e in d["events"][-2:]] == ["promote", "rollback"]
    assert all(e["dry_run"] for e in d["events"][-2:])
