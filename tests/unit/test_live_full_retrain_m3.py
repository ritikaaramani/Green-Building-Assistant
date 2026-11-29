"""Model 3 full retrain (scripts/full_retrain_m3.py, scripts/train_m3_version.py, POST /api/v1/live/full-retrain with
model m3) without training or W&B: request checks, version folders and labels, and the champion comparison on the same
injected hours."""
from __future__ import annotations

import copy
import json
import os
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import promote
from src.green_building import versioning as V

REPO = Path(__file__).resolve().parents[2]
KEY = {"X-API-Key": "test-key"}
GATES = ("m3_injection_f1_vs_time_of_week", "m3_injection_f1_vs_zscore_raw")


@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient

    from src.green_building.api.app import app
    os.environ["GBA_API_KEY"] = "test-key"
    return TestClient(app)


def test_the_endpoint_takes_m2_or_m3_only(client, monkeypatch):
    assert client.post("/api/v1/live/full-retrain", json={"model": "m9"}, headers=KEY).status_code == 422
    monkeypatch.setenv("VERCEL", "1")                       # Vercel: a GitHub Actions run, which needs the token
    monkeypatch.delenv("GBA_GITHUB_TOKEN", raising=False)
    assert client.post("/api/v1/live/full-retrain", json={"model": "m3"}, headers=KEY).status_code == 503


def test_m3_versions_have_their_own_folders_and_labels(monkeypatch, tmp_path):
    from scripts import full_retrain_m3 as F
    from scripts import log_version_to_wandb as LW
    from scripts import train_m3_version as T
    model_dir, rep_dir = T.dirs("v1")
    assert model_dir == REPO / "artifacts" / "models" / "phase3" / "anomaly" / "v1"
    assert rep_dir == REPO / "reports" / "phase3" / "versions" / "gba-anomaly" / "v1"
    assert (LW.model_dir("v1", "gba-anomaly"), LW.report_dir("v1", "gba-anomaly")) == (model_dir, rep_dir)
    assert promote.version_metrics_root("gba-anomaly", "v0") is None            # v0: the committed Phase 1 reports
    monkeypatch.setattr(T, "dirs", lambda label: (tmp_path / "m" / label, tmp_path / "r" / label))
    hist = {"versions": [{"model": "gba-anomaly", "label": "v0"}, {"model": "gba-prediction", "label": "v4"}]}
    assert F.next_label(hist) == "v1"
    (tmp_path / "r" / "v1").mkdir(parents=True)
    assert F.next_label(hist) == "v2"


@pytest.fixture
def hist(monkeypatch, tmp_path):
    h = tmp_path / "model_versions.json"
    shutil.copy(REPO / "reports" / "phase3" / "model_versions.json", h)
    monkeypatch.setenv(V.ENV_FILE, str(h))
    data = V.load()
    rec = copy.deepcopy(V.get(data, "gba-anomaly", "v0"))   # every field filled; a candidate v1
    rec.update(label="v1", wandb_version="v1", aliases=[], status="candidate", origin="test", previous_version=None,
               promoted_at=None, promoted_by=None, promotion_reason=None, notes="test candidate")
    V.upsert(data, rec)
    V.save(data)
    return h


def _cc(tmp_path, new_f1, old_f1):
    root = tmp_path / "v1"
    root.mkdir(exist_ok=True)
    (root / "m3_electricity.json").write_text(json.dumps({"scored_hours": 1000, "comparison_same_rows": {
        "v1": {"f1": new_f1}, "v0": {"f1": old_f1}}}), encoding="utf-8")
    results = [SimpleNamespace(id=g, value=new_f1, label="M3 injected-anomaly hour F1") for g in GATES]
    data = V.load()
    return promote.champion_challenger(data, V.get(data, "gba-anomaly", "v1"), results, root)


def test_champion_comparison_uses_the_same_injected_hours(hist, tmp_path):
    cc = _cc(tmp_path, 0.31, 0.30)
    assert cc["status"] == "pass" and cc["champion"] == "v0"
    assert {(c["challenger"], c["champion"]) for c in cc["checks"]} == {(0.31, 0.30)}
    assert all("same hours" in c["rows"] for c in cc["checks"])
    cc = _cc(tmp_path, 0.29, 0.30)                       # finds fewer planted anomalies: refused
    assert cc["status"] == "fail" and set(cc["failed"]) == set(GATES)
