"""GET /api/v1/mlops/pipeline-map: the site's MLOps -> Pipeline page. Reads only committed files (dvc.yaml, dvc.lock,
configs, reports, workflows), so it runs without DVC data."""
from __future__ import annotations

import yaml
from fastapi.testclient import TestClient

from src.green_building.api.app import app
from src.green_building.config import ROOT


def _get() -> dict:
    r = TestClient(app).get("/api/v1/mlops/pipeline-map")
    assert r.status_code == 200, r.text
    return r.json()


def test_every_dvc_stage_is_listed_with_its_lock_entries():
    d = _get()
    spec = yaml.safe_load((ROOT / "dvc.yaml").read_text(encoding="utf-8"))["stages"]
    lock = yaml.safe_load((ROOT / "dvc.lock").read_text(encoding="utf-8"))["stages"]
    assert [s["id"] for s in d["stages"]] == list(spec)
    for s in d["stages"]:
        assert s["cmd"] == spec[s["id"]]["cmd"]
        assert [o["path"] for o in s["outs"]] == [o["path"] for o in lock[s["id"]]["outs"]]
        assert len(s["deps"]) == len(lock[s["id"]]["deps"])   # no truncation


def test_edges_follow_files_and_name_known_stages():
    d = _get()
    ids = {s["id"] for s in d["stages"]}
    assert d["edges"] and all(a in ids and b in ids and a != b for a, b in d["edges"])
    assert ["ingest", "panel"] in d["edges"] and ["prediction", "anomaly"] in d["edges"]
    by = {s["id"]: s for s in d["stages"]}
    for a, b in d["edges"]:   # every edge is backed by an input of b that a wrote
        assert any(dep["from_stage"] == a for dep in by[b]["deps"])


def test_gates_sit_on_the_stage_that_writes_their_metrics():
    d = _get()
    for s in d["stages"]:
        outs = [o["path"] for o in s["outs"]]
        for g in s["gates"]:
            assert any(g["file"] == p or g["file"].startswith(p + "/") for p in outs)
    assert any(s["gates"] for s in d["stages"] if s["id"] == "prediction")


def test_after_pipeline_steps_and_no_server_paths():
    d = _get()
    assert [a["id"] for a in d["after_pipeline"]] == ["tracking", "gates", "registry", "serving", "monitoring", "retraining", "ci", "cd"]
    ci = next(a for a in d["after_pipeline"] if a["id"] == "ci")["workflow"]
    assert ci["steps"] and "push" in ci["triggers"]
    text = str(d)
    assert str(ROOT) not in text and str(ROOT).replace("\\", "/") not in text
