"""Full retrain from the deployed site (live/remote_retrain.py, .github/workflows/full-retrain.yml, the Vercel build's
served Model 2 version): offline. The GitHub API is replaced by a fake; no tag, run, W&B or DagsHub call is made."""
from __future__ import annotations

import io
import json
import os
import shutil
import zipfile
from pathlib import Path

import pytest
import yaml

from src.green_building.live import remote_retrain as RR

REPO = Path(__file__).resolve().parents[2]
KEY = {"X-API-Key": "test-key"}


@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient

    from src.green_building.api.app import app
    os.environ["GBA_API_KEY"] = "test-key"
    return TestClient(app)


@pytest.fixture
def vercel(monkeypatch):
    monkeypatch.setenv("VERCEL", "1")
    monkeypatch.setenv("VERCEL_GIT_REPO_OWNER", "owner")
    monkeypatch.setenv("VERCEL_GIT_REPO_SLUG", "repo")
    monkeypatch.setenv("VERCEL_GIT_COMMIT_REF", "platform-live")
    monkeypatch.delenv("GBA_GITHUB_REPO", raising=False)
    monkeypatch.delenv("GBA_RETRAIN_BRANCH", raising=False)


class FakeGitHub:
    def __init__(self, runs=None, jobs=None, artifact=None):
        self.calls, self.runs, self.jobs, self.artifact = [], runs or [], jobs or [], artifact

    def __call__(self, method, url, body=None, raw=False):
        self.calls.append((method, url.replace(RR.API, ""), body))
        path = url.replace(RR.API, "")
        if path.startswith("/repos/owner/repo/actions/workflows/full-retrain.yml/runs"):
            return {"workflow_runs": self.runs}
        if path == "/repos/owner/repo/git/ref/heads/platform-live":
            return {"object": {"sha": "abc1234def"}}
        if path == "/repos/owner/repo/git/refs":
            return {"ref": body["ref"]}
        if path.endswith("/jobs"):
            return {"jobs": self.jobs}
        if path.endswith("/artifacts"):
            return {"artifacts": [{"id": 9, "name": RR.ARTIFACT, "expired": False}] if self.artifact else []}
        if path.endswith("/zip"):
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w") as z:
                z.writestr("result.json", json.dumps(self.artifact))
            return buf.getvalue()
        raise AssertionError(f"unexpected GitHub call {method} {path}")


def test_without_a_token_the_deployed_site_says_what_is_missing(client, vercel, monkeypatch):
    monkeypatch.delenv("GBA_GITHUB_TOKEN", raising=False)
    r = client.post("/api/v1/live/full-retrain", json={"model": "m2"}, headers=KEY)
    assert r.status_code == 503 and "GBA_GITHUB_TOKEN" in r.json()["detail"]


def test_the_button_creates_the_tag_that_starts_the_workflow(client, vercel, monkeypatch):
    fake = FakeGitHub()
    monkeypatch.setattr(RR, "_call", fake)
    monkeypatch.setenv("GBA_GITHUB_TOKEN", "x")
    r = client.post("/api/v1/live/full-retrain", json={"model": "m3", "dry_run": True}, headers=KEY)
    assert r.status_code == 200
    job = r.json()
    assert job["worker"] == "github-actions" and job["status"] == "running" and job["poll_seconds"] >= 5
    ref = next(b for m, p, b in fake.calls if m == "POST")
    assert ref["sha"] == "abc1234def"
    tag = ref["ref"].removeprefix("refs/tags/")
    prefix, model, mode, jid, branch = tag.split("/", 4)        # what the workflow's first step reads
    assert (prefix, model, mode, branch) == ("full-retrain", "m3", "dry", "platform-live") and len(jid) == 12
    assert RR.parse_job(job["job_id"]) == ("m3", "dry", jid, "platform-live")
    assert RR.tag_name(*RR.parse_job(job["job_id"])) == tag


def test_only_one_full_retrain_runs_at_a_time(client, vercel, monkeypatch):
    monkeypatch.setattr(RR, "_call", FakeGitHub(runs=[{"status": "in_progress", "html_url": "https://github.com/run/1"}]))
    monkeypatch.setenv("GBA_GITHUB_TOKEN", "x")
    r = client.post("/api/v1/live/full-retrain", json={"model": "m2"}, headers=KEY)
    assert r.status_code == 409 and "already running" in r.json()["detail"]


def test_progress_and_result_come_from_the_run(client, vercel, monkeypatch):
    monkeypatch.setenv("GBA_GITHUB_TOKEN", "x")
    job_id = "gh-m2-real-0123456789ab-platform-live"
    tag = "full-retrain/m2/real/0123456789ab/platform-live"
    monkeypatch.setattr(RR, "_call", FakeGitHub())
    assert client.get(f"/api/v1/live/full-retrain/{job_id}").json()["status"] == "running"      # not picked up yet
    run = {"id": 5, "head_branch": tag, "status": "in_progress", "html_url": "https://github.com/run/5",
           "run_started_at": "2026-11-29T10:00:00Z"}
    steps = [{"name": "Pull the training data", "status": "completed", "conclusion": "success"},
             {"name": "Full retrain", "status": "in_progress", "conclusion": None}]
    monkeypatch.setattr(RR, "_call", FakeGitHub(runs=[run], jobs=[{"steps": steps}]))
    j = client.get(f"/api/v1/live/full-retrain/{job_id}").json()
    assert j["status"] == "running" and j["replace_log"] and "[done] Pull the training data" in "\n".join(j["log"])
    result = {"model": "gba-prediction", "label": "v5", "promoted": True, "dry_run": False, "champion": "v0"}
    monkeypatch.setattr(RR, "_call", FakeGitHub(runs=[{**run, "status": "completed", "conclusion": "success"}],
                                                jobs=[{"steps": steps}], artifact=result))
    j = client.get(f"/api/v1/live/full-retrain/{job_id}").json()
    assert j["status"] == "done" and j["result"]["label"] == "v5" and j["result"]["run_url"] == run["html_url"]
    assert "redeploys" in j["serving"]
    failed = {"error": "train: MemoryError", "status": 500}
    monkeypatch.setattr(RR, "_call", FakeGitHub(runs=[{**run, "status": "completed", "conclusion": "failure"}], artifact=failed))
    j = client.get(f"/api/v1/live/full-retrain/{job_id}").json()
    assert j["status"] == "failed" and j["error"] == "train: MemoryError"
    assert client.get("/api/v1/live/full-retrain/gh-not-a-job").status_code == 404


def test_the_workflow_runs_the_same_scripts_and_keeps_secrets_out():
    text = (REPO / ".github" / "workflows" / "full-retrain.yml").read_text(encoding="utf-8")
    wf = yaml.safe_load(text)
    on = wf.get("on", wf.get(True))                              # PyYAML reads the key `on` as True
    assert on == {"push": {"tags": ["full-retrain/**"]}}
    assert wf["concurrency"]["cancel-in-progress"] is False and wf["permissions"] == {"contents": "write"}
    assert "scripts/full_retrain.py --until 2017-06-01" in text and "scripts/full_retrain_m3.py" in text
    assert '--no-wandb' in text and "mode == 'real'" in text      # a dry run commits nothing
    assert "Co-Authored-By" not in text                           # Vercel Hobby blocks such commits
    for name in ("WANDB_API_KEY", "DAGSHUB_USER", "DAGSHUB_TOKEN"):
        assert f"secrets.{name}" in text
    assert RR.ARTIFACT in text and "result.json" in text
    assert "dvc add" in text and "dvc push" in text               # new Model 2 files go to DagsHub, as v1 and v2


def test_the_vercel_build_serves_the_dvc_tracked_production_version(tmp_path, monkeypatch):
    import importlib.util
    spec = importlib.util.spec_from_file_location("fetch_data", REPO / "deployment" / "vercel" / "fetch_data.py")
    F = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(F)
    hist = json.loads((REPO / "reports" / "phase3" / "model_versions.json").read_text(encoding="utf-8"))
    (tmp_path / "reports" / "phase3").mkdir(parents=True)
    (tmp_path / F.VERSIONS_DIR).mkdir(parents=True)
    monkeypatch.setattr(F, "ROOT", tmp_path)

    def write(production_label):
        for r in hist["versions"]:
            if r["model"] == "gba-prediction":
                r["status"] = "production" if r["label"] == production_label else "candidate"
        (tmp_path / "reports" / "phase3" / "model_versions.json").write_text(json.dumps(hist), encoding="utf-8")
    write("v0")
    assert F.served_version() is None                             # v0: artifacts/models/phase1/prediction, as before
    write("v2")
    shutil.copy(REPO / F.VERSIONS_DIR / "v2.dvc", tmp_path / F.VERSIONS_DIR / "v2.dvc")
    label, folder, md5 = F.served_version()
    assert (label, folder) == ("v2", "artifacts/models/phase3/prediction/v2") and md5.endswith(".dir")
    write("v4")                                                   # git-tracked, no .dvc pointer: not served on Vercel
    assert F.served_version() is None
    ignore = (REPO / ".vercelignore").read_text(encoding="utf-8")
    assert "!/artifacts/models/phase3/prediction/*.dvc" in ignore


def test_vercel_serves_the_deployed_version_from_the_runtime_download(tmp_path, monkeypatch):
    from src.green_building import runtime_files
    from src.green_building import versioning as V
    from src.green_building.serving import registry
    h = tmp_path / "history.json"
    shutil.copy(REPO / "tests" / "fixtures" / "versioning" / "model_versions_before_wandb_run.json", h)
    monkeypatch.setenv(V.ENV_FILE, str(h))
    data = V.load()
    V.apply_promotion(data, V.get(data, "gba-prediction", "v2"), by="t", reason="t", gates={"status": "pass"},
                      dry_run=True, wandb_result={})
    V.save(data)
    rt = tmp_path / "runtime"
    (rt / "artifacts" / "models" / "phase3" / "prediction" / "v2").mkdir(parents=True)
    monkeypatch.delenv("GBA_MODEL_SOURCE", raising=False)
    monkeypatch.setattr(runtime_files, "active", lambda: True)
    monkeypatch.setattr(runtime_files, "data_root", lambda: rt)
    monkeypatch.setattr(runtime_files, "manifest", lambda: {"served_versions": {"gba-prediction": "v2"}})
    registry.reset()
    try:
        src = registry.source("prediction")
        assert (src.source, Path(src.root)) == ("history", rt / "artifacts" / "models" / "phase3" / "prediction" / "v2")
        assert registry.deployed_version("anomaly") is None       # Model 3 is not switched this way
    finally:
        registry.reset()
