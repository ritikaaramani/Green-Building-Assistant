"""Runtime files (Vercel: data, models and reports downloaded at cold start instead of bundled), offline.

The manifest, the download directory and the remotes are fakes in tmp_path; nothing touches the network or the
real repo files."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.green_building import runtime_files as rf
from src.green_building.config import load_config, path

ROOT = Path(__file__).resolve().parents[2]
_ABS_PATH = re.compile(r"[A-Za-z]:\\|/home/|/Users/|/var/task|/tmp/")


@pytest.fixture
def on(monkeypatch, tmp_path):
    man = tmp_path / "runtime_manifest.json"
    man.write_text(json.dumps({"commit": "abc", "ref": "main", "dvc": [], "git": []}), encoding="utf-8")
    monkeypatch.setattr(rf, "MANIFEST", man)
    monkeypatch.delenv("GBA_ROOT", raising=False)
    monkeypatch.delenv("GBA_RUNTIME_FILES", raising=False)
    monkeypatch.setenv("GBA_RUNTIME_ROOT", str(tmp_path / "rt"))
    rf.manifest.cache_clear()
    yield tmp_path / "rt"
    rf.manifest.cache_clear()


def test_inactive_without_manifest(monkeypatch, tmp_path):
    monkeypatch.setattr(rf, "MANIFEST", tmp_path / "missing.json")
    assert not rf.active()
    assert rf.data_root() == rf.ROOT and rf.repo_path("reports/phase1/x.json") == rf.ROOT / "reports/phase1/x.json"
    monkeypatch.delenv("GBA_ROOT", raising=False)
    assert path("unified", load_config()) == rf.ROOT / "data" / "processed" / "unified"


def test_active_paths_point_at_the_download_directory(on, monkeypatch):
    assert rf.active()
    assert path("unified", load_config()) == on / "data" / "processed" / "unified"
    assert path("reports", load_config()) == on / "reports" / "phase1"
    assert rf.repo_path("reports/phase3/site_thresholds.json") == on / "reports/phase3/site_thresholds.json"
    assert rf.repo_path("reports") == on / "reports"
    assert rf.repo_path("docs/DRIFT.md") == rf.ROOT / "docs/DRIFT.md"            # docs stay in the bundle
    monkeypatch.setenv("GBA_ROOT", "/somewhere")                                 # tests' override wins
    assert not rf.active()
    monkeypatch.delenv("GBA_ROOT")
    monkeypatch.setenv("GBA_RUNTIME_FILES", "0")
    assert not rf.active()


def test_download_all_checks_hashes(tmp_path):
    a, b = b"parquet bytes", b'{"metric": 1}'
    man = {"commit": "c1", "ref": "main",
           "dvc": [{"path": "data/outputs/x.parquet", "md5": hashlib.md5(a).hexdigest()}],
           "git": [{"path": "reports/phase1/m.json", "sha256": hashlib.sha256(b).hexdigest(), "size": len(b)}]}
    asked = []

    def git(p, refs):
        asked.append(refs)
        return b

    r = rf.download_all(man, tmp_path, get_dvc=lambda md5: a, get_git=git)
    assert r["files"] == 2 and r["downloaded"] == 2 and r["bytes"] == len(a) + len(b)
    assert (tmp_path / "data/outputs/x.parquet").read_bytes() == a and (tmp_path / "reports/phase1/m.json").read_bytes() == b
    assert asked == [["c1", "main"]]
    assert rf.download_all(man, tmp_path, get_dvc=lambda md5: 1 / 0, get_git=lambda p, r: 1 / 0)["downloaded"] == 0  # cached
    with pytest.raises(OSError, match="md5 mismatch"):
        rf.download_all(man, tmp_path / "other", get_dvc=lambda md5: b"tampered", get_git=git)
    r = rf.download_all(man, tmp_path / "third", get_dvc=lambda md5: a, get_git=lambda p, r: b"old version")
    assert r["git_files_missing"] == ["reports/phase1/m.json"]                  # a bad report file does not block the data
    assert (tmp_path / "third/data/outputs/x.parquet").exists() and not (tmp_path / "third/reports/phase1/m.json").exists()


def test_api_waits_and_answers_503_without_paths_when_the_download_fails(on, monkeypatch):
    from src.green_building.api import app as api
    monkeypatch.setattr(rf, "wait", lambda timeout=None: (_ for _ in ()).throw(RuntimeError("fetch failed at /tmp/x")))
    c = TestClient(api.app)
    r = c.get("/api/v1/models")
    assert r.status_code == 503 and "still loading or unavailable" in r.json()["detail"]
    assert not _ABS_PATH.search(r.text)
    assert c.get("/dashboard/index.html").status_code == 200                     # static pages do not wait


def _fetch_module():
    spec = importlib.util.spec_from_file_location("fetch_data", ROOT / "deployment" / "vercel" / "fetch_data.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_build_writes_the_manifest_and_removes_the_reports(monkeypatch, tmp_path):
    fd = _fetch_module()
    (tmp_path / "reports" / "phase1").mkdir(parents=True)
    (tmp_path / "reports" / "phase1" / "metrics.json").write_text('{"a": 1}', encoding="utf-8")
    (tmp_path / "deployment" / "vercel").mkdir(parents=True)
    monkeypatch.setattr(fd, "ROOT", tmp_path)
    monkeypatch.setattr(fd, "MANIFEST", tmp_path / "deployment" / "vercel" / "runtime_manifest.json")
    monkeypatch.setattr(fd, "OUTPUTS", [("data/outputs/efficiency", None), ("data/x.json", None)])

    class FakeRemote:
        def get(self, md5):
            assert md5 == "d1.dir"
            return json.dumps([{"relpath": "efficiency.parquet", "md5": "m1"}]).encode()

    man = fd.write_runtime_manifest(FakeRemote(), {"data/outputs/efficiency": "d1.dir", "data/x.json": "m2"}, "sha1", "main")
    assert man["dvc"] == [{"path": "data/outputs/efficiency/efficiency.parquet", "md5": "m1"}, {"path": "data/x.json", "md5": "m2"}]
    assert [g["path"] for g in man["git"]] == ["reports/phase1/metrics.json"]
    assert man["git"][0]["sha256"] == hashlib.sha256(b'{"a": 1}').hexdigest()
    assert not (tmp_path / "reports" / "phase1" / "metrics.json").exists()      # not bundled
    assert json.loads(fd.MANIFEST.read_text(encoding="utf-8")) == man
    (tmp_path / "reports" / "phase1" / "metrics.json").write_text("{}", encoding="utf-8")
    assert fd.write_runtime_manifest(FakeRemote(), {"data/outputs/efficiency": "d1.dir", "data/x.json": "m2"}, None, None)["git"] == []
    assert (tmp_path / "reports" / "phase1" / "metrics.json").exists()          # commit unknown: reports kept


def test_lock_md5s_takes_outputs_not_stale_deps():
    md5s = _fetch_module().lock_md5s()
    from src.green_building import remote_data as rd
    assert md5s == rd._lock_outs() and "data/outputs/efficiency" in md5s
