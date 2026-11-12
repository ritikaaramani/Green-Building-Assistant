"""Vercel deployment pieces that can be checked without Vercel or data: the build-time fetch list resolves
against dvc.lock, and a pipeline output missing from the deployment answers 503 without a server path."""
from __future__ import annotations

import importlib.util
import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[2]
_ABS_PATH = re.compile(r"[A-Za-z]:\\|/home/|/Users/|/var/task|/tmp/")


def _fetch_module():
    spec = importlib.util.spec_from_file_location("fetch_data", ROOT / "deployment" / "vercel" / "fetch_data.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_every_fetched_output_is_in_dvc_lock():
    fetch = _fetch_module()
    md5s = fetch.lock_md5s()
    for out, keep in fetch.OUTPUTS:
        assert out in md5s, f"{out} is fetched for Vercel but not in dvc.lock"
        assert md5s[out].endswith(".dir") == (out.count(".") == 0), out  # files have an extension, directories do not
        assert keep is None or md5s[out].endswith(".dir"), f"{out}: a file list only makes sense for a directory output"


def test_fetch_reads_the_default_dvc_remote(monkeypatch):
    monkeypatch.delenv("DVC_REMOTE_URL", raising=False)
    assert _fetch_module().remote_url().startswith("https://dagshub.com/")


def test_fetch_without_credentials_fails_with_a_message(monkeypatch):
    for k in ("DAGSHUB_USER", "DAGSHUB_TOKEN", "GBA_SKIP_DATA_FETCH"):
        monkeypatch.delenv(k, raising=False)
    with pytest.raises(SystemExit, match="DAGSHUB_USER and DAGSHUB_TOKEN"):
        _fetch_module().main()


def test_missing_pipeline_output_is_503_without_paths(monkeypatch, tmp_path):
    from src.green_building.api import app as api
    monkeypatch.setattr(api, "UNIFIED", tmp_path / "unified")  # nothing there, like panel_hourly on Vercel
    monkeypatch.setattr(api, "buildings", lambda: __import__("pandas").DataFrame(
        {"building_id": ["B1"], "site_id": ["S"], "has_electricity": [True]}).set_index("building_id"))
    r = TestClient(api.app).get("/api/building/B1/hourly")
    assert r.status_code == 503
    assert r.json() == {"detail": "This data is not available in this deployment."}
    assert not _ABS_PATH.search(r.text)
