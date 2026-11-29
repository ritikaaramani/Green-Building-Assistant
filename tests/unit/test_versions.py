"""Model version history (src/green_building/versioning.py), its backfill (scripts/backfill_versions.py) and
GET /api/v1/versions. Offline: reads committed files only; W&B is never contacted."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from src.green_building import versioning as V

ROOT = Path(__file__).resolve().parents[2]
HISTORY = ROOT / "reports" / "phase3" / "model_versions.json"


@pytest.fixture(scope="module")
def committed() -> dict:
    return json.loads(HISTORY.read_text(encoding="utf-8"))


@pytest.fixture()
def client(monkeypatch):
    monkeypatch.setenv("WANDB_MODE", "disabled")
    from fastapi.testclient import TestClient

    from src.green_building.api.app import app
    return TestClient(app)


def test_committed_history_follows_the_contract(committed):
    V.validate(committed)
    for r in committed["versions"]:
        assert set(V.FIELDS) <= set(r), r["label"]
        for f in V.FIELDS:   # every unknown value says why
            if r[f] is None and f not in V.NULL_OK:
                assert r["nulls"].get(f), (r["model"], r["label"], f)


def test_backfill_reproduces_the_committed_file(monkeypatch):
    monkeypatch.setenv("WANDB_MODE", "disabled")
    import scripts.backfill_versions as B
    assert B.main(["--check"]) == 0


def test_every_registry_collection_has_a_record(committed):
    tr = json.loads((ROOT / "reports/phase1/tracking.json").read_text(encoding="utf-8"))
    tm = json.loads((ROOT / "reports/phase1/tracking_meters.json").read_text(encoding="utf-8"))
    expected = {r["registry"].split("/")[1].split(":")[0] for r in tr["runs"].values() if r.get("registry")}
    expected |= {r["registry"].split("/")[1] for r in tm.values()}
    assert len(expected) == 18 and set(V.collections(committed)) == expected
    for name in expected:   # every collection has its original version, and at most one production version
        assert any(r["label"] == "v0" for r in V.records(committed, name))


def test_promotions_and_refusals_follow_tracking_meters(committed):
    tm = json.loads((ROOT / "reports/phase1/tracking_meters.json").read_text(encoding="utf-8"))
    for key, t in tm.items():
        r = V.get(committed, t["registry"].split("/")[1], "v0")
        if t["promotion"].startswith("production -> v0"):
            assert (r["status"], r["wandb_version"], r["aliases"]) == ("production", "v0", ["production"])
        else:
            assert r["status"] == "candidate" and r["wandb_version"] is None and r["gates"]["status"] == "fail"


def test_variants_are_unpromoted_candidates(committed):
    for m in ("gba-prediction-gas", "gba-prediction-water"):
        v1, v2 = V.get(committed, m, "v1"), V.get(committed, m, "v2")
        assert v1["status"] == v2["status"] == "candidate"
        assert v2["aliases"] == ["latest"] and "production" not in v1["aliases"] + v2["aliases"]
        assert V.production(committed, m)["label"] == "v0"


def test_model2_v0_metrics_equal_the_committed_metrics(committed):
    m = json.loads((ROOT / "reports/phase1/prediction/metrics.json").read_text(encoding="utf-8"))
    r = V.get(committed, "gba-prediction", "v0")
    for h in ("1", "24"):
        t = m["horizons"][h]["splits"]["test"]
        assert r["metrics"][h]["mae"] == t["xgboost"]["mae"]
        assert r["metrics"][h]["persistence_mae"] == t["persistence"]["mae"]
        assert r["metrics_test_set"]["rows"][h] == t["xgboost"]["rows"]


@pytest.mark.parametrize("change, message", [
    (lambda r: r.pop("gates"), "missing fields"),
    (lambda r: r.update(status="live"), "status"),
    (lambda r: (r.update(git_sha=None), r["nulls"].pop("git_sha", None)), "null without a reason"),
    (lambda r: r.update(dry_run="no"), "dry_run"),
])
def test_validate_rejects_bad_records(committed, change, message):
    r = copy.deepcopy(V.get(committed, "gba-prediction-gas", "v1"))
    change(r)
    with pytest.raises(V.VersionError, match=message):
        V.validate_record(r)


def test_validate_rejects_two_production_versions(committed):
    data = copy.deepcopy(committed)
    V.get(data, "gba-prediction-gas", "v1")["status"] = "production"
    with pytest.raises(V.VersionError, match="more than one production"):
        V.validate(data)


def test_save_writes_lf_and_round_trips(committed, tmp_path, monkeypatch):
    monkeypatch.setenv(V.ENV_FILE, str(tmp_path / "h.json"))
    p = V.save(copy.deepcopy(committed))
    assert b"\r\n" not in p.read_bytes() and V.load() == json.loads(p.read_text(encoding="utf-8"))


def test_versions_endpoint_all_and_one(client, committed):
    r = client.get("/api/v1/versions")
    assert r.status_code == 200
    j = r.json()
    assert j["model"] is None and len(j["versions"]) == len(committed["versions"])
    assert j["production"]["gba-prediction"] == V.production(committed, "gba-prediction")["label"] and j["production"]["gba-prediction-hotwater"] is None
    one = client.get("/api/v1/versions", params={"model": "gba-prediction-water"}).json()
    assert [v["label"] for v in one["versions"]] == ["v0", "v1", "v2"] and list(one["production"]) == ["gba-prediction-water"]
    assert client.get("/api/v1/versions", params={"model": "gba-nope"}).status_code == 404


def test_versions_endpoint_has_no_server_paths_or_sources(client):
    text = client.get("/api/v1/versions").text
    assert str(ROOT) not in text and str(Path.home()) not in text and '"sources"' not in text and '"origin"' not in text


def test_versions_endpoint_without_history(client, tmp_path, monkeypatch):
    monkeypatch.setenv(V.ENV_FILE, str(tmp_path / "missing.json"))
    r = client.get("/api/v1/versions")
    assert r.status_code == 503 and "not available" in r.json()["detail"]
