"""/api/v1/platform/*: the site's Pipeline tab (one page per MLOps checkpoint). Reads only committed files
(reports/, configs/, docs/), so it runs without DVC data or W&B."""
from __future__ import annotations

import json
import xml.etree.ElementTree as ET

import pytest
from fastapi.testclient import TestClient

from src.green_building import quality_gates
from src.green_building.api.app import app
from src.green_building.api.v1 import platform
from src.green_building.config import ROOT

client = TestClient(app)


def _get(path: str) -> dict:
    r = client.get(f"/api/v1/platform/{path}")
    assert r.status_code == 200, r.text
    return r.json()


def test_validation_lists_every_committed_check_with_what_it_protects_against():
    d = _get("validation")
    committed = json.loads((ROOT / "reports/phase1/data/validation.json").read_text(encoding="utf-8"))["checks"]
    assert [c["id"] for c in d["checks"]] == list(committed)
    assert d["total"] == len(committed) and d["passed_count"] == sum(c["passed"] for c in committed.values())
    for c in d["checks"]:
        assert c["what"] and c["protects"], c["id"]   # no check without an explanation
    dead = d["dead_meters"]
    assert dead and {r["year"] for r in dead["rows"]} == {2016, 2017}
    assert all(r["dead_all_year"] <= r["with_dead_week"] <= r["series"] for r in dead["rows"])


def test_every_test_in_the_junit_report_is_in_a_named_group_and_counts_add_up():
    d = _get("tests")
    root = ET.parse(ROOT / "reports/phase1/tests/junit.xml").getroot()
    files = {(t.get("file") or "").replace("\\", "/") for t in root.iter("testcase")}
    assert not [f for f in files if platform.group_of(f) == "other"]
    assert sum(g["tests"] for g in d["groups"]) == d["run"]["tests"]
    assert all(g["proves"] for g in d["groups"])
    assert "tests/unit/test_platform.py" in d["not_in_this_run"] or "tests/unit/test_platform.py" in files


def test_gates_page_shows_every_configured_gate_and_exception():
    d = _get("gates")
    cfg = quality_gates.load_config()
    assert [g["id"] for g in d["gates"]] == [g["id"] for g in cfg["gates"]]
    assert {g["id"] for g in d["known_exceptions"]} == {k["id"] for k in cfg["known_exceptions"]}
    assert all(g["reason"] for g in d["known_exceptions"])


def test_registry_shows_the_real_retrains_with_their_runs_promotion_and_rollback():
    d = _get("registry")
    m2 = {v["label"]: v for v in d["models"]["gba-prediction"]["versions"]}
    assert m2["v1"]["wandb_run_id"] == "0tnyirw2" and m2["v2"]["wandb_run_id"] == "e6q8d6jg"
    assert all(m2[k]["run_url"].endswith("/runs/" + m2[k]["wandb_run_id"]) for k in ("v1", "v2"))
    actions = [(e["action"], e["label"]) for e in d["models"]["gba-prediction"]["events"]]
    assert ("promote", "v2") in actions and ("rollback", "v0") in actions
    promo = next(e for e in d["models"]["gba-prediction"]["events"] if e["action"] == "promote")
    assert promo["champion_challenger"]["checks"] and promo["retrain_gates"]["gates"]
    from src.green_building import versioning as V
    assert d["production"]["gba-prediction"] == V.production(V.load(), "gba-prediction")["label"]
    assert d["production"]["gba-efficiency"] == "v1"
    assert "git_sha" not in json.dumps(d) and str(ROOT) not in json.dumps(d)


def test_tracking_links_point_at_wandb():
    d = _get("tracking")
    assert d["project_url"].startswith("https://wandb.ai/")
    assert d["runs"] and all(r["url"].startswith(d["project_url"]) for r in d["runs"] if r["url"])


@pytest.mark.parametrize("path", ["docs/DATA_CARD.md", "docs/model_cards/M2_prediction.md", "dvc.yaml", "docker-compose.yml",
                                  "deployment/docker/Dockerfile.api"])
def test_linked_documents_are_served_as_text(path):
    r = client.get("/api/v1/platform/file", params={"path": path})
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/plain") and r.text


@pytest.mark.parametrize("path", [".env", ".env.example", "src/green_building/config.py", "docs/../.env", "docs/x/../../.env.md",
                                  "../README.md", "data/outputs/x.md", "docs/model_cards/../../README.md"])
def test_any_other_path_is_refused(path):
    assert client.get("/api/v1/platform/file", params={"path": path}).status_code == 404


def test_coverage_lists_only_buildings_with_a_complete_meter():
    d = _get("coverage")
    assert d["buildings_listed"] == len(d["buildings"]) and d["buildings_total"] == d["buildings_listed"] + len(d["not_listed"])
    assert all(v["complete"] for v in d["buildings"].values())
    for v in d["buildings"].values():   # a meter is either complete or names what it lacks, never both
        assert not set(v["complete"]) & set(v["missing"])
        assert all(set(m) <= {"m1", "m2", "m3", "m4"} and m for m in v["missing"].values())
    assert sum(p["complete"] for p in d["per_meter"].values()) == sum(len(v["complete"]) for v in d["buildings"].values())
    assert "electricity" in d["buildings"]["Fox_assembly_Dixie"]["complete"]   # the live tabs' default building


@pytest.mark.data
def test_coverage_file_matches_the_pipeline_outputs():
    """Needs the DVC outputs: the committed coverage file equals a fresh computation."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("building_coverage", ROOT / "scripts" / "building_coverage.py")
    mod = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(mod)
        fresh = mod.coverage()
    except FileNotFoundError as e:
        pytest.skip(f"needs DVC data: {e}")
    committed = _get("coverage")
    assert fresh["buildings"] == committed["buildings"] and fresh["not_listed"] == committed["not_listed"]
