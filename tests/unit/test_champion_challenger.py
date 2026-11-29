"""Champion vs challenger in scripts/promote.py: a new version may not be worse than production on its gate metrics.

Uses a copy of the committed version history and the committed version folders (reports/phase3/versions/v1, v2);
W&B is stubbed, the committed history file is never written."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from scripts import promote
from src.green_building import versioning as V
from tests.unit.test_promote_rollback import pin_v0_production

REPO = Path(__file__).resolve().parents[2]
VERS = REPO / "reports" / "phase3" / "versions"


@pytest.fixture
def hist(monkeypatch, tmp_path):
    h = tmp_path / "model_versions.json"
    shutil.copy(REPO / "reports" / "phase3" / "model_versions.json", h)
    pin_v0_production(h)               # the champion these tests compare against
    monkeypatch.setenv(V.ENV_FILE, str(h))
    monkeypatch.setenv("WANDB_MODE", "disabled")
    monkeypatch.setattr(promote, "move_alias", lambda m, v, a, d: {"model": m, "alias": a, "from_version": "v0",
                                                                    "to_version": v, "dry_run": d})
    return h


def _run(label, root, *extra):
    return promote.main(["--model", "gba-prediction", "--label", label, "--version", "v9", "--metrics-root", str(root),
                         "--by", "test", "--reason", "test", "--dry-run", *extra])


def test_worse_challengers_are_refused_and_nothing_is_written(hist, capsys):
    before = hist.read_bytes()
    assert _run("v1", VERS / "v1") == 2                 # worse than v0 on h1 and h24 (same rows)
    assert "worse than the production version v0" in capsys.readouterr().err
    assert _run("v2", VERS / "v2") == 2                 # worse on h1 (5.5125 vs 5.4722 on the drifted rows)
    assert hist.read_bytes() == before


def test_force_demo_promotes_and_records_a_demo_promotion(hist):
    assert _run("v2", VERS / "v2", "--force-demo") == 0
    data = V.load(hist)
    ev = data["events"][-1]
    assert (ev["action"], ev["label"], ev["promotion_type"]) == ("promote", "v2", "demo")
    cc = ev["champion_challenger"]
    assert (cc["status"], cc["champion"], cc["failed"]) == ("fail", "v0", ["m2_h1_test_mae_vs_persistence"])
    h1 = next(c for c in cc["checks"] if c["gate"] == "m2_h1_test_mae_vs_persistence")
    same = json.loads((VERS / "v2" / "m2_electricity_h1.json").read_text(encoding="utf-8"))["splits"]["test"]["comparison_same_rows"]
    assert (h1["challenger"], h1["champion"]) == (same["v2"]["mae"], same["v0"]["mae"])
    assert V.production(data, "gba-prediction")["label"] == "v2"


def test_a_challenger_that_is_not_worse_is_a_normal_promotion(hist, tmp_path):
    root = tmp_path / "v2"
    shutil.copytree(VERS / "v2", root)
    for h in (1, 24):                                     # make v2 better than v0 on the same rows
        f = root / f"m2_electricity_h{h}.json"
        d = json.loads(f.read_text(encoding="utf-8"))
        same = d["splits"]["test"]["comparison_same_rows"]
        same["v2"]["mae"] = same["v0"]["mae"] - 0.01
        f.write_text(json.dumps(d), encoding="utf-8")
    assert _run("v2", root) == 0
    ev = V.load(hist)["events"][-1]
    assert ev["promotion_type"] == "normal" and ev["champion_challenger"]["status"] == "pass"


def test_without_same_rows_the_comparison_is_refused(hist, tmp_path, capsys):
    root = tmp_path / "v2"
    shutil.copytree(VERS / "v2", root)
    for h in (1, 24):                                     # no head-to-head, and v2's test set differs from v0's
        f = root / f"m2_electricity_h{h}.json"
        d = json.loads(f.read_text(encoding="utf-8"))
        del d["splits"]["test"]["comparison_same_rows"]
        f.write_text(json.dumps(d), encoding="utf-8")
    assert _run("v2", root) == 2
    assert "not measured on the same rows" in capsys.readouterr().err
    assert _run("v2", root, "--force-demo") == 0
    ev = V.load(hist)["events"][-1]
    assert ev["promotion_type"] == "demo" and ev["champion_challenger"]["status"] == "not_comparable"


def test_reprompting_production_is_skipped():
    data = V.load(REPO / "reports" / "phase3" / "model_versions.json")
    v0 = V.production(data, "gba-prediction")
    assert promote.champion_challenger(data, v0, [], None)["status"] == "skipped"
