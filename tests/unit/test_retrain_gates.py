"""Retrain gates (configs/retrain_gates.yaml, rule C) and how scripts/promote.py applies them. Offline: a temporary copy
of the history (GBA_VERSIONS_FILE), copies of v2's committed result folder; v2 has no W&B version, so no W&B call is made.
Promotions pass --force-demo: v2 is worse than v0 at t+1 h, so the champion-vs-challenger rule
(tests/unit/test_champion_challenger.py) would refuse it before the retrain gates are reached."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from scripts import promote
from src.green_building import quality_gates as qg
from src.green_building import retrain_gates as rg
from src.green_building import versioning as V

REPO = Path(__file__).resolve().parents[2]
V2 = REPO / "reports" / "phase3" / "versions" / "v2"
COMMITTED = REPO / "tests" / "fixtures" / "versioning" / "model_versions_before_wandb_run.json"   # v2 not logged yet


@pytest.fixture
def hist(monkeypatch, tmp_path):
    monkeypatch.delenv(qg.ENV_ROOT, raising=False)
    p = tmp_path / "history.json"
    shutil.copy(COMMITTED, p)
    monkeypatch.setenv(V.ENV_FILE, str(p))
    return p


def _worse_copy(tmp_path: Path, h: int, group: str, factor: float) -> Path:
    root = tmp_path / "v2_worse"
    shutil.copytree(V2, root)
    f = root / f"m2_electricity_h{h}.json"
    d = json.loads(f.read_text())
    cell = d["splits"]["test"]["comparison_by_group"][group]
    cell["v2"]["mae"] = cell["v0"]["mae"] * factor
    f.write_text(json.dumps(d))
    return root


def test_v2_real_numbers_pass_rule_c():
    (res,) = rg.evaluate("gba-prediction", "v2", V2)
    assert res["rule"] == "C" and res["passed"] and len(res["checks"]) == 4          # 2 horizons x 2 groups
    for c in res["checks"]:
        assert c["mae"] < c["persistence"] and c["mae"] <= c["v0"] * 1.01


def test_a_version_2pct_worse_in_one_group_is_refused(hist, tmp_path, capsys):
    root = _worse_copy(tmp_path, 1, "other_buildings", 1.02)
    before = hist.read_bytes()
    rc = promote.main(["--force-demo", "--model", "gba-prediction", "--label", "v2", "--metrics-root", str(root), "--dry-run"])
    assert rc == 2 and "fails the retrain gates: m2_retrain_rule_c h1 other_buildings" in capsys.readouterr().err
    assert hist.read_bytes() == before                                                # nothing recorded


def test_dry_run_promotion_records_rule_c_in_the_event(hist):
    assert promote.main(["--force-demo", "--model", "gba-prediction", "--label", "v2", "--metrics-root", str(V2), "--dry-run",
                         "--reason", "demo", "--by", "test"]) == 0
    data = V.load()
    ev = data["events"][-1]
    assert (ev["action"], ev["label"], ev["from_label"], ev["dry_run"]) == ("promote", "v2", "v0", True)
    assert ev["retrain_gates"]["status"] == "pass" and ev["retrain_gates"]["gates"][0]["rule"] == "C"
    assert len(ev["retrain_gates"]["gates"][0]["checks"]) == 4 and ev["gates"]["status"] == "pass"
    assert V.production(data, "gba-prediction")["label"] == "v2"
    assert V.get(data, "gba-prediction", "v2")["previous_version"] == "v0"


def test_real_promotion_without_a_wandb_version_is_refused(hist, capsys):
    before = hist.read_bytes()
    assert promote.main(["--force-demo", "--model", "gba-prediction", "--label", "v2", "--metrics-root", str(V2)]) == 2
    assert "has no W&B version" in capsys.readouterr().err and hist.read_bytes() == before


def test_scenario_version_needs_its_metrics_root(hist, capsys):
    # the default metrics root (reports/) passes the quality gates, but has no per-version result files
    assert promote.main(["--force-demo", "--model", "gba-prediction", "--label", "v2", "--dry-run"]) == 2
    assert "needs --metrics-root" in capsys.readouterr().err


def test_real_data_versions_skip_the_retrain_gates(hist):
    assert promote.main(["--force-demo", "--model", "gba-prediction", "--label", "v1", "--metrics-root",
                         str(REPO / "reports" / "phase3" / "versions" / "v1"), "--dry-run"]) == 0
    assert "retrain_gates" not in V.load()["events"][-1]


def test_label_or_version_is_required():
    with pytest.raises(SystemExit):
        promote.main(["--model", "gba-prediction", "--dry-run"])
