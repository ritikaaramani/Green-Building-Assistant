"""scripts/promote.py moves the production alias only after the model's quality gates (configs/quality_gates.yaml) pass.

Gates read committed metrics files only, so these run in CI. W&B is never called: move_alias is stubbed.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from scripts import promote
from src.green_building import quality_gates as qg
from tests.unit.test_promote_rollback import history_with_candidate

REPO = Path(__file__).resolve().parents[2]
EXPECTED_GATES = {
    "gba-prediction": {"m2_h1_test_mae_vs_persistence", "m2_h24_test_mae_vs_persistence"},
    "gba-anomaly": {"m3_injection_f1_vs_time_of_week", "m3_injection_f1_vs_zscore_raw"},
    "gba-efficiency": {"m1_electricity_stability_spearman", "m1_electricity_band_agreement_2017", "m1_energystar_peer_vs_global"},
    "gba-performance": {f"m4_{m}_median_test_cvrmse_vs_1p" for m in ("electricity", "chilledwater", "steam", "hotwater", "gas")},
}


def _worsened_copy(tmp_path: Path) -> Path:
    """A copy of reports/ with the M2 h1 test MAE raised above persistence (the real file is untouched)."""
    root = tmp_path / "reports"
    shutil.copytree(REPO / "reports", root, ignore=shutil.ignore_patterns("*.parquet", "*.png", "*.txt", "*.csv", "*.log"))
    f = root / "phase1" / "prediction" / "metrics.json"
    m = json.loads(f.read_text(encoding="utf-8"))
    m["horizons"]["1"]["splits"]["test"]["xgboost"]["mae"] = m["horizons"]["1"]["splits"]["test"]["persistence"]["mae"] + 1.0
    f.write_text(json.dumps(m), encoding="utf-8")
    return root


@pytest.fixture(autouse=True)
def no_wandb(monkeypatch, tmp_path):
    monkeypatch.delenv(qg.ENV_ROOT, raising=False)
    history_with_candidate(monkeypatch, tmp_path, "gba-prediction", "v1")   # never the committed history file
    monkeypatch.setattr(promote, "move_alias", lambda *a, **k: pytest.fail("W&B must not be touched in this test"))


@pytest.mark.parametrize("model", sorted(EXPECTED_GATES))
def test_check_gates_passes_on_committed_metrics(model):
    results = promote.check_gates(model)
    assert {r.id for r in results} == EXPECTED_GATES[model]
    assert all(r.passed for r in results)


def test_check_gates_refuses_worsened_metrics(tmp_path):
    root = _worsened_copy(tmp_path)
    with pytest.raises(promote.GateFailure, match="m2_h1_test_mae_vs_persistence"):
        promote.check_gates("gba-prediction", root)
    assert all(r.passed for r in promote.check_gates("gba-anomaly", root))  # other models unaffected


def test_check_gates_refuses_unreadable_metrics(tmp_path):
    with pytest.raises(promote.GateFailure, match="could not be evaluated"):
        promote.check_gates("gba-prediction", tmp_path)
    with pytest.raises(promote.GateFailure, match="no quality gates are defined"):
        promote.check_gates("gba-nope")


def test_main_moves_alias_only_when_gates_pass(monkeypatch, capsys, tmp_path):
    calls = []
    monkeypatch.setattr(promote, "move_alias", lambda *a: calls.append(a) or {"model": a[0], "to_version": a[1], "dry_run": a[3]})
    assert promote.main(["--model", "gba-prediction", "--version", "v1", "--dry-run"]) == 0
    assert calls == [("gba-prediction", "v1", "production", True)]
    out = capsys.readouterr().out
    assert "m2_h1_test_mae_vs_persistence" in out and "PASS" in out and '"to_version": "v1"' in out

    calls.clear()
    root = _worsened_copy(tmp_path)
    assert promote.main(["--model", "gba-prediction", "--version", "v1", "--metrics-root", str(root)]) == 2
    err = capsys.readouterr().err
    assert calls == [] and "refused" in err and "m2_h1_test_mae_vs_persistence" in err


def test_argument_errors():
    with pytest.raises(SystemExit):
        promote.main(["--model", "gba-prediction", "--version", "latest"])
    with pytest.raises(SystemExit):
        promote.main(["--model", "not-a-model", "--version", "v1"])
    with pytest.raises(FileNotFoundError):
        promote.main(["--model", "gba-anomaly", "--version", "v1", "--metrics-root", "does/not/exist"])


def test_per_meter_models_use_only_their_meters_gates():
    """gba-prediction-<meter>: that meter's generated gates only; the electricity gates stay with gba-prediction."""
    res = promote.check_gates("gba-prediction-steam")
    assert {r.id for r in res} == {"m2_steam_h1_test_nmae_vs_persistence", "m2_steam_h24_test_nmae_vs_persistence"}
    assert {r.id for r in promote.check_gates("gba-prediction")} == EXPECTED_GATES["gba-prediction"]


@pytest.mark.parametrize("model", ["gba-prediction-hotwater", "gba-prediction-irrigation", "gba-prediction-solar"])
def test_per_meter_model_with_a_known_exception_is_refused(model):
    """A meter that does not beat persistence at some horizon is never promoted."""
    with pytest.raises(promote.GateFailure, match="test_nmae_vs_persistence"):
        promote.check_gates(model)


def test_unknown_per_meter_collection_is_refused():
    with pytest.raises(promote.GateFailure, match="no quality gates"):
        promote.check_gates("gba-prediction-electricity")
