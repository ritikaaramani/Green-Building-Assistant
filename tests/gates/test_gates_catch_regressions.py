"""The gates must FAIL when a metric gets worse. Every test works on a COPY of the metric files in tmp_path and
points the loader at it (argument or GBA_METRICS_ROOT); the real report files are hashed before and after to
prove they were never touched."""
from __future__ import annotations

import hashlib
import json
import shutil

import pytest

from src.green_building import quality_gates as qg

CFG = qg.load_config()
REAL_ROOT = qg.REPO / CFG["metrics_root"]
TOL = float(CFG["tolerance_relative"])
GATES = {g["id"]: g for g in CFG["gates"]}
FILES = sorted({g["file"] for g in CFG["gates"] + CFG["known_exceptions"]}
               | {g["baseline_file"] for g in CFG["gates"] if "baseline_file" in g})


def _digest() -> dict[str, str]:
    return {f: hashlib.sha256((REAL_ROOT / f).read_bytes()).hexdigest() for f in FILES}


@pytest.fixture(scope="module", autouse=True)
def real_files_untouched():
    before = _digest()
    yield
    assert _digest() == before, "a real metrics file changed during the regression tests"


@pytest.fixture
def copy_root(tmp_path, monkeypatch):
    monkeypatch.delenv(qg.ENV_ROOT, raising=False)
    for f in FILES:
        (tmp_path / f).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(REAL_ROOT / f, tmp_path / f)
    return tmp_path


def _set(root, file, keys, value):
    p = root / file
    d = json.loads(p.read_text())
    node = d
    for k in keys[:-1]:
        node = node[k]
    node[keys[-1]] = value
    p.write_text(json.dumps(d))


def _worse_than_baseline(g, root) -> float:
    """A value 10% on the wrong side of the gate's baseline/threshold."""
    b = float(g["threshold"]) if "threshold" in g else qg.resolve(root, g.get("baseline_file", g["file"]), g["baseline"])
    return b + 0.1 * abs(b) if g["rule"] in ("<", "<=") else b - 0.1 * abs(b)


def _worse_than_reference(g, frac: float) -> float:
    ref = float(g["reference"])
    return ref + frac * abs(ref) if g["direction"] == "lower_is_better" else ref - frac * abs(ref)


def test_unchanged_copy_passes_every_gate(copy_root):
    results = qg.evaluate_all(root=copy_root)
    assert [r.id for r in results if not r.passed] == []
    assert qg.exception_partition_problems(copy_root) == []


@pytest.mark.parametrize("gate_id", list(GATES))
def test_gate_fails_when_model_worse_than_baseline(copy_root, gate_id):
    g = GATES[gate_id]
    bad = _worse_than_baseline(g, copy_root)
    _set(copy_root, g["file"], g["value"], bad)
    r = qg.evaluate(g, copy_root, TOL, CFG["reference_commit"])
    print(f"{gate_id}: {r.message}")
    assert not r.beats_baseline and not r.passed
    assert "must be" in r.message and g["label"] in r.message


@pytest.mark.parametrize("gate_id", list(GATES))
def test_regression_guard_fails_beyond_tolerance(copy_root, gate_id):
    """6% worse than the reference must fail the regression guard; 4% worse must not."""
    g = GATES[gate_id]
    _set(copy_root, g["file"], g["value"], _worse_than_reference(g, 0.06))
    r = qg.evaluate(g, copy_root, TOL, CFG["reference_commit"])
    print(f"{gate_id}: {r.message}")
    assert not r.within_tolerance and not r.passed and "regressed" in r.message

    _set(copy_root, g["file"], g["value"], _worse_than_reference(g, 0.04))
    assert qg.evaluate(g, copy_root, TOL, CFG["reference_commit"]).within_tolerance


def test_regression_guard_catches_drift_that_still_beats_baseline(copy_root):
    """M2 h1 MAE 6% worse than its reference is still below persistence, but the guard catches it."""
    g = GATES["m2_h1_test_mae_vs_persistence"]
    _set(copy_root, g["file"], g["value"], _worse_than_reference(g, 0.06))
    r = qg.evaluate(g, copy_root, TOL, CFG["reference_commit"])
    print(r.message)
    assert r.beats_baseline and not r.within_tolerance and not r.passed


def test_env_var_points_loader_at_worsened_copy(copy_root, monkeypatch):
    g = GATES["m2_h1_test_mae_vs_persistence"]
    _set(copy_root, g["file"], g["value"], _worse_than_baseline(g, copy_root))
    monkeypatch.setenv(qg.ENV_ROOT, str(copy_root))
    failed = [r for r in qg.evaluate_all() if not r.passed]
    print("\n".join(r.message for r in failed))
    assert [r.id for r in failed] == ["m2_h1_test_mae_vs_persistence"]


def test_exception_that_starts_passing_is_caught(copy_root):
    _set(copy_root, "phase1/performance/metrics.json", ["changepoint", "water", "median_test_cvrmse"], 0.5)
    problems = qg.exception_partition_problems(copy_root)
    print("\n".join(problems))
    assert len(problems) == 1 and "M4 water" in problems[0] and "must be a gate" in problems[0]


def test_gated_meter_that_stops_beating_1p_is_caught(copy_root):
    _set(copy_root, "phase1/performance/metrics.json", ["changepoint", "gas", "median_test_cvrmse"], 1.2)
    problems = qg.exception_partition_problems(copy_root)
    print("\n".join(problems))
    assert len(problems) == 1 and "M4 gas" in problems[0] and "must be an exception" in problems[0]


def test_missing_key_is_a_config_error(copy_root):
    p = copy_root / "phase1/prediction/metrics.json"
    d = json.loads(p.read_text())
    del d["horizons"]["1"]["splits"]["test"]["persistence"]
    p.write_text(json.dumps(d))
    with pytest.raises(qg.GateConfigError, match="persistence"):
        qg.evaluate(GATES["m2_h1_test_mae_vs_persistence"], copy_root, TOL)
