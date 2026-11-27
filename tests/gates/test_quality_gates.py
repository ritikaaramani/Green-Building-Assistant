"""Quality gates on the committed Phase 1 (and legacy CBECS Model 1) metric files.

One test per gate in configs/quality_gates.yaml. Reads only committed JSON (no DVC data, no retraining), so it
runs in CI. GBA_METRICS_ROOT (or the config's `metrics_root`) selects the folder; see docs/TESTING.md.
"""
from __future__ import annotations

import re

import pytest

from src.green_building import quality_gates as qg

CFG = qg.load_config()
GATES = {g["id"]: g for g in CFG["gates"]}
EXCEPTIONS = {g["id"]: g for g in CFG.get("known_exceptions", [])}


@pytest.fixture(scope="module")
def root():
    return qg.metrics_root(CFG)


@pytest.mark.parametrize("gate_id", list(GATES))
def test_gate(gate_id, root, record_property):
    r = qg.evaluate(GATES[gate_id], root, float(CFG["tolerance_relative"]), CFG["reference_commit"])
    record_property("value", r.value)
    record_property("baseline", r.baseline)
    assert r.beats_baseline, r.message
    assert r.within_tolerance, r.message


@pytest.mark.parametrize("exc_id", list(EXCEPTIONS))
def test_known_exception_still_does_not_pass(exc_id, root):
    """A known exception that starts passing must be promoted to a gate (and removed from the list)."""
    r = qg.evaluate(EXCEPTIONS[exc_id], root, float(CFG["tolerance_relative"]))
    assert not r.beats_baseline, (f"{exc_id} now passes ({r.message}); move it from known_exceptions to gates "
                                  "and update docs/MODEL_LIMITATIONS.md")


def test_known_exceptions_match_reality(root):
    """Every M4 meter and every M1 external check is a gate if it beats its baseline and an exception if not."""
    problems = qg.exception_partition_problems(root)
    assert not problems, "\n".join(problems)


def test_config_is_complete():
    assert re.fullmatch(r"[0-9a-f]{40}", CFG["reference_commit"])
    assert CFG["tolerance_relative"] == 0.05
    assert len(GATES) == len(CFG["gates"]), "duplicate gate ids"
    for g in CFG["gates"]:
        assert {"id", "model", "file", "value", "label", "rule", "direction", "reference", "reason"} <= set(g), g["id"]
        assert ("threshold" in g) != ("baseline" in g), f"{g['id']}: exactly one of threshold / baseline"
        assert g["rule"] in qg.RULES and g["direction"] in qg.DIRECTIONS
        # the rule direction must agree with lower/higher-is-better
        assert (g["rule"] in ("<", "<=")) == (g["direction"] == "lower_is_better"), g["id"]
    for g in CFG.get("known_exceptions", []):
        assert {"id", "model", "file", "value", "rule", "reason"} <= set(g), g["id"]
        assert ("threshold" in g) != ("baseline" in g), f"{g['id']}: exactly one of threshold / baseline"
