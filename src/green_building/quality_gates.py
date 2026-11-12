"""Quality gates over the committed metric files (configs/quality_gates.yaml).

A gate passes when (1) the model value beats its baseline or fixed threshold by the configured rule, and
(2) the value is not worse than its recorded `reference` by more than `tolerance_relative`. Only committed
JSON files are read: no DVC data, no retraining.

The metrics root defaults to `metrics_root` in the config (relative to the repo). Pass `root=` or set the
GBA_METRICS_ROOT environment variable to evaluate a different folder with the same layout, e.g. a worsened
copy in a test. Nothing here ever writes to a metrics file.
"""
from __future__ import annotations

import json
import operator
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import yaml

REPO = Path(__file__).resolve().parents[2]
CONFIG = REPO / "configs" / "quality_gates.yaml"
ENV_ROOT = "GBA_METRICS_ROOT"
RULES = {"<": operator.lt, "<=": operator.le, ">": operator.gt, ">=": operator.ge}
DIRECTIONS = {"lower_is_better", "higher_is_better"}


class GateConfigError(ValueError):
    """The config points at a file or JSON key that does not exist, or is malformed."""


@dataclass
class GateResult:
    id: str
    model: str
    label: str
    value: float
    baseline: float
    baseline_label: str
    rule: str
    beats_baseline: bool
    reference: Optional[float] = None
    regression_limit: Optional[float] = None
    within_tolerance: bool = True
    message: str = ""

    @property
    def passed(self) -> bool:
        return self.beats_baseline and self.within_tolerance


def load_config(path: Path | str = CONFIG) -> dict:
    cfg = yaml.safe_load(Path(path).read_text())
    for key in ("reference_commit", "tolerance_relative", "metrics_root", "gates"):
        if key not in cfg:
            raise GateConfigError(f"{path}: missing top-level key {key!r}")
    return cfg


def metrics_root(cfg: dict, root: Path | str | None = None) -> Path:
    if root is not None:
        return Path(root)
    if os.environ.get(ENV_ROOT):
        return Path(os.environ[ENV_ROOT])
    return REPO / cfg["metrics_root"]


def resolve(root: Path, file: str, keys: list[str]) -> float:
    f = root / file
    if not f.exists():
        raise GateConfigError(f"metrics file not found: {f}")
    node: Any = json.loads(f.read_text())
    for i, k in enumerate(keys):
        if not isinstance(node, dict) or k not in node:
            raise GateConfigError(f"{file}: key {k!r} not found at path {keys[:i + 1]}")
        node = node[k]
    if not isinstance(node, (int, float)) or isinstance(node, bool):
        raise GateConfigError(f"{file}: {keys} is {node!r}, not a number")
    return float(node)


def _fmt(x: float) -> str:
    return f"{x:.4g}"


def evaluate(gate: dict, root: Path, tolerance: float, ref_commit: str = "") -> GateResult:
    if gate["rule"] not in RULES:
        raise GateConfigError(f"{gate['id']}: unknown rule {gate['rule']!r}")
    value = resolve(root, gate["file"], gate["value"])
    if "threshold" in gate:
        baseline, blabel = float(gate["threshold"]), "threshold"
    else:
        baseline = resolve(root, gate.get("baseline_file", gate["file"]), gate["baseline"])
        blabel = gate["baseline_label"]
    beats = RULES[gate["rule"]](value, baseline)
    res = GateResult(gate["id"], gate["model"], gate["label"], value, baseline, blabel, gate["rule"], beats)
    msgs = [] if beats else [f"{gate['label']} {_fmt(value)} must be {gate['rule']} {blabel} {_fmt(baseline)}"]

    if "reference" in gate:
        direction = gate.get("direction")
        if direction not in DIRECTIONS:
            raise GateConfigError(f"{gate['id']}: direction must be one of {sorted(DIRECTIONS)}")
        ref = float(gate["reference"])
        if direction == "lower_is_better":
            limit = ref + tolerance * abs(ref)
            ok = value <= limit
            worse = "higher"
        else:
            limit = ref - tolerance * abs(ref)
            ok = value >= limit
            worse = "lower"
        res.reference, res.regression_limit, res.within_tolerance = ref, limit, ok
        if not ok:
            msgs.append(f"{gate['label']} {_fmt(value)} regressed: more than {tolerance:.0%} {worse} than reference "
                        f"{_fmt(ref)} (commit {ref_commit[:7]}); limit {_fmt(limit)}")
    res.message = "; ".join(msgs) if msgs else (
        f"{gate['label']} {_fmt(value)} {gate['rule']} {blabel} {_fmt(baseline)}")
    return res


def evaluate_all(root: Path | str | None = None, config: Path | str = CONFIG) -> list[GateResult]:
    cfg = load_config(config)
    r = metrics_root(cfg, root)
    return [evaluate(g, r, float(cfg["tolerance_relative"]), cfg["reference_commit"]) for g in cfg["gates"]]


def evaluate_exceptions(root: Path | str | None = None, config: Path | str = CONFIG) -> list[GateResult]:
    """Known exceptions use the same fields (no reference). `beats_baseline` is expected to be False."""
    cfg = load_config(config)
    r = metrics_root(cfg, root)
    return [evaluate(g, r, float(cfg["tolerance_relative"])) for g in cfg.get("known_exceptions", [])]


def exception_partition_problems(root: Path | str | None = None, config: Path | str = CONFIG) -> list[str]:
    """Compare the config with reality for the two families that have known exceptions.

    M4: every meter in changepoint must be gated if it beats 1P on test and listed as an exception if not.
    M1 external validity: every check must be gated if the peer percentile beats the global ranking in the
    expected direction (positive: higher, negative: lower) and listed as an exception if not.
    Returns human-readable problems; empty means config and reality agree.
    """
    cfg = load_config(config)
    r = metrics_root(cfg, root)
    entries = [(g, "gate") for g in cfg["gates"]] + [(g, "exception") for g in cfg.get("known_exceptions", [])]
    problems = []

    def listed(file: str, prefix: list[str]) -> dict[str, str]:
        return {e["value"][len(prefix)]: kind for e, kind in entries
                if e["file"] == file and e["value"][:len(prefix)] == prefix}

    pf = "phase1/performance/metrics.json"
    cp = json.loads((r / pf).read_text())["changepoint"]
    where = listed(pf, ["changepoint"])
    for meter, m in sorted(cp.items()):
        beats = m["median_test_cvrmse"] < m["median_test_baseline_cvrmse"]
        want = "gate" if beats else "exception"
        if where.get(meter) != want:
            problems.append(f"M4 {meter}: median test CV(RMSE) {_fmt(m['median_test_cvrmse'])} "
                            f"{'beats' if beats else 'does not beat'} 1P {_fmt(m['median_test_baseline_cvrmse'])}, "
                            f"so it must be {_article(want)}; config has it as {where.get(meter, 'neither')}")

    ef = "phase1/efficiency/metrics.json"
    ext = json.loads((r / ef).read_text())["external_validity_electricity"]
    where = listed(ef, ["external_validity_electricity"])
    for check, m in sorted(ext.items()):
        peer, glob = m["spearman_peer_percentile"], m["spearman_global_baseline"]
        beats = peer > glob if m["expected_sign"] == "positive" else peer < glob
        want = "gate" if beats else "exception"
        if where.get(check) != want:
            problems.append(f"M1 {check}: peer Spearman {_fmt(peer)} {'beats' if beats else 'does not beat'} "
                            f"global {_fmt(glob)} (expected sign {m['expected_sign']}), so it must be {_article(want)}; "
                            f"config has it as {where.get(check, 'neither')}")
    return problems


def _article(kind: str) -> str:
    return "a gate" if kind == "gate" else "an exception"


def format_table(results: list[GateResult]) -> str:
    rows = [("gate", "model value", "baseline / threshold", "reference (tol)", "result")]
    for r in results:
        ref = "-" if r.reference is None else f"{_fmt(r.reference)} (limit {_fmt(r.regression_limit)})"
        rows.append((r.id, _fmt(r.value), f"{r.rule} {_fmt(r.baseline)} ({r.baseline_label})", ref,
                     "PASS" if r.passed else "FAIL"))
    w = [max(len(row[i]) for row in rows) for i in range(len(rows[0]))]
    line = lambda row: "  ".join(c.ljust(w[i]) for i, c in enumerate(row)).rstrip()
    return "\n".join([line(rows[0]), "  ".join("-" * x for x in w)] + [line(r) for r in rows[1:]])
