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
    meter: Optional[str] = None  # per-meter M2/M3 gates; None = a Phase 1 gate (electricity for M2/M3)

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
    from src.green_building.runtime_files import repo_path   # Vercel: reports are a runtime download
    return repo_path(cfg["metrics_root"])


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
    res.meter = gate.get("meter")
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
        if m.get("indicative_only"):  # solar generation: shown as indicative, never gated or flagged
            continue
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
    problems += _per_meter_partition(r, cfg)
    problems += _m1_meter_partition(r, cfg)
    return problems


# per-meter M1 (rank stability, band agreement): every meter but electricity with values is a gate if it reaches the
# electricity gate's threshold and a known exception if not (scripts/meter_gates.py writes them).
M1_METER_CHECKS = {"stability_spearman_2016_vs_2017": "m1_electricity_stability_spearman",
                   "band_agreement_2017": "m1_electricity_band_agreement_2017"}


def _m1_meter_partition(r: Path, cfg: dict) -> list[str]:
    ef = "phase1/efficiency/metrics.json"
    gates = {g["id"]: g for g in cfg["gates"]}
    have = {(e["value"][1], e["value"][2]): kind for kind, items in (("gate", cfg["gates"]), ("exception", cfg.get("known_exceptions", [])))
            for e in items if e["file"] == ef and e.get("model") == "M1" and e.get("meter")}
    problems = []
    for meter, m in sorted(json.loads((r / ef).read_text())["meters"].items()):
        if meter == "electricity":
            continue
        for key, gid in M1_METER_CHECKS.items():
            if m.get(key) is None:
                continue
            t = float(gates[gid]["threshold"])
            want = "gate" if m[key] >= t else "exception"
            if have.get((meter, key)) != want:
                problems.append(f"M1 {meter}: {key} {_fmt(m[key])} {'reaches' if want == 'gate' else 'is below'} the electricity "
                                f"threshold {t}, so it must be {_article(want)}; config has it as {have.get((meter, key), 'neither')}")
    return problems


# per-meter M2 / M3 (models/prediction/train_meters.py, models/anomaly/train.py --meter): gated if the model beats the
# baseline on test, a known exception if not. Files are optional (absent before the per-meter models exist).
PM_PRED = "phase1/prediction_meters/metrics.json"
PM_ANOM = "phase1/anomaly_meters/metrics.json"
M3_BASELINES = ("time_of_week (baseline)", "zscore_raw (baseline)")


def m2_meter_path(meter: str, h: str, method: str) -> list[str]:
    return ["meters", meter, "horizons", h, "full", "splits", "test", "per_building", "median_nmae", method]


def m3_meter_path(meter: str, method: str) -> list[str]:
    return ["meters", meter, "injection", "hour_level", method, "f1"]


def _per_meter_partition(r: Path, cfg: dict) -> list[str]:
    problems = []
    if (r / PM_PRED).exists():
        entries = _pm_entries(cfg, PM_PRED)
        for meter, m in sorted(json.loads((r / PM_PRED).read_text())["meters"].items()):
            if not m.get("published"):
                continue
            for h in sorted(m["horizons"], key=int):
                x = resolve(r, PM_PRED, m2_meter_path(meter, h, "xgboost"))
                p = resolve(r, PM_PRED, m2_meter_path(meter, h, "persistence"))
                want = "gate" if x < p else "exception"
                have = entries.get((meter, h))
                if have != want:
                    problems.append(f"M2 {meter}: h{h} test median nMAE {_fmt(x)} {'beats' if x < p else 'does not beat'} "
                                    f"persistence {_fmt(p)}, so it must be {_article(want)}; config has it as {have or 'neither'}")
    if (r / PM_ANOM).exists():
        entries = _pm_entries(cfg, PM_ANOM)
        for meter in sorted(json.loads((r / PM_ANOM).read_text())["meters"]):
            f1 = resolve(r, PM_ANOM, m3_meter_path(meter, "iforest_residual (Model 3)"))
            for base in M3_BASELINES:
                b = resolve(r, PM_ANOM, m3_meter_path(meter, base))
                want = "gate" if f1 > b else "exception"
                have = entries.get((meter, base))
                if have != want:
                    problems.append(f"M3 {meter}: injected hour F1 {_fmt(f1)} {'beats' if f1 > b else 'does not beat'} "
                                    f"{base} {_fmt(b)}, so it must be {_article(want)}; config has it as {have or 'neither'}")
    return problems


def _pm_entries(cfg: dict, file: str) -> dict:
    """(meter, horizon) for M2 or (meter, baseline method) for M3 -> 'gate' / 'exception' as configured."""
    out = {}
    for kind, items in (("gate", cfg["gates"]), ("exception", cfg.get("known_exceptions", []))):
        for e in items:
            if e["file"] != file:
                continue
            if file == PM_PRED:
                out[(e["value"][1], e["value"][3])] = kind
            else:
                out[(e["value"][1], e["baseline"][4])] = kind
    return out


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
