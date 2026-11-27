"""Retrain gates (configs/retrain_gates.yaml): extra checks for a model version retrained on a drift scenario.

scripts/promote.py applies them only when the version's history record has ``trained_on.scenario`` set, after the
unchanged quality gates. ``evaluate(model, label, metrics_root)`` returns one result per gate with every
horizon x group check and its numbers; ``passed`` is True only when every check passes.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs" / "retrain_gates.yaml"


class RetrainGateError(RuntimeError):
    """A retrain gate cannot be evaluated (missing file or value): the promotion is refused."""


def gates_for(model: str, config: Optional[Path] = None) -> list[dict[str, Any]]:
    cfg = yaml.safe_load((config or CONFIG).read_text(encoding="utf-8")) or {}
    return [g for g in cfg.get("gates", []) if g["model"] == model]


def _dig(obj: Any, keys: list[str], where: str) -> Any:
    for k in keys:
        if not isinstance(obj, dict) or k not in obj:
            raise RetrainGateError(f"{where}: no {'.'.join(keys)}")
        obj = obj[k]
    return obj


def evaluate(model: str, label: str, metrics_root: Path, config: Optional[Path] = None) -> list[dict[str, Any]]:
    results = []
    for g in gates_for(model, config):
        checks = []
        for h in g["horizons"]:
            f = Path(metrics_root) / g["file"].format(h=h)
            try:
                data = json.loads(f.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                raise RetrainGateError(f"{g['id']}: cannot read {f.name} in the metrics root ({type(exc).__name__})") from exc
            groups = _dig(data, g["path"], f.name)
            for grp in g["groups"]:
                cell = _dig(groups, [grp], f.name)
                val = float(_dig(cell, [label, g["metric"]], f.name))
                base = float(_dig(cell, [g["must_beat"], g["metric"]], f.name))
                ref = float(_dig(cell, [g["reference"], g["metric"]], f.name))
                limit = ref * (1 + g["max_worse"])
                ok = val < base and val <= limit
                checks.append({"horizon": h, "group": grp, "rows": cell.get("rows"), g["metric"]: val,
                               g["must_beat"]: base, g["reference"]: ref, "limit": limit,
                               "worse_than_reference": val / ref - 1, "passed": ok})
        results.append({"id": g["id"], "rule": g["rule"], "description": g["description"], "metric": g["metric"],
                        "max_worse": g["max_worse"], "checks": checks, "passed": all(c["passed"] for c in checks)})
    return results


def summary(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Promotion-event field: the rule(s), every check with its numbers, and pass/fail."""
    failed = [f"{r['id']} h{c['horizon']} {c['group']}" for r in results for c in r["checks"] if not c["passed"]]
    return {"status": "pass" if results and not failed else ("fail" if failed else "unavailable"),
            "failed": failed, "gates": results}


def format_table(results: list[dict[str, Any]]) -> str:
    lines = [f"{'retrain gate':<22} {'h':>2} {'group':<17} {'MAE':>8} {'persist.':>8} {'v0':>8} {'vs v0':>7}  result",
             "-" * 86]
    for r in results:
        for c in r["checks"]:
            lines.append(f"{r['id']:<22} {c['horizon']:>2} {c['group']:<17} {c['mae']:>8.4f} {c['persistence']:>8.4f} "
                         f"{c['v0']:>8.4f} {c['worse_than_reference']:>+7.2%}  {'PASS' if c['passed'] else 'FAIL'}")
    return "\n".join(lines)
