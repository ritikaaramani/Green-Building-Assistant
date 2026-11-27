"""Move the W&B Registry ``production`` alias of a model collection to a given version, after its quality gates pass.

    python scripts/promote.py --model gba-prediction --version v1 [--metrics-root reports] [--alias production] [--dry-run]
    python scripts/promote.py --model gba-prediction-steam --version v0     # per-meter models (gates with `meter: steam`)
    [--label v2] [--reason "..."] [--by NAME]   # history: reports/phase3/model_versions.json (docs/MODEL_VERSIONING.md)
    python scripts/promote.py --model gba-prediction --label v2 --metrics-root reports/phase3/versions/v2 --dry-run
                                                # --version may be left out with --label: the record's W&B version

``check_gates()`` evaluates the model's gates from ``configs/quality_gates.yaml`` (Part 1,
``src/green_building/quality_gates.py``) on a metrics folder laid out like ``reports/``: the committed
metrics by default, or ``--metrics-root`` for a candidate's metrics (same as ``run_quality_checks.py``).
A gate passes when the model beats its baseline and is not more than the configured tolerance worse than
its recorded reference. Any failing gate, a model without gates, or a metrics file the config cannot read
refuses the promotion before W&B is touched (exit code 2), so an unchecked model never ends up behind
``/api/v1``.

A version retrained on a drift scenario (history record ``trained_on.scenario`` set) must also pass the retrain gates
of ``configs/retrain_gates.yaml`` (``src/green_building/retrain_gates.py``, rule C) on ``--metrics-root``; their rule,
numbers and result are recorded in the ``promote`` event (``retrain_gates``).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.green_building import quality_gates as qg  # noqa: E402
from src.green_building import retrain_gates as rg  # noqa: E402
from src.green_building import versioning  # noqa: E402
from src.green_building.tracking.wandb_utils import REGISTRY  # noqa: E402

MODELS = {v: k for k, v in REGISTRY.items()}   # gba-prediction -> prediction
# Registry collection -> `model` field of its gates in configs/quality_gates.yaml
GATE_MODEL = {"gba-efficiency": "M1", "gba-prediction": "M2", "gba-anomaly": "M3", "gba-performance": "M4"}
PER_METER = re.compile(r"^gba-(prediction|anomaly)-([a-z]+)$")   # per-meter collections (meter != electricity)


def gate_target(model_name: str) -> tuple[str, Optional[str]]:
    """(gate model tag, meter) of a collection; meter None = the Phase 1 gates (no `meter` field)."""
    if model_name in GATE_MODEL:
        return GATE_MODEL[model_name], None
    m = PER_METER.match(model_name)
    if m and m.group(2) != "electricity":
        return {"prediction": "M2", "anomaly": "M3"}[m.group(1)], m.group(2)
    raise GateFailure(f"no quality gates are defined for {model_name}; add them to configs/quality_gates.yaml first")
COLLECTION = "wandb-registry-model"
VERSION_RE = re.compile(r"^v\d+$")


class GateFailure(RuntimeError):
    """The candidate does not pass its quality gates (or they cannot be evaluated); promotion refused."""


def check_gates(model_name: str, metrics_root: Optional[str | Path] = None) -> list[qg.GateResult]:
    """Quality gates a model version must pass before it may take the production alias.

    Evaluates every gate whose ``model`` is this collection's (M1–M4) on ``metrics_root`` (default: the
    committed ``reports/`` via the config, or ``GBA_METRICS_ROOT``), plus the known-exception partition
    check for that model. Returns the gate results when all pass; raises ``GateFailure`` otherwise.
    """
    tag, meter = gate_target(model_name)
    try:
        results = [r for r in qg.evaluate_all(root=metrics_root) if r.model == tag and r.meter == meter]
        mismatches = [p for p in qg.exception_partition_problems(root=metrics_root)
                      if p.startswith(f"{tag} {meter}:" if meter else f"{tag} ")]
        # a per-meter model with a known exception (does not beat its baseline) is never promoted
        excepted = [r for r in qg.evaluate_exceptions(root=metrics_root) if r.model == tag and r.meter == meter] if meter else []
    except qg.GateConfigError as exc:
        raise GateFailure(f"quality gates for {model_name} could not be evaluated: {exc}") from exc
    if not results and not excepted:
        raise GateFailure(f"no quality gate in configs/quality_gates.yaml has model {tag!r}" + (f" and meter {meter!r}" if meter else "") + f" ({model_name})")
    failed = [r for r in results if not r.passed] + excepted
    if failed or mismatches:
        lines = [f"FAIL {r.id}: {r.message}" for r in failed] + [f"MISMATCH {p}" for p in mismatches]
        raise GateFailure(f"{model_name} fails {len(failed)} of {len(results) + len(excepted)} quality gates"
                          + (f" and {len(mismatches)} known-exception checks" if mismatches else "") + ":\n  " + "\n  ".join(lines))
    return results


def move_alias(model_name: str, version: str, alias_name: str, dry_run: bool) -> dict[str, Any]:
    """Point ``alias_name`` at ``version`` in the registry collection (only reachable after check_gates passes)."""
    import wandb
    api = wandb.Api(timeout=60)
    target = api.artifact(f"{COLLECTION}/{model_name}:{version}")
    previous = None
    try:
        current = api.artifact(f"{COLLECTION}/{model_name}:{alias_name}")
        previous = str(current.version)
    except Exception:
        current = None
    result = {"model": model_name, "alias": alias_name, "from_version": previous, "to_version": str(target.version), "dry_run": dry_run}
    if dry_run or previous == str(target.version):
        return result
    if current is not None and alias_name in current.aliases:
        current.aliases.remove(alias_name)
        current.save()
    if alias_name not in target.aliases:
        target.aliases.append(alias_name)
        target.save()
    return result


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", required=True, help="registry collection, e.g. gba-prediction or gba-prediction-steam")
    ap.add_argument("--version", help="artifact version to promote, e.g. v1 (default with --label: the record's W&B version)")
    ap.add_argument("--metrics-root", type=Path, help="metrics folder laid out like reports/ (default: the committed reports/)")
    ap.add_argument("--alias", default="production")
    ap.add_argument("--dry-run", action="store_true", help="report what would change without saving")
    ap.add_argument("--label", help="our label of the registered version (default: the record with this W&B version)")
    ap.add_argument("--reason", help="why this version is promoted (written to the version history)")
    ap.add_argument("--by", help="who promotes it (written to the version history)")
    args = ap.parse_args(argv)
    if args.model not in MODELS and not PER_METER.match(args.model):
        ap.error(f"--model must be one of {sorted(MODELS)} or gba-prediction-<meter> / gba-anomaly-<meter>, got {args.model!r}")
    if args.version is None and not args.label:
        ap.error("--version is required unless --label names a registered version")
    if args.version is not None and not VERSION_RE.match(args.version):
        ap.error(f"--version must look like v3, got {args.version!r}")
    if args.metrics_root is not None and not args.metrics_root.is_dir():
        raise FileNotFoundError(f"--metrics-root {args.metrics_root} is not a folder")
    try:
        results = check_gates(args.model, args.metrics_root)
    except GateFailure as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 2
    print(qg.format_table(results))
    hist_in, hist_out = versioning.read_file(args.dry_run), versioning.write_file(args.dry_run)   # dry run: demo copy
    history = versioning.load(hist_in)
    try:  # the version must be registered in the history before the alias moves
        target = versioning.find(history, args.model, args.label, args.version)
    except versioning.VersionError as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 2
    version = args.version or target["wandb_version"]
    retrain = None
    if (target.get("trained_on") or {}).get("scenario"):   # retrained on a drift scenario: rule C as well
        try:
            if args.metrics_root is None:
                raise rg.RetrainGateError("a version trained on a drift scenario needs --metrics-root (its version folder)")
            res = rg.evaluate(args.model, target["label"], args.metrics_root)
        except rg.RetrainGateError as exc:
            print(f"refused: retrain gates could not be evaluated: {exc}", file=sys.stderr)
            return 2
        print(rg.format_table(res))
        retrain = rg.summary(res)
        if retrain["status"] != "pass":
            print(f"refused: {args.model} {target['label']} fails the retrain gates: {', '.join(retrain['failed']) or 'none defined'}",
                  file=sys.stderr)
            return 2
    if version is None and not args.dry_run:
        print(f"refused: {args.model} {target['label']} has no W&B version (not logged yet); log it before a real promotion",
              file=sys.stderr)
        return 2
    try:
        if version is None:
            raise LookupError(f"{target['label']} has no W&B version yet")
        moved = move_alias(args.model, version, args.alias, args.dry_run)
    except Exception as exc:  # a dry run needs no W&B: report from the history when W&B cannot be read
        if not args.dry_run:
            raise
        cur = versioning.production(history, args.model)
        moved = {"model": args.model, "alias": args.alias, "from_version": cur["wandb_version"] if cur else None,
                 "to_version": version, "dry_run": True, "wandb": f"not read ({type(exc).__name__}); versions from the history"}
    print(json.dumps(moved))
    if args.alias == "production":
        versioning.apply_promotion(history, target, by=args.by, reason=args.reason, gates=versioning.gate_summary(results),
                                   dry_run=args.dry_run, wandb_result=moved, retrain_gates=retrain)
        print(f"history: {args.model} {target['label']} -> production (dry_run={args.dry_run}) in {versioning.save(history, hist_out)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
