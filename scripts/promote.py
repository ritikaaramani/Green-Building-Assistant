"""Move the W&B Registry ``production`` alias of a model collection to a given version.

    python scripts/promote.py --model gba-prediction --version v1 [--metrics reports/phase1/prediction/metrics.json]
                              [--alias production] [--dry-run]

Phase 2 Part 1 (tests and quality gates) is not implemented yet. ``check_gates()`` is the hook for it
and refuses every promotion until it exists, so today this script never moves an alias. Keep the
refusal: an alias moved without gates would put an unchecked model behind /api/v1.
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

from src.green_building.tracking.wandb_utils import REGISTRY  # noqa: E402

MODELS = {v: k for k, v in REGISTRY.items()}   # gba-prediction -> prediction
COLLECTION = "wandb-registry-model"
VERSION_RE = re.compile(r"^v\d+$")


class GatesNotImplemented(NotImplementedError):
    """Raised while Phase 2 Part 1 has not defined the quality gates."""


def check_gates(model_name: str, metrics: dict[str, Any]) -> None:
    """Quality gates a model version must pass before it may take the production alias.

    Phase 2 Part 1 will implement this: per model, the metric thresholds (for example, gba-prediction's
    test MAE at t+1h and t+24h must not be worse than the current production version's) and the test
    results the version must have. ``metrics`` is the candidate's metrics.json. Raise to refuse.
    Until Part 1 exists this refuses every promotion.
    """
    raise GatesNotImplemented(
        f"quality gates (Phase 2 Part 1) are not implemented yet, so {model_name} cannot be promoted. "
        "Implement check_gates() in scripts/promote.py first.")


def load_metrics(model_name: str, metrics_path: Optional[str]) -> dict[str, Any]:
    p = Path(metrics_path) if metrics_path else ROOT / "reports" / "phase1" / MODELS[model_name] / "metrics.json"
    if metrics_path and not p.exists():
        raise FileNotFoundError(f"metrics file {p} not found")
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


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
    ap.add_argument("--model", required=True, choices=sorted(MODELS), help="registry collection, e.g. gba-prediction")
    ap.add_argument("--version", required=True, help="artifact version to promote, e.g. v1")
    ap.add_argument("--metrics", help="candidate metrics.json (default: reports/phase1/<component>/metrics.json)")
    ap.add_argument("--alias", default="production")
    ap.add_argument("--dry-run", action="store_true", help="report what would change without saving")
    args = ap.parse_args(argv)
    if not VERSION_RE.match(args.version):
        ap.error(f"--version must look like v3, got {args.version!r}")
    metrics = load_metrics(args.model, args.metrics)
    try:
        check_gates(args.model, metrics)
    except NotImplementedError as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(move_alias(args.model, args.version, args.alias, args.dry_run)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
