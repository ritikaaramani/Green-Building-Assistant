"""Move the W&B Registry ``production`` alias of a model collection to a given version, after its quality gates pass.

    python scripts/promote.py --model gba-prediction --version v1 [--metrics-root reports] [--alias production] [--dry-run]
    python scripts/promote.py --model gba-prediction-steam --version v0     # per-meter models (gates with `meter: steam`)
    [--label v2] [--reason "..."] [--by NAME] [--force-demo]   # history: reports/phase3/model_versions.json (docs/MODEL_VERSIONING.md)
    python scripts/promote.py --model gba-prediction --label v2 --metrics-root reports/phase3/versions/v2 --dry-run
                                                # --version may be left out with --label: the record's W&B version

``check_gates()`` evaluates the model's gates from ``configs/quality_gates.yaml`` (Part 1,
``src/green_building/quality_gates.py``) on a metrics folder laid out like ``reports/``: the committed
metrics by default, or ``--metrics-root`` for a candidate's metrics (same as ``run_quality_checks.py``).
A gate passes when the model beats its baseline and is not more than the configured tolerance worse than
its recorded reference. Any failing gate, a model without gates, or a metrics file the config cannot read
refuses the promotion before W&B is touched (exit code 2), so an unchecked model never ends up behind
``/api/v1``.

Champion vs challenger: the new version (challenger) must not be worse than the current production version (champion)
on any of its gate metrics, compared on the same rows (``champion_challenger()``; docs/MODEL_VERSIONING.md section 6).
``--force-demo`` promotes anyway and records the promotion as a demo (``promotion_type: "demo"`` in the event).

A version retrained on a drift scenario (history record ``trained_on.scenario`` set) must also pass the retrain gates
of ``configs/retrain_gates.yaml`` (``src/green_building/retrain_gates.py``, rule C) on ``--metrics-root``; their rule,
numbers and result are recorded in the ``promote`` event (``retrain_gates``).
"""
from __future__ import annotations

import argparse
import json
import os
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


VERSIONS_DIR = ROOT / "reports" / "phase3" / "versions"   # metrics folder of vN (scripts/train_m2_version.py); v0 = reports/
M2_GATE = re.compile(r"^m2_h(\d+)_test_mae_vs_persistence$")


class ChampionError(RuntimeError):
    """Champion and challenger cannot be compared on the same rows."""


def _test_set_key(r: dict) -> Optional[tuple]:
    t = r.get("metrics_test_set") or {}
    return (t.get("split"), tuple(t.get("date_range") or ()), json.dumps(t.get("rows"), sort_keys=True), t.get("scenario"),
            t.get("series_sha256")) if t else None


def version_metrics_root(model: str, label: str) -> Optional[Path]:
    """Metrics folder of a version, laid out like reports/ (None = the committed reports/).
    gba-prediction: v0 -> reports/, vN -> reports/phase3/versions/vN (scripts/train_m2_version.py).
    Other collections: reports/phase3/versions/<model>/<label> (e.g. scripts/register_m1_version.py) when it exists;
    v0 without one -> reports/; any other label without one -> ChampionError."""
    if model == "gba-prediction":
        return None if label == "v0" else VERSIONS_DIR / label
    folder = VERSIONS_DIR / model / label
    if folder.is_dir():
        return folder
    if label == "v0":
        return None
    raise ChampionError(f"no metrics folder for {model} {label} ({folder.relative_to(ROOT)})")


def champion_challenger(history: dict, target: dict, results: list, metrics_root: Optional[Path]) -> dict:
    """Is the challenger (`target`) at least as good as the production version on every gate metric?

    Same rows, in this order: (1) the challenger's version folder holds both on identical rows
    (`m2_electricity_h<h>.json` `splits.test.comparison_same_rows`, gba-prediction); (2) both records name the same test
    set, so the gate values of the two metrics folders are compared. Otherwise ChampionError (cannot compare).
    `status`: `pass` (not worse anywhere), `fail`, or `skipped` (no production version, or the target is it)."""
    champ = versioning.production(history, target["model"])
    if champ is None or champ is target or champ["label"] == target["label"]:
        return {"status": "skipped", "champion": champ["label"] if champ else None,
                "reason": "no production version" if champ is None else "the target is the production version"}
    folder = Path(metrics_root) if metrics_root is not None else None
    direction = {g["id"]: g["direction"] for g in qg.load_config()["gates"]}
    checks = []
    for r in results:
        f3 = folder / "m3_electricity.json" if (folder is not None and target["model"] == "gba-anomaly") else None
        if f3 is not None and f3.exists():      # Model 3: both versions scored on the same injected hours
            r3 = json.loads(f3.read_text(encoding="utf-8"))
            same = r3.get("comparison_same_rows", {})
            if target["label"] in same and champ["label"] in same:
                checks.append({"gate": r.id, "metric": "injected-anomaly hour F1",
                               "rows": f"same hours ({f3.name}, {r3['scored_hours']} hours)",
                               "challenger": same[target["label"]]["f1"], "champion": same[champ["label"]]["f1"],
                               "direction": direction[r.id]})
                continue
        m = M2_GATE.match(r.id)
        f = folder / f"m2_electricity_h{m.group(1)}.json" if (m and folder is not None and target["model"] == "gba-prediction") else None
        if f is not None and f.exists():
            same = json.loads(f.read_text(encoding="utf-8"))["splits"]["test"].get("comparison_same_rows", {})
            if target["label"] in same and champ["label"] in same:
                checks.append({"gate": r.id, "metric": "test MAE (kWh)", "rows": f"same rows ({f.name}, {same[champ['label']]['rows']} rows)",
                               "challenger": same[target["label"]]["mae"], "champion": same[champ["label"]]["mae"],
                               "direction": direction[r.id]})
                continue
        if _test_set_key(target) is None or _test_set_key(target) != _test_set_key(champ):
            raise ChampionError(f"{r.id}: {target['label']} and the production version {champ['label']} are not measured on the "
                                f"same rows (different metrics_test_set and no comparison_same_rows entry); cannot compare")
        croot = version_metrics_root(target["model"], champ["label"])
        cval = next(x for x in qg.evaluate_all(root=croot) if x.id == r.id).value
        checks.append({"gate": r.id, "metric": r.label, "rows": "same test set (metrics_test_set)",
                       "challenger": r.value, "champion": cval, "direction": direction[r.id]})
    for c in checks:
        c["worse"] = c["challenger"] > c["champion"] if c["direction"] == "lower_is_better" else c["challenger"] < c["champion"]
    failed = [c["gate"] for c in checks if c["worse"]]
    return {"status": "fail" if failed else "pass", "champion": champ["label"], "challenger": target["label"],
            "rule": "the challenger may not be worse than the champion on any gate metric, on the same rows",
            "checks": checks, "failed": failed}


def format_champion(cc: dict) -> str:
    if cc["status"] == "skipped":
        return f"champion vs challenger: skipped ({cc['reason']})"
    rows = [f"champion {cc['champion']} vs challenger {cc['challenger']} ({cc['rule']}):"]
    for c in cc["checks"]:
        rows.append(f"  {c['gate']:34s} challenger {c['challenger']:.4f}  champion {c['champion']:.4f}  "
                    f"{'WORSE' if c['worse'] else 'not worse'}  [{c['rows']}]")
    return "\n".join(rows)


def move_alias(model_name: str, version: str, alias_name: str, dry_run: bool) -> dict[str, Any]:
    """Point ``alias_name`` at ``version`` in the registry collection (only reachable after check_gates passes).
    A real move is refused under WANDB_MODE=disabled/offline: wandb.Api ignores WANDB_MODE and would use the machine's
    login (a test once moved gba-prediction:production this way, 2026-11-27)."""
    if not dry_run and os.environ.get("WANDB_MODE", "").lower() in ("disabled", "offline"):
        raise RuntimeError(f"refused to move {model_name}:{alias_name}: WANDB_MODE={os.environ['WANDB_MODE']}")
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
    ap.add_argument("--force-demo", action="store_true",
                    help="promote even if the challenger is worse than the production version; recorded as a demo promotion")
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
    promotion_type, cc = "normal", None
    if args.alias == "production":   # champion vs challenger (quality gates passed above)
        try:
            cc = champion_challenger(history, target, results, args.metrics_root)
        except ChampionError as exc:
            if not args.force_demo:
                print(f"refused: {exc}", file=sys.stderr)
                return 2
            cc = {"status": "not_comparable", "reason": str(exc), "failed": []}
        if cc["status"] != "skipped":
            print(format_champion(cc) if cc["status"] != "not_comparable" else f"champion vs challenger: {cc['reason']}")
        if cc["status"] in ("fail", "not_comparable"):
            if not args.force_demo:
                print(f"refused: {args.model} {target['label']} is worse than the production version {cc['champion']} on "
                      f"{', '.join(cc['failed'])}; --force-demo promotes it as a demo promotion", file=sys.stderr)
                return 2
            promotion_type = "demo"
            print(f"DEMO promotion (--force-demo): {target['label']} is promoted although it does not beat the production "
                  f"version; recorded as promotion_type 'demo'")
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
                                   dry_run=args.dry_run, wandb_result=moved, retrain_gates=retrain,
                                   promotion_type=promotion_type, champion_challenger=cc)
        print(f"history: {args.model} {target['label']} -> production (dry_run={args.dry_run}) in {versioning.save(history, hist_out)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
