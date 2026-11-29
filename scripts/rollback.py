"""Roll a model collection back to the version its production version replaced, with one command.

    python scripts/rollback.py --model gba-prediction --reason "..." [--by NAME] [--dry-run]

Reads the version history (reports/phase3/model_versions.json, docs/MODEL_VERSIONING.md): the current production
record's `previous_version` is the target. Moves the W&B Registry `production` alias back to that version with
promote.py's `move_alias` and records the rollback (current -> rolled_back with the reason, previous -> production,
one `rollback` event). Refuses (exit 2, nothing changed) when the collection has no production version, no previous
version, or the previous version's W&B version is unknown.

Gates are not re-run: the target already held production after passing its gates (its record keeps that result),
and a rollback must work even when the newer version's metrics are what went wrong. --dry-run touches no W&B
alias; if W&B cannot be read at all it reports the move from the history. A dry run writes the demo copy
reports/phase3/demo/model_versions_dryrun.json (created from the committed history by the first dry run), never the
committed file; a real run writes the committed file. GBA_VERSIONS_FILE overrides both.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import promote  # noqa: E402
from src.green_building import versioning  # noqa: E402


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", required=True, help="registry collection, e.g. gba-prediction")
    ap.add_argument("--reason", required=True, help="why production is rolled back (written to the version history)")
    ap.add_argument("--by", help="who rolls back (written to the version history)")
    ap.add_argument("--dry-run", action="store_true", help="do not move the W&B alias; record the rollback as simulated")
    args = ap.parse_args(argv)
    if not args.reason.strip():
        ap.error("--reason must not be empty")
    hist_in, hist_out = versioning.read_file(args.dry_run), versioning.write_file(args.dry_run)   # dry run: demo copy
    history = versioning.load(hist_in)
    try:
        current, prev = versioning.rollback_target(history, args.model)
    except versioning.VersionError as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 2
    try:
        moved = promote.move_alias(args.model, prev["wandb_version"], "production", args.dry_run)
    except Exception as exc:  # a dry run needs no W&B
        if not args.dry_run:
            raise
        moved = {"model": args.model, "alias": "production", "from_version": current["wandb_version"],
                 "to_version": prev["wandb_version"], "dry_run": True,
                 "wandb": f"not read ({type(exc).__name__}); versions from the history"}
    print(json.dumps(moved))
    versioning.apply_rollback(history, current, prev, by=args.by, reason=args.reason, dry_run=args.dry_run, wandb_result=moved)
    print(f"history: {args.model} {current['label']} -> rolled_back, {prev['label']} -> production "
          f"(dry_run={args.dry_run}) in {versioning.save(history, hist_out)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
