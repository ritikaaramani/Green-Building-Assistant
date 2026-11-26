"""Model version history: one record per (registry collection, version) plus an append-only event log.

File: ``reports/phase3/model_versions.json`` (``GBA_VERSIONS_FILE`` overrides it, e.g. in tests). Only the scripts
write it, through this module: ``scripts/backfill_versions.py`` (records of the models that already exist),
``scripts/promote.py`` (a promotion) and ``scripts/rollback.py`` (a rollback). It is never edited by hand.
The contract (fields, allowed values, examples) is in ``docs/MODEL_VERSIONING.md``.

Every record carries every field in ``FIELDS``. A value that is not known is ``null`` and ``nulls`` says why;
``sources`` names the file or record each value came from (kept in the file, not returned by the API).
"""
from __future__ import annotations

import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from src.green_building.config import ROOT

ENV_FILE = "GBA_VERSIONS_FILE"
DEFAULT_FILE = ROOT / "reports" / "phase3" / "model_versions.json"
SCHEMA_VERSION = 1

STATUSES = ("production", "candidate", "archived", "rolled_back")
ACTIONS = ("backfill", "register", "promote", "rollback")
FIELDS = ("model", "component", "meter", "label", "wandb_version", "aliases", "status", "trained_on", "data_md5",
          "git_sha", "wandb_run_id", "created_at", "promoted_at", "promoted_by", "promotion_reason", "rollback_reason",
          "previous_version", "metrics", "metrics_test_set", "gates", "dry_run", "notes")
# fields that may be null without an explanation (they are null by nature until an event fills them)
NULL_OK = {"promoted_at", "promoted_by", "promotion_reason", "rollback_reason", "previous_version", "notes"}


class VersionError(ValueError):
    """Invalid record, unknown model/version, or a history file that does not follow the contract."""


def history_file() -> Path:
    return Path(os.environ.get(ENV_FILE) or DEFAULT_FILE)


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def git_sha() -> Optional[str]:
    """HEAD of the working copy, or None outside a git checkout (e.g. on Vercel)."""
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(ROOT), capture_output=True, text=True, timeout=10)
        return out.stdout.strip() or None if out.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


def empty() -> dict[str, Any]:
    return {"schema_version": SCHEMA_VERSION, "versions": [], "events": []}


def load(path: Optional[Path] = None) -> dict[str, Any]:
    p = Path(path or history_file())
    if not p.exists():
        return empty()
    data = json.loads(p.read_text(encoding="utf-8"))
    validate(data)
    return data


def save(data: dict[str, Any], path: Optional[Path] = None) -> Path:
    validate(data)
    p = Path(path or history_file())
    p.parent.mkdir(parents=True, exist_ok=True)
    data["versions"] = sorted(data["versions"], key=lambda r: (r["model"], _order(r)))
    with open(p, "w", encoding="utf-8", newline="\n") as fh:   # LF everywhere (CLAUDE.md line-ending rule)
        json.dump(data, fh, indent=1, ensure_ascii=False)
        fh.write("\n")
    return p


def _order(r: dict) -> tuple:
    """Sort key inside a collection: by our label's number (v0, v1, v2 ...), then the label itself."""
    lab = str(r.get("label") or "")
    num = lab[1:].split("-")[0] if lab.startswith("v") else ""
    return (int(num) if num.isdigit() else 10 ** 6, lab)


def validate_record(r: dict[str, Any]) -> None:
    missing = [f for f in FIELDS if f not in r]
    if missing:
        raise VersionError(f"{r.get('model')} {r.get('label')}: missing fields {missing}")
    if r["status"] not in STATUSES:
        raise VersionError(f"{r['model']} {r['label']}: status {r['status']!r} not in {STATUSES}")
    unexplained = [f for f in FIELDS if r[f] is None and f not in NULL_OK and f not in (r.get("nulls") or {})]
    if unexplained:
        raise VersionError(f"{r['model']} {r['label']}: null without a reason in `nulls`: {unexplained}")
    if not isinstance(r["dry_run"], bool):
        raise VersionError(f"{r['model']} {r['label']}: dry_run must be true or false")


def validate(data: dict[str, Any]) -> None:
    if data.get("schema_version") != SCHEMA_VERSION:
        raise VersionError(f"schema_version must be {SCHEMA_VERSION}")
    seen = set()
    for r in data.get("versions", []):
        validate_record(r)
        key = (r["model"], r["label"])
        if key in seen:
            raise VersionError(f"duplicate record {key}")
        seen.add(key)
    for e in data.get("events", []):
        if e.get("action") not in ACTIONS:
            raise VersionError(f"event action {e.get('action')!r} not in {ACTIONS}")
    for model in {r["model"] for r in data.get("versions", [])}:
        prod = [r["label"] for r in data["versions"] if r["model"] == model and r["status"] == "production"]
        if len(prod) > 1:
            raise VersionError(f"{model}: more than one production record {prod}")


def records(data: dict[str, Any], model: Optional[str] = None) -> list[dict[str, Any]]:
    return [r for r in data["versions"] if model is None or r["model"] == model]


def get(data: dict[str, Any], model: str, label: str) -> dict[str, Any]:
    for r in data["versions"]:
        if r["model"] == model and r["label"] == label:
            return r
    raise VersionError(f"no version {label!r} of {model!r} in the history")


def production(data: dict[str, Any], model: str) -> Optional[dict[str, Any]]:
    return next((r for r in data["versions"] if r["model"] == model and r["status"] == "production"), None)


def upsert(data: dict[str, Any], record: dict[str, Any]) -> None:
    validate_record(record)
    data["versions"] = [r for r in data["versions"] if (r["model"], r["label"]) != (record["model"], record["label"])]
    data["versions"].append(record)


def add_event(data: dict[str, Any], action: str, **fields: Any) -> dict[str, Any]:
    if action not in ACTIONS:
        raise VersionError(f"event action {action!r} not in {ACTIONS}")
    ev = {"at": now(), "action": action, **fields}
    data["events"].append(ev)
    return ev


def collections(data: dict[str, Any]) -> list[str]:
    return sorted({r["model"] for r in data["versions"]})


PUBLIC_DROP = ("sources",)   # repo file names behind each value: kept in the file, not served


def public(r: dict[str, Any]) -> dict[str, Any]:
    """A record as /api/v1/versions returns it: every contract field + `nulls`, without `sources`."""
    return {k: v for k, v in r.items() if k not in PUBLIC_DROP}
