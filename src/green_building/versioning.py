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
ACTIONS = ("backfill", "register", "promote", "rollback", "log", "delete")   # log: scripts/log_version_to_wandb.py; delete: removed from W&B by the owner
FIELDS = ("model", "component", "meter", "label", "wandb_version", "aliases", "status", "trained_on", "data_md5",
          "git_sha", "wandb_run_id", "created_at", "promoted_at", "promoted_by", "promotion_reason", "rollback_reason",
          "previous_version", "metrics", "metrics_test_set", "gates", "dry_run", "notes")
# fields that may be null without an explanation (they are null by nature until an event fills them)
NULL_OK = {"promoted_at", "promoted_by", "promotion_reason", "rollback_reason", "previous_version", "notes"}


class VersionError(ValueError):
    """Invalid record, unknown model/version, or a history file that does not follow the contract."""


def history_file() -> Path:
    """GBA_VERSIONS_FILE, else the committed history; on Vercel the committed reports are a runtime download
    (runtime_files.repo_path), so the API reads that copy. Locally repo_path() is DEFAULT_FILE itself."""
    if os.environ.get(ENV_FILE):
        return Path(os.environ[ENV_FILE])
    from src.green_building.runtime_files import repo_path
    return repo_path(DEFAULT_FILE.relative_to(ROOT).as_posix())


# Dry runs never write the committed history: without GBA_VERSIONS_FILE they read and write this copy (created from
# the committed file by the first dry run, then extended by later ones).
DEMO_FILE = ROOT / "reports" / "phase3" / "demo" / "model_versions_dryrun.json"


def read_file(dry_run: bool) -> Path:
    """The history a promote/rollback reads: GBA_VERSIONS_FILE if set; for a dry run the demo copy once it exists."""
    if os.environ.get(ENV_FILE) or not dry_run:
        return history_file()
    return DEMO_FILE if DEMO_FILE.exists() else DEFAULT_FILE


def write_file(dry_run: bool) -> Path:
    """The history a promote/rollback writes: GBA_VERSIONS_FILE if set; the demo copy for a dry run; else committed."""
    if os.environ.get(ENV_FILE) or not dry_run:
        return history_file()
    return DEMO_FILE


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


def find(data: dict[str, Any], model: str, label: Optional[str] = None, wandb_version: Optional[str] = None) -> dict[str, Any]:
    """The record a promotion targets: by our label, else by its W&B version. VersionError if it is not registered."""
    if label:
        return get(data, model, label)
    hits = [r for r in data["versions"] if r["model"] == model and wandb_version and r["wandb_version"] == wandb_version]
    if len(hits) != 1:
        raise VersionError(f"{model}: no single registered version with W&B version {wandb_version!r}; "
                           "register it first or pass --label")
    return hits[0]


def gate_summary(results: list) -> dict[str, Any]:
    """`gates` field from quality_gates.GateResult objects (the gates promote.py just evaluated)."""
    failed = [r.id for r in results if not r.passed]
    return {"status": "pass" if results and not failed else ("fail" if failed else "unavailable"),
            "passed": len(results) - len(failed), "total": len(results), "failed": failed,
            "reason": None if results else "no gates evaluated"}


def _set_alias(r: dict[str, Any], alias: str, on: bool) -> None:
    a = [x for x in r["aliases"] if x != alias]
    r["aliases"] = a + [alias] if on else a


def apply_promotion(data: dict[str, Any], target: dict[str, Any], *, by: Optional[str], reason: Optional[str],
                    gates: dict[str, Any], dry_run: bool, wandb_result: dict[str, Any],
                    retrain_gates: Optional[dict[str, Any]] = None, **event_extra: Any) -> dict[str, Any]:
    """target -> production; the current production version -> archived; one `promote` event. Returns the event.
    `retrain_gates` (configs/retrain_gates.yaml result, only for versions trained on a drift scenario) goes into the event,
    as do `event_extra` fields (scripts/promote.py: promotion_type, champion_challenger)."""
    model, when = target["model"], now()
    current = production(data, model)
    if current is not None and current is not target:
        current["status"] = "archived"
        _set_alias(current, "production", False)
        current["dry_run"] = current["dry_run"] or dry_run
    if current is not target:
        target["previous_version"] = current["label"] if current else None
        target["nulls"].pop("previous_version", None)
        if current is None:
            target["nulls"]["previous_version"] = "no production version before this promotion"
    target.update(status="production", promoted_at=when, promoted_by=by, promotion_reason=reason, gates=gates,
                  dry_run=dry_run, rollback_reason=None)
    _set_alias(target, "production", True)
    for f in ("promoted_at", "promoted_by", "promotion_reason"):
        target["nulls"].pop(f, None)
    if not by:
        target["nulls"]["promoted_by"] = "no --by given"
    if not reason:
        target["nulls"]["promotion_reason"] = "no --reason given"
    target.setdefault("sources", {}).update(promoted_at="scripts/promote.py", promoted_by="scripts/promote.py --by",
                                            promotion_reason="scripts/promote.py --reason", gates="scripts/promote.py check_gates()")
    validate(data)
    return add_event(data, "promote", model=model, label=target["label"], wandb_version=target["wandb_version"],
                     from_label=current["label"] if current else None,
                     from_wandb_version=current["wandb_version"] if current else None,
                     by=by, reason=reason, dry_run=dry_run, gates=gates, wandb=wandb_result, git_sha=git_sha(),
                     **({"retrain_gates": retrain_gates} if retrain_gates is not None else {}), **event_extra)


def rollback_target(data: dict[str, Any], model: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """(current production, the version it replaced). VersionError when there is nothing to roll back to."""
    if model not in collections(data):
        raise VersionError(f"unknown model {model!r}")
    current = production(data, model)
    if current is None:
        raise VersionError(f"{model} has no production version to roll back")
    prev_label = current.get("previous_version")
    if not prev_label:
        raise VersionError(f"{model} {current['label']} has no previous version to roll back to")
    prev = get(data, model, prev_label)
    if not prev.get("wandb_version"):
        raise VersionError(f"{model} {prev_label}: W&B version unknown, so the production alias cannot be moved back to it")
    return current, prev


def apply_rollback(data: dict[str, Any], current: dict[str, Any], prev: dict[str, Any], *, by: Optional[str], reason: str,
                   dry_run: bool, wandb_result: dict[str, Any]) -> dict[str, Any]:
    """current -> rolled_back (with the reason); prev -> production again; one `rollback` event. Returns the event."""
    current.update(status="rolled_back", rollback_reason=reason, dry_run=current["dry_run"] or dry_run)
    _set_alias(current, "production", False)
    prev.update(status="production", dry_run=prev["dry_run"] or dry_run)
    _set_alias(prev, "production", True)
    validate(data)
    return add_event(data, "rollback", model=current["model"], label=prev["label"], wandb_version=prev["wandb_version"],
                     from_label=current["label"], from_wandb_version=current["wandb_version"], by=by, reason=reason,
                     dry_run=dry_run, wandb=wandb_result, git_sha=git_sha())


_label_cache: dict[str, Any] = {}


def label_for(model: Optional[str], wandb_version: Optional[str], source: Optional[str]) -> Optional[str]:
    """Our label of the version being served, for the /api/v1 request log.

    Registry source: the record of `model` with that W&B version. Local source: v0, because local serving reads the
    Phase 1 files (artifacts/models/phase1/...), which are v0 of every collection. History mode (GBA_MODEL_SOURCE=history,
    gba-prediction only; the API reports it as local): the production label of the history. None when unknown; never raises."""
    if not model:
        return None
    if source == "history" or (source == "local" and model == "gba-prediction"
                               and os.environ.get("GBA_MODEL_SOURCE", "").lower() == "history"):
        try:   # serving/registry.py history mode: the files of the history's production label are served
            r = production(load(), model)
            return r["label"] if r else None
        except (OSError, ValueError, KeyError, VersionError):
            return None
    if source == "local":
        return "v0"
    try:
        p = history_file()
        key = (str(p), p.stat().st_mtime)
        if _label_cache.get("key") != key:
            _label_cache.update(key=key, data=json.loads(p.read_text(encoding="utf-8")))
        hits = [r["label"] for r in _label_cache["data"]["versions"] if r["model"] == model and r["wandb_version"] == wandb_version]
        return hits[0] if len(hits) == 1 else None
    except (OSError, ValueError, KeyError):
        return None


PUBLIC_DROP = ("sources",)   # repo file names behind each value: kept in the file, not served


def public(r: dict[str, Any]) -> dict[str, Any]:
    """A record as /api/v1/versions returns it: every contract field + `nulls`, without `sources`."""
    return {k: v for k, v in r.items() if k not in PUBLIC_DROP}
