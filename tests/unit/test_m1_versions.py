"""Model 1 versions: promote.py finds a non-Model-2 version's metrics folder, and a backfill re-run keeps the lifecycle
fields promote/rollback set (an archived v0 must not turn back into production). Offline, no W&B."""
from __future__ import annotations

import copy
from pathlib import Path

import pytest

from scripts import backfill_versions as B
from scripts import promote as P

REPO = Path(__file__).resolve().parents[2]


def test_version_metrics_root():
    assert P.version_metrics_root("gba-prediction", "v0") is None
    assert P.version_metrics_root("gba-prediction", "v2") == P.VERSIONS_DIR / "v2"
    assert P.version_metrics_root("gba-efficiency", "v1") == P.VERSIONS_DIR / "gba-efficiency" / "v1"
    with pytest.raises(P.ChampionError):
        P.version_metrics_root("gba-anomaly", "v7")


def test_backfill_keeps_lifecycle_fields():
    base = {"model": "gba-efficiency", "label": "v0", "origin": "backfill", "status": "production", "aliases": ["production"],
            "previous_version": None, "promoted_at": None, "promoted_by": None, "promotion_reason": None,
            "rollback_reason": None, "nulls": {"previous_version": "first version"}, "sources": {}, "notes": "rebuilt"}
    existing = copy.deepcopy(base)
    existing.update(status="archived", aliases=[], notes="old")
    new = [copy.deepcopy(base)]
    B.keep_lifecycle(new, [existing])
    assert new[0]["status"] == "archived" and new[0]["aliases"] == []
    assert new[0]["notes"] == "rebuilt"                       # non-lifecycle fields still come from the sources
    assert new[0]["nulls"] == {"previous_version": "first version"}


def test_m1_version_folders_compare_on_the_same_rows():
    import json
    s = {v: json.loads((P.VERSIONS_DIR / "gba-efficiency" / v / "series.json").read_text(encoding="utf-8")) for v in ("v0", "v1")}
    assert s["v0"]["sha256"] == s["v1"]["sha256"] and s["v0"]["series"] == len(s["v0"]["building_ids"])
