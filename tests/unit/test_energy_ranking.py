"""Energy-impact ranking of building alerts (monitoring/run.py), on synthetic values: no data needed."""
from __future__ import annotations

import numpy as np

from src.green_building.monitoring import run as R


def test_energy_impact_rules():
    assert R.energy_impact(12.0, 10.0) == (2.0 * 168, "change")
    assert R.energy_impact(8.0, 10.0) == (2.0 * 168, "change")                 # less use counts as much as more
    assert R.energy_impact(np.nan, 10.0) == (10.0 * 168, "unmeasured")         # dead/missing week: not read as zero
    assert R.energy_impact(5.0, np.nan) == (None, None)                        # no reference: not ranked


def test_rank_by_energy_one_row_per_building_largest_first():
    blds = ["a", "b", "c", "d"]
    bld = {"week_mean": np.array([11.0, 30.0, np.nan, 5.0]), "ref_mean": np.array([10.0, 10.0, 4.0, np.nan])}
    al = [{"scope": "building", "building_id": "a", "check": "level", "recommended_action": "monitor"},
          {"scope": "building", "building_id": "b", "check": "level", "recommended_action": "investigate_building"},
          {"scope": "building", "building_id": "b", "check": "schedule", "recommended_action": "monitor"},
          {"scope": "building", "building_id": "c", "check": "dead_meter", "recommended_action": "check_meter"},
          {"scope": "building", "building_id": "d", "check": "level", "recommended_action": "monitor"},
          {"scope": "meter", "check": None}]
    top = R.rank_by_energy("electricity", blds, bld, al)
    assert [t["building_id"] for t in top] == ["b", "c", "a"]                 # d has no reference
    assert top[0] == {"rank": 1, "building_id": "b", "energy_impact": 3360.0, "energy_impact_basis": "change",
                      "checks": ["level", "schedule"], "recommended_actions": ["investigate_building", "monitor"]}
    assert top[1]["energy_impact_basis"] == "unmeasured" and top[1]["energy_impact"] == 672.0
    assert [a.get("energy_impact_rank") for a in al] == [3, 1, 1, 2, None, None]
    assert "energy_impact" not in al[-1]                                       # meter alerts are not ranked


def test_top_is_capped():
    n = R.TOP_N + 5
    blds = [f"b{i}" for i in range(n)]
    bld = {"week_mean": np.arange(n, dtype=float) + 1, "ref_mean": np.zeros(n) + 0.5}
    al = [{"scope": "building", "building_id": b, "check": "level"} for b in blds]
    top = R.rank_by_energy("gas", blds, bld, al)
    assert len(top) == R.TOP_N and top[0]["building_id"] == blds[-1]
    assert sorted(a["energy_impact_rank"] for a in al) == list(range(1, n + 1))  # every alert keeps its rank
