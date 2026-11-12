"""Sensitivity of Model 1 to the coverage thresholds (no model or metric in reports/phase1 is changed).

Reruns models.efficiency.benchmark.run() into a scratch directory with:
  * min_train_coverage in {0.4, 0.5, 0.7}            (daily rule fixed at 20 of 24 h)
  * daily rule 22 and 24 of 24 h                      (min_train_coverage fixed at 0.5)
The daily rule can only be made STRICTER here: building_daily stores coverage-gated totals plus the
observed-hour count, so totals with fewer hours than the rule are masked. A looser rule needs the panel.
Bootstrap is cut to 20 resamples for speed: assessed counts, rank stability and band agreement do not
depend on it (only the confidence column does, which is not compared).

Usage: python -m src.green_building.analysis.coverage_sensitivity <scratch dir>
Writes reports/phase1/sensitivity/coverage_m1.json.
"""
from __future__ import annotations

import copy
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src.green_building.config import load_config, path
from src.green_building.models.efficiency import benchmark as m1

SCENARIOS = [(0.4, 20), (0.5, 20), (0.7, 20), (0.5, 22), (0.5, 24)]


def main(scratch: Path) -> dict:
    base = load_config()
    unified = path("unified", base)
    daily = pd.read_parquet(unified / "building_daily.parquet")
    results = []
    for cov, hrs in SCENARIOS:
        tag = f"cov{int(cov * 100)}_h{hrs}"
        work = scratch / tag
        (work / "unified").mkdir(parents=True, exist_ok=True)
        d = daily.copy()
        for m in base["meters"]:
            if f"{m}_total" in d:
                d.loc[d[f"{m}_hours"] < hrs, [f"{m}_total", f"{m}_per_sqm"]] = float("nan")
        d.to_parquet(work / "unified" / "building_daily.parquet", index=False)
        shutil.copy(unified / "buildings.parquet", work / "unified" / "buildings.parquet")
        cfg = copy.deepcopy(base)
        cfg["data"]["min_train_coverage"] = cov
        cfg["data"]["daily_min_hours"] = hrs
        cfg["efficiency"]["bootstrap"] = 20
        for k in ("unified", "outputs", "models", "reports"):
            cfg["paths"][k] = str((work / k).resolve())   # absolute: overrides the repo root
        ev = m1.run(cfg)
        row = {"min_train_coverage": cov, "daily_min_hours": hrs, "meters": {}}
        for meter, v in ev["meters"].items():
            row["meters"][meter] = {k: v[k] for k in ("assessed", "buildings_scored_2017",
                                                      "stability_spearman_2016_vs_2017", "band_agreement_2017")}
        row["external_validity_electricity"] = ev.get("external_validity_electricity", {})
        results.append(row)
        print(tag, json.dumps(row["meters"].get("electricity")), flush=True)
    out = {"generated": datetime.now(timezone.utc).isoformat(), "model": "M1 efficiency benchmark",
           "baseline": {"min_train_coverage": base["data"]["min_train_coverage"], "daily_min_hours": base["data"]["daily_min_hours"]},
           "note": "bootstrap=20 in these runs; confidence not compared. Daily rule tested only stricter than 20/24.",
           "scenarios": results}
    rep = path("reports", base) / "sensitivity"
    rep.mkdir(parents=True, exist_ok=True)
    (rep / "coverage_m1.json").write_text(json.dumps(out, indent=2, default=str))
    return out


if __name__ == "__main__":
    main(Path(sys.argv[1]))
