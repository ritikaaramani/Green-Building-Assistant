"""Were the meters that were dead all of 2016 while reporting zeros used by Model 1 and Model 2? (read-only)

    python scripts/dead_meters_in_models.py      # needs the DVC data and reports/phase3/dead_meters.csv

Set: building-meters dead (>= 152 of 168 h zero or missing) in every 2016 week, with at least one reading in
2016, and zero in most hours of every dead week, i.e. they report zeros, not gaps (reports/phase3/dead_meters.csv,
`dead_all_year` and `dead_weeks_mostly_zero == dead_weeks`).

Model 1 (peer benchmark, data/outputs/efficiency/efficiency.parquet): is the building-meter ranked (has a peer group),
its 2016 intensity, percentile and band, and its peer group (the peer distribution every other member is ranked
against). Since 2026-11-27 Model 1 bands these meters "check_data" (reason no_valid_readings) and keeps them out of the
peer groups, so `assessed` (ranked) is 0 and `check_data_no_valid_readings` counts them.

Model 2 (per-meter XGBoost, models/prediction/train_meters.py): training rows are the 2016 hours that
`train.eligible` accepts (observed target, persistence and seasonal baselines defined, past-168-h mean > EPS_SCALE),
of which `stratified_sample` takes up to `rows_per_building` per building. The eligibility is recomputed here with
the pipeline's own functions on the same readings, for every building of the meter, so a building's share of the
training sample is known without the sampler (its count is min(eligible, rows_per_building); which rows is random).
Electricity's Model 2 (models/prediction/train.py) has no such meter (the BDG2 cleaning turned electricity zeros into
gaps). Nothing is written except reports/phase3/dead_meters_in_models.{json,csv}; no model is changed.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.green_building.config import load_config, path, splits  # noqa: E402
from src.green_building.features import timeseries as fts  # noqa: E402
from src.green_building.models.prediction import train as m2  # noqa: E402

REPORTS = ROOT / "reports" / "phase3"


def dead_zero_2016() -> pd.DataFrame:
    d = pd.read_csv(REPORTS / "dead_meters.csv")
    x = d[(d["year"] == 2016) & d["dead_all_year"] & ~d["no_reading_all_year"] & (d["dead_weeks_mostly_zero"] == d["dead_weeks"])]
    return x[["meter", "building_id"]].reset_index(drop=True)


def model1(dead: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, dict]:
    e = pd.read_parquet(path("outputs", cfg) / "efficiency" / "efficiency.parquet")
    e = e.rename(columns={"meter_type": "meter"})
    m = dead.merge(e[["meter", "building_id", "peer_group", "peer_n", "intensity_per_sqm_yr", "efficiency_percentile",
                      "efficiency_band", "band_2017", "check_data_reason"]], on=["meter", "building_id"], how="left")
    m["m1_assessed"] = m["peer_group"].notna()
    groups = m.loc[m["m1_assessed"], ["meter", "peer_group"]].drop_duplicates()
    others = e.merge(groups, on=["meter", "peer_group"]).merge(dead.assign(_d=1), on=["meter", "building_id"], how="left")
    summ = {"assessed": int(m["m1_assessed"].sum()), "of": len(m),
            "check_data_no_valid_readings": int((m["check_data_reason"] == "no_valid_readings").sum()),
            "bands": {k: int(v) for k, v in m.loc[m["m1_assessed"], "efficiency_band"].value_counts().items()},
            "peer_groups_with_one": len(groups),
            "other_building_meters_ranked_in_those_groups": int(others["_d"].isna().sum())}
    return m, summ


def model2(dead: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, dict]:
    unified, pc = path("unified", cfg), cfg["prediction"]
    train = splits(cfg)["train"]
    rows, summ = [], {}
    for meter in sorted(dead["meter"].unique()):
        y_wide = fts.load_meter_wide(unified, meter)
        mask = train.mask(pd.Series(y_wide.index)).to_numpy()
        ids = set(dead.loc[dead["meter"] == meter, "building_id"])
        y = y_wide.to_numpy(dtype="float32")
        summ[meter] = {}
        for h in pc["horizons"]:
            scale = fts.past_rolling(y_wide, 168, end_shift=h, stat="mean").to_numpy(dtype="float32")
            scale[~(scale > m2.EPS_SCALE)] = np.nan
            ok = m2.eligible(SimpleNamespace(h=h, y=y, scale=scale), mask)
            n_ok = ok.sum(0)
            used = np.minimum(n_ok, pc["rows_per_building"])
            zero = (ok & (y == 0)).sum(0)
            sel = np.array([b in ids for b in y_wide.columns])
            for j in np.nonzero(sel)[0]:
                rows.append({"meter": meter, "building_id": y_wide.columns[j], "horizon": h, "train_eligible_rows": int(n_ok[j]),
                             "train_eligible_rows_zero_target": int(zero[j]), "train_rows_sampled": int(used[j])})
            summ[meter][f"h{h}"] = {"dead_buildings": int(sel.sum()), "dead_buildings_in_training": int((used[sel] > 0).sum()),
                                    "dead_rows_sampled": int(used[sel].sum()), "all_rows_sampled": int(used.sum()),
                                    "dead_share_of_training_rows": round(float(used[sel].sum() / used.sum()), 4) if used.sum() else None,
                                    "buildings_in_training": int((used > 0).sum())}
        del y_wide, y
    return pd.DataFrame(rows), summ


def main() -> int:
    cfg = load_config()
    dead = dead_zero_2016()
    m1, s1 = model1(dead, cfg)
    m2r, s2 = model2(dead, cfg)
    wide = m2r.pivot_table(index=["meter", "building_id"], columns="horizon",
                           values=["train_eligible_rows", "train_eligible_rows_zero_target", "train_rows_sampled"])
    wide.columns = [f"m2_{a}_h{h}" for a, h in wide.columns]
    out = m1.merge(wide.reset_index(), on=["meter", "building_id"], how="left")
    out.to_csv(REPORTS / "dead_meters_in_models.csv", index=False, lineterminator="\n")
    report = {"set": "dead (>= 152 of 168 h zero or missing) in every 2016 week, some reading in 2016, zero in most hours "
                     "of every dead week (reports/phase3/dead_meters.csv)",
              "by_meter": {k: int(v) for k, v in dead["meter"].value_counts().sort_index().items()},
              "model1": s1, "model2": s2}
    with open(REPORTS / "dead_meters_in_models.json", "w", encoding="utf-8", newline="\n") as fh:
        json.dump(report, fh, indent=1)
        fh.write("\n")
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
