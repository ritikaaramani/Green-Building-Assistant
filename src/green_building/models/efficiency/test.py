"""Model 1 (energy efficiency assessment): test the benchmark on the test year (2017).

    python -m src.green_building.models.efficiency.test [--meter electricity ...]

Read-only: nothing is refitted and no report is written. Per meter:
1. Live check: recomputes every assessed building's 2016 and 2017 intensity from the daily data with the model's own
   code, rebuilds the peer distributions from the 2016 intensities and re-scores each building (percentile, band) and
   its 2017 intensity against them; everything must equal the stored data/outputs/efficiency/efficiency.parquet
   and the saved peer distributions (artifacts/models/phase1/efficiency/peer_distributions.parquet).
2. Test results: series assessed, band counts, stability 2016 vs 2017 (Spearman of the percentiles), band agreement
   2017 and buildings scored in 2017, recomputed from those outputs; they must equal the committed metrics.json.
Exit code 1 on any mismatch.
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src.green_building.config import load_config, path, splits
from src.green_building.models.common.checks import Checks
from src.green_building.models.efficiency import model as m1


def live_check(meter: str, out: pd.DataFrame, daily: pd.DataFrame, buildings: pd.DataFrame, cfg: dict, c: Checks) -> None:
    sp, ec = splits(cfg), cfg["efficiency"]
    g = out[out["meter_type"] == meter].set_index("building_id")
    for label, period, col in (("2016", (sp["train"].start, sp["train"].end), "intensity_per_sqm_yr"),
                               ("2017", (sp["validation"].start, sp["test"].end), "intensity_2017")):
        t = m1.intensities(daily, meter, period, buildings, cfg["data"]["min_train_coverage"]).set_index("building_id")["intensity"]
        got, ref = t.reindex(g.index).to_numpy(float), g[col].to_numpy(float)
        both = ~np.isnan(ref)
        c.add(f"{meter}: {label} intensity recomputed (buildings)", int((both & ~np.isnan(got)).sum()), int(both.sum()))
        c.add(f"{meter}: {label} intensity max rel. diff", float(np.nanmax(np.abs(got[both] - ref[both]) / np.maximum(1e-9, np.abs(ref[both])))),
              0.0, abs_tol=1e-9)
    nv = g["check_data_reason"].eq("no_valid_readings").to_numpy() if "check_data_reason" in g else np.zeros(len(g), bool)
    c.add(f"{meter}: no-valid-readings rows unranked (no peer group, no percentile)",
          int((g["peer_group"].isna() & g["efficiency_percentile"].isna()).to_numpy()[nv].sum()), int(nv.sum()))
    g = g[~nv]   # ranked rows only: the no-valid-readings meters are not peers
    peers = {k: v["intensity_per_sqm_yr"].to_numpy() for k, v in g.groupby("peer_group")}
    saved = m1.load(cfg)
    saved = saved[saved["meter_type"] == meter].set_index("peer_group")
    c.add(f"{meter}: peer groups", len(peers), int(len(saved)))
    c.add(f"{meter}: peer medians max diff", float(max(abs(np.median(v) - saved.loc[k, "median_intensity"]) for k, v in peers.items())), 0.0, abs_tol=1e-9)
    pct = np.array([m1.percentile_in(peers[r.peer_group], r.intensity_per_sqm_yr)[0] for r in g.itertuples()])
    c.add(f"{meter}: 2016 percentiles equal", int((np.round(pct, 2) == g["efficiency_percentile"].to_numpy()).sum()), int(len(g)))
    c.add(f"{meter}: 2016 bands equal", int((m1.band_of(pct, ec["bands"]) == g["efficiency_band_raw"].to_numpy()).sum()), int(len(g)))
    has17 = g["intensity_2017"].notna().to_numpy()
    p17 = np.array([m1.percentile_in(peers[r.peer_group], r.intensity_2017)[0] for r in g[has17].itertuples()])
    c.add(f"{meter}: 2017 bands equal", int((m1.band_of(p17, ec["bands"]) == g.loc[has17, "band_2017"].to_numpy()).sum()), int(has17.sum()))


def metric_check(meter: str, out: pd.DataFrame, ref: dict, c: Checks) -> None:
    g = out[out["meter_type"] == meter]
    both = g.dropna(subset=["efficiency_percentile_2017"])
    c.add(f"{meter}: assessed", int(len(g)), ref["assessed"])
    for band, n in ref["bands"].items():
        c.add(f"{meter}: band {band}", int((g["efficiency_band"] == band).sum()), n)
    c.add(f"{meter}: stability Spearman 2016 vs 2017",
          float(spearmanr(both["efficiency_percentile"], both["efficiency_percentile_2017"]).correlation), ref["stability_spearman_2016_vs_2017"])
    c.add(f"{meter}: band agreement 2017", float((both["efficiency_band_raw"] == both["band_2017"]).mean()), ref["band_agreement_2017"])
    c.add(f"{meter}: buildings scored 2017", int(len(both)), ref["buildings_scored_2017"])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--meter", action="append", help="default: every assessed consumption meter")
    a = ap.parse_args(argv)
    cfg = load_config()
    unified = path("unified", cfg)
    out = pd.read_parquet(path("outputs", cfg) / "efficiency" / "efficiency.parquet")
    metrics = json.loads((path("reports", cfg) / "efficiency" / "metrics.json").read_text(encoding="utf-8"))["meters"]
    daily = pd.read_parquet(unified / "building_daily.parquet")
    buildings = pd.read_parquet(unified / "buildings.parquet").set_index("building_id")
    c = Checks("Model 1 efficiency - test year 2017 (model code vs stored outputs vs committed metrics)")
    for meter in a.meter or [m for m in metrics if m != "solar"]:
        live_check(meter, out, daily, buildings, cfg, c)
        metric_check(meter, out, metrics[meter], c)
    return 0 if c.report() else 1


if __name__ == "__main__":
    sys.exit(main())
