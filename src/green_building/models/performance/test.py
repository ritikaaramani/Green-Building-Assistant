"""Model 4 (building performance analysis): test the fitted models on the test split (2017-07-01 .. 2017-12-31).

    python -m src.green_building.models.performance.test [--meter electricity ...]

Read-only: nothing is refitted and no report is written.
1. Change-point models: every stored card's fitted parameters (model.py) predict the building's daily use in the test
   period; the recomputed test CV(RMSE) must equal the card's stored value, and the median per meter must equal the
   committed metrics.json (also compared there: median test CV(RMSE) of the 1P baseline, share beating it).
2. Random Forest drivers model: the saved model predicts the test days; MAE (log10) and R² must equal metrics.json.
Exit code 1 on any mismatch.
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np
import pandas as pd

from src.green_building.config import load_config, path, splits
from src.green_building.features import timeseries as fts
from src.green_building.models.common.checks import Checks
from src.green_building.models.performance import model as m4


def changepoint_check(meter: str, cards: pd.DataFrame, daily: pd.DataFrame, ref: dict, test, c: Checks) -> None:
    col = f"{meter}_total"
    g = cards[cards["meter_type"] == meter]
    d = daily.loc[(daily["date"] >= test.start) & (daily["date"] < test.end) & daily[col].notna() & daily["temp_mean_c"].notna(),
                  ["building_id", "date", "temp_mean_c", col]]
    by_b = dict(tuple(d.groupby("building_id")))
    got = []
    for card in g.itertuples(index=False):
        p = by_b.get(card.building_id)
        if p is None:
            got.append(np.nan)
            continue
        wk = (p["date"].dt.dayofweek >= 5).to_numpy(dtype=float)
        yhat = m4.predict_cp(m4.card_fit(pd.Series(card._asdict())), p["temp_mean_c"].to_numpy(), wk)
        got.append(m4.fit_stats(p[col].to_numpy(), yhat, 0)["cvrmse"])
    got, stored = np.array(got, dtype=float), g["test_cvrmse"].to_numpy(dtype=float)
    same = np.isclose(got, stored, rtol=1e-6, atol=1e-12, equal_nan=True)  # parameters round-trip: diffs ~1e-8
    c.add(f"{meter}: cards whose test CV(RMSE) is reproduced", int(same.sum()), int(len(g)))
    both = ~np.isnan(stored)
    c.add(f"{meter}: max rel. diff of a card's test CV(RMSE)",
          float(np.max(np.abs(got[both] - stored[both]) / np.maximum(np.abs(stored[both]), 1e-12))) if both.any() else 0.0, 0.0, abs_tol=1e-6)
    c.add(f"{meter}: median test CV(RMSE)", float(np.nanmedian(got)), ref["median_test_cvrmse"])
    c.add(f"{meter}: median test CV(RMSE), 1P baseline", float(g["test_baseline_cvrmse"].median()), ref["median_test_baseline_cvrmse"])
    c.add(f"{meter}: share beating the 1P baseline", float((got < g["test_baseline_cvrmse"].to_numpy()).mean()), ref["share_beats_baseline_test"])


def rf_check(daily: pd.DataFrame, buildings: pd.DataFrame, ref: dict, test, c: Checks, cfg: dict) -> None:
    """Same test rows and features as analysis.random_forest_drivers()."""
    rf = m4.load_rf(cfg)
    d = daily[daily["electricity_total"].notna() & daily["temp_mean_c"].notna() & (daily["electricity_total"] > 0)].copy()
    d["target"] = np.log10(d["electricity_total"] / d["sqm"])
    d = d[np.isfinite(d["target"])]
    d = d.join(fts.building_static(buildings.reset_index(), sorted(d["building_id"].unique())), on="building_id")
    d["weekend"] = (d["date"].dt.dayofweek >= 5).astype(float)  # added to `daily` in analysis.run()
    d["day_of_week"], d["month"] = d["date"].dt.dayofweek, d["date"].dt.month
    doy = 2 * np.pi * d["date"].dt.dayofyear / 365.25
    d["doy_sin"], d["doy_cos"] = np.sin(doy), np.cos(doy)
    p = d[(d["date"] >= test.start) & (d["date"] < test.end)]
    pred, y = rf["model"].predict(p[rf["features"]]), p["target"].to_numpy()
    c.add("RF drivers: test rows", int(len(p)), ref["rows"])
    c.add("RF drivers: test MAE (log10)", float(np.mean(np.abs(pred - y))), ref["rf"]["mae_log10"], rel=1e-9)
    c.add("RF drivers: test R2", float(1 - np.sum((pred - y) ** 2) / np.sum((y - y.mean()) ** 2)), ref["rf"]["r2"], rel=1e-9)
    c.info("RF drivers: test R2 of the peer-mean baseline", ref["peer_mean_baseline"]["r2"])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--meter", action="append", help="default: every meter with cards")
    ap.add_argument("--no-rf", action="store_true", help="skip the Random Forest check")
    a = ap.parse_args(argv)
    cfg = load_config()
    unified, test = path("unified", cfg), splits(cfg)["test"]
    ref = json.loads((path("reports", cfg) / "performance" / "metrics.json").read_text(encoding="utf-8"))
    cards, daily = m4.load_cards(cfg), pd.read_parquet(unified / "building_daily.parquet")
    c = Checks("Model 4 performance - test split (stored model parameters vs committed metrics)")
    for meter in a.meter or sorted(ref["changepoint"]):
        changepoint_check(meter, cards, daily, ref["changepoint"][meter], test, c)
    if not a.no_rf:
        rf_check(daily, pd.read_parquet(unified / "buildings.parquet").set_index("building_id"), ref["random_forest_drivers"]["test"], test, c, cfg)
    return 0 if c.report() else 1


if __name__ == "__main__":
    sys.exit(main())
