"""Model 2 (energy consumption prediction): test the saved model on the test split (2017-07-01 .. 2017-12-31).

    python -m src.green_building.models.prediction.test [--horizon 1] [--buildings 3]

Read-only: nothing is retrained and no report is written.
1. Live check: loads the saved XGBoost model (model.py), rebuilds the feature rows of a few test buildings and predicts
   every eligible test hour; the forecasts must equal the stored ones (data/outputs/prediction/predictions_h{h}.parquet).
2. Test metrics: MAE / RMSE / R² of the model and the persistence, seasonal-naive and dummy baselines over all test
   rows, recomputed from the stored predictions; they must equal reports/phase1/prediction/metrics.json.
Exit code 1 on any mismatch.
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.green_building.config import load_config, path
from src.green_building.models.common.checks import Checks
from src.green_building.models.prediction import model as m2

MODELS = ("xgboost", "persistence", "seasonal_naive", "dummy")


def example_buildings(h: int, n: int, cfg: dict) -> list[str]:
    """n test buildings spread over the nMAE distribution (well-covered series only)."""
    pb = pd.read_csv(path("reports", cfg) / "prediction" / f"per_building_h{h}_test.csv")
    pb = pb[pb["rows"] >= 0.8 * pb["rows"].max()].sort_values("xgboost_nmae").reset_index(drop=True)
    return pb.loc[np.linspace(0.1, 0.9, n).round(3) * (len(pb) - 1) // 1, "building_id"].astype(str).tolist()


def live_check(h: int, buildings: list[str], cfg: dict, c: Checks) -> None:
    preds = path("outputs", cfg) / "prediction" / f"predictions_h{h}.parquet"
    stored = pq.read_table(preds, columns=["building_id", "timestamp", "xgboost"],
                           filters=[("building_id", "in", buildings), ("split", "==", "test")]).to_pandas()
    model, d = m2.load(h, cfg=cfg), m2.design(buildings, h, cfg)
    for bi, b in enumerate(d.buildings):
        s = stored[stored["building_id"].astype(str) == b]
        ti = d.index.get_indexer(pd.to_datetime(s["timestamp"]))
        got = m2.predict(model, d, ti, np.full(len(ti), bi))
        diff = float(np.max(np.abs(got - s["xgboost"].to_numpy()) / np.maximum(1.0, np.abs(s["xgboost"].to_numpy()))))
        c.add(f"t+{h}h {b}: test hours predicted", int(len(ti)), int(len(s)))
        c.add(f"t+{h}h {b}: max rel. diff vs stored", diff, 0.0, abs_tol=1e-3)


def metric_check(h: int, cfg: dict, c: Checks) -> None:
    committed = json.loads((path("reports", cfg) / "prediction" / "metrics.json").read_text(encoding="utf-8"))
    ref = committed["horizons"][str(h)]["splits"]["test"]
    t = pq.read_table(path("outputs", cfg) / "prediction" / f"predictions_h{h}.parquet",
                      columns=["actual", *MODELS], filters=[("split", "==", "test")]).to_pandas()
    for name in MODELS:
        got = m2.metrics(t["actual"].to_numpy(), t[name].to_numpy())
        for k in ("rows", "mae", "rmse", "r2"):
            c.add(f"t+{h}h test {name} {k}", got[k], ref[name][k])
    c.add(f"t+{h}h test: model beats persistence (MAE)", bool(ref["xgboost"]["mae"] < ref["persistence"]["mae"]), True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--horizon", type=int, choices=[1, 24], action="append", help="default: 1 and 24")
    ap.add_argument("--buildings", type=int, default=3, help="buildings for the live check (0 skips it)")
    a = ap.parse_args(argv)
    cfg = load_config()
    c = Checks("Model 2 prediction - test split (saved model vs stored outputs vs committed metrics)")
    for h in a.horizon or [1, 24]:
        if a.buildings:
            live_check(h, example_buildings(h, a.buildings, cfg), cfg, c)
        metric_check(h, cfg, c)
    return 0 if c.report() else 1


if __name__ == "__main__":
    sys.exit(main())
