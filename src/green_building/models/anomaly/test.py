"""Model 3 (energy anomaly detection): test the saved detectors on the test split (2017-07-01 .. 2017-12-31).

    python -m src.green_building.models.anomaly.test [--meter electricity] [--buildings 3]

Read-only: nothing is refitted and no report is written.
1. Live check: loads the saved detectors of a few buildings (model.py) and re-scores their stored Model 2 forecasts;
   the anomaly scores and z-scores must equal the stored ones (data/outputs/anomaly/anomaly_scores.parquet). Only
   hours whose previous 24 hours are all stored are compared (after a gap or at the start, the 6-h/24-h rolling
   features used hours that are not stored).
2. Test results: hours, buildings, flag rates (model and both baselines), suppressed transition hours and episodes by
   type and severity, recomputed from the stored scores and episodes; they must equal the committed metrics.json.
The injected-anomaly F1 (the model's accuracy measure) needs a re-injection run, so it is shown from metrics.json.
Exit code 1 on any mismatch.
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.green_building.config import load_config
from src.green_building.models.anomaly import model as m3
from src.green_building.models.anomaly.train import dirs
from src.green_building.models.common.checks import Checks


def _metrics(cfg: dict, meter: str) -> dict:
    rep = dirs(cfg, meter)[2]
    if meter == "electricity":
        return json.loads((rep / "metrics.json").read_text(encoding="utf-8"))
    return json.loads((rep.parent / "metrics.json").read_text(encoding="utf-8"))["meters"][meter]


def live_check(meter: str, n: int, cfg: dict, c: Checks) -> None:
    out_dir, model_dir = dirs(cfg, meter)[:2]
    ids = sorted(p.stem for p in (model_dir / "detectors").glob("*.joblib"))
    for b in [ids[int(i)] for i in np.linspace(0, len(ids) - 1, n + 2)[1:-1]]:
        s = pq.read_table(out_dir / "anomaly_scores.parquet", columns=["timestamp", "actual", "forecast", "anomaly_score", "zscore", "split"],
                          filters=[("building_id", "==", b)]).to_pandas().sort_values("timestamp")
        if s.empty:
            continue
        got = m3.score(m3.load(b, meter, cfg), s.rename(columns={"forecast": "xgboost"}), cfg).set_index("timestamp")
        # compare hours whose previous 24 hours are all stored (rolling features after a gap used unstored hours)
        present = pd.Series(1.0, index=pd.DatetimeIndex(s["timestamp"])).reindex(
            pd.date_range(s["timestamp"].min(), s["timestamp"].max(), freq="h"), fill_value=0.0)
        complete = present.rolling(25, min_periods=25).sum().eq(25)
        keep = s[(s["split"] == "test") & s["timestamp"].map(complete).fillna(False).astype(bool).to_numpy()].set_index("timestamp")
        keep = keep.loc[keep.index.intersection(got.index)]
        g = got.loc[keep.index]
        c.info(f"{b}: test hours compared (of {int((s['split'] == 'test').sum())})", int(len(keep)))
        c.add(f"{b}: max |score diff|", float(np.max(np.abs(g["anomaly_score"] - keep["anomaly_score"]))), 0.0, abs_tol=1e-6)
        c.add(f"{b}: max |z-score diff|", float(np.max(np.abs(g["zscore"] - keep["zscore"]))), 0.0, abs_tol=1e-6)


def metric_check(meter: str, cfg: dict, c: Checks) -> None:
    out_dir = dirs(cfg, meter)[0]
    ref = _metrics(cfg, meter)
    rt = ref["real_data"]["test"]
    s = pq.read_table(out_dir / "anomaly_scores.parquet", filters=[("split", "==", "test")],
                      columns=["building_id", "is_anomaly", "flag_iforest", "flag_zscore", "flag_zscore_raw", "flag_time_of_week",
                               "suppressed_transition"]).to_pandas()
    c.add("test hours", int(len(s)), rt["hours"])
    c.add("test buildings", int(s["building_id"].nunique()), rt["buildings"])
    for col, key in (("is_anomaly", "flag_rate"), ("flag_iforest", "flag_rate_iforest"), ("flag_zscore", "flag_rate_zscore"),
                     ("flag_zscore_raw", "flag_rate_baseline_zscore_raw"), ("flag_time_of_week", "flag_rate_baseline_time_of_week")):
        c.add(f"test {key}", float(s[col].mean()), rt[key])
    c.add("test suppressed transition hours", int(s["suppressed_transition"].sum()), rt["suppressed_transition_hours"])
    e = pd.read_parquet(out_dir / "episodes.parquet", columns=["type", "severity", "split"])
    e = e[e["split"] == "test"]
    c.add("test episodes", int(len(e)), rt["episodes"])
    for col, key in (("severity", "episodes_by_severity"), ("type", "episodes_by_type")):
        vc = e[col].value_counts()
        for k, v in rt[key].items():
            c.add(f"test episodes {col}={k}", int(vc.get(k, 0)), v)
    for method, v in ref["injection"]["hour_level"].items():
        c.info(f"injected anomalies F1, {method}", v["f1"])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--meter", default="electricity")
    ap.add_argument("--buildings", type=int, default=3, help="buildings for the live check (0 skips it)")
    a = ap.parse_args(argv)
    cfg = load_config()
    c = Checks(f"Model 3 anomaly ({a.meter}) - test split (saved detectors vs stored outputs vs committed metrics)")
    if a.buildings:
        live_check(a.meter, a.buildings, cfg, c)
    metric_check(a.meter, cfg, c)
    return 0 if c.report() else 1


if __name__ == "__main__":
    sys.exit(main())
