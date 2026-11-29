"""Model 3 live baseline: each building's normal share of flagged hours per week, measured on the pipeline's stored
2017 H1 (validation) anomaly scores. The live Anomaly tab compares the replay's last 7 days with it.

    .venv/Scripts/python.exe scripts/build_live_baselines.py   ->  reports/phase3/live_m3_baseline.json

For every building x meter: median and 95th percentile of the rolling 168-hour flag rate (hours flagged / hours
scored), over windows with at least 120 scored hours. Reads data/outputs/anomaly*/anomaly_scores.parquet (DVC); the
stored scores are not deployed to Vercel (322 MB), so this small file is.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.green_building.config import load_config, path  # noqa: E402

OUT = ROOT / "reports" / "phase3" / "live_m3_baseline.json"
WINDOW_H, MIN_H = 168, 120


def rates(g: pd.DataFrame) -> np.ndarray:
    s = g.set_index("timestamp")["is_anomaly"].astype(float)
    s = s.reindex(pd.date_range(s.index.min(), s.index.max(), freq="h"))
    n = s.notna().astype(float).rolling(WINDOW_H).sum()
    k = s.fillna(0).rolling(WINDOW_H).sum()
    r = (k / n)[n >= MIN_H]
    return r.to_numpy()


def main() -> None:
    cfg = load_config()
    out = {"generated_from": "stored Model 3 scores, 2017 H1 (validation split)", "window_hours": WINDOW_H,
           "min_scored_hours": MIN_H, "meters": {}}
    files = {"electricity": path("outputs", cfg) / "anomaly" / "anomaly_scores.parquet"}
    for d in sorted((path("outputs", cfg) / "anomaly_meters").glob("*/anomaly_scores.parquet")):
        files[d.parent.name] = d
    for meter, f in files.items():
        s = pd.read_parquet(f, columns=["building_id", "timestamp", "is_anomaly", "split"], filters=[("split", "==", "validation")])
        rows = {}
        for bid, g in s.groupby("building_id", observed=True):
            r = rates(g)
            if len(r) >= 24:
                rows[str(bid)] = [round(float(np.median(r)), 4), round(float(np.quantile(r, 0.95)), 4)]
        out["meters"][meter] = rows
        print(f"{meter}: {len(rows)} buildings")
    with open(OUT, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(out, separators=(",", ":")) + "\n")
    print(f"wrote {OUT.relative_to(ROOT)} ({OUT.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
