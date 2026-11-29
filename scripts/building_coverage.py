"""Which buildings have every model output, per meter -> reports/platform/building_coverage.json.

The site's Building dropdown lists only the buildings that have all four model outputs on at least one meter, and
greys out the meters that lack one. A building-meter is complete when it has:
  M1  an efficiency band other than check_data         (data/outputs/efficiency/efficiency.parquet)
  M2  test-period forecasts at both t+1 h and t+24 h   (reports/phase1/prediction*/per_building_*_test.csv)
  M3  a trained anomaly detector                        (artifacts/models/phase1/anomaly*/.../detectors/*.joblib)
  M4  a change-point performance card                   (data/outputs/performance/performance.parquet)
Read-only on data and models (needs the DVC outputs pulled); writes only the JSON above. Re-run after any pipeline
stage that changes these files:  python scripts/building_coverage.py
"""
from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.green_building.config import ROOT, load_config, path  # noqa: E402

METERS = ["electricity", "chilledwater", "steam", "hotwater", "gas", "water", "irrigation", "solar"]
OUT = ROOT / "reports" / "platform" / "building_coverage.json"
MISSING = {"m1": "no efficiency band (check data or too few peers)", "m2": "no test-period forecasts",
           "m3": "no anomaly detector", "m4": "no performance model"}


def coverage() -> dict:
    cfg = load_config()
    b = pd.read_parquet(path("unified", cfg) / "buildings.parquet")
    rows = pd.DataFrame([(bid, m) for m in METERS for bid in b.loc[b[f"has_{m}"], "building_id"]],
                        columns=["building_id", "meter"])
    keys = list(zip(rows.building_id, rows.meter))

    e = pd.read_parquet(path("outputs", cfg) / "efficiency" / "efficiency.parquet")
    m1 = set(zip(*e.loc[e.efficiency_band.notna() & (e.efficiency_band != "check_data"), ["building_id", "meter_type"]].values.T))

    rep = path("reports", cfg)
    m2_h = {}
    for h in (1, 24):
        s = set()
        for m in METERS:
            f = (rep / "prediction" / f"per_building_h{h}_test.csv" if m == "electricity"
                 else rep / "prediction_meters" / f"per_building_{m}_h{h}_test.csv")
            if f.exists():
                s |= {(bid, m) for bid in pd.read_csv(f, usecols=["building_id"]).building_id}
        m2_h[h] = s
    m2 = m2_h[1] & m2_h[24]

    models = path("models", cfg)
    m3 = set()
    for m in METERS:
        d = models / ("anomaly/detectors" if m == "electricity" else f"anomaly_meters/{m}/detectors")
        if d.exists():
            m3 |= {(f[: -len(".joblib")], m) for f in os.listdir(d) if f.endswith(".joblib")}

    p = pd.read_parquet(path("outputs", cfg) / "performance" / "performance.parquet", columns=["building_id", "meter_type"])
    m4 = set(zip(p.building_id, p.meter_type))

    have = {"m1": m1, "m2": m2, "m3": m3, "m4": m4}
    buildings: dict[str, dict] = {}
    per_meter = {m: {"meters": 0, "complete": 0} for m in METERS}
    for k in keys:
        bid, m = k
        miss = [c for c in ("m1", "m2", "m3", "m4") if k not in have[c]]
        ent = buildings.setdefault(bid, {"complete": [], "missing": {}})
        per_meter[m]["meters"] += 1
        if miss:
            ent["missing"][m] = miss
        else:
            ent["complete"].append(m)
            per_meter[m]["complete"] += 1
    kept = sorted(bid for bid, v in buildings.items() if v["complete"])
    return {
        "generated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "rule": "a building is listed when at least one of its meters has all four model outputs",
        "outputs": {"m1": "efficiency band other than check_data", "m2": "test-period forecasts at t+1 h and t+24 h",
                    "m3": "trained anomaly detector", "m4": "change-point performance card"},
        "missing_text": MISSING,
        "buildings_total": int(len(b)), "buildings_listed": len(kept), "per_meter": per_meter,
        "buildings": {bid: buildings[bid] for bid in kept},
        "not_listed": sorted(set(b.building_id) - set(kept)),
    }


def main() -> None:
    d = coverage()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        json.dump(d, f, indent=1, sort_keys=False)
        f.write("\n")
    print(f"{d['buildings_listed']} of {d['buildings_total']} buildings listed -> {OUT.relative_to(ROOT).as_posix()}")
    for m, v in d["per_meter"].items():
        print(f"  {m:13s} {v['complete']:5d} of {v['meters']:5d} meters complete")


if __name__ == "__main__":
    main()
