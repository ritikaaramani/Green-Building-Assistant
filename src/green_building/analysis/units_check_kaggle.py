"""Compare BDG2 raw meter values with the Kaggle (GEPIII) 2017 values for the same building-hours.

ratio = median(raw / kaggle) per site x meter, over hours where both are > 0.
If raw/ is already unified to kWh, the ratio should equal the wiki's conversion factor for sites
whose Kaggle units are not kWh (e.g. 0.293071 for kBTU), and 1.0 where Kaggle is already kWh.
Up to 6 buildings per site x meter; Kaggle meter codes 0..3 = electricity, chilledwater, steam, hotwater.

Usage: python -m src.green_building.analysis.units_check_kaggle . reports/phase1/data/units_check_kaggle.csv
Result (2026-11-10): every ratio equals the BDG2 wiki factor (p10-p90 within 1e-5), see docs/DATA_CARD.md.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

root = Path(sys.argv[1])
meta = pd.read_csv(root / "data/raw/bdg2/metadata/metadata.csv", usecols=["building_id", "site_id", "building_id_kaggle"])
meta = meta.dropna(subset=["building_id_kaggle"])
meta["building_id_kaggle"] = meta["building_id_kaggle"].astype(int)
name_of = dict(zip(meta["building_id_kaggle"], meta["building_id"]))
site_of = dict(zip(meta["building_id"], meta["site_id"]))

kag = pd.read_csv(root / "data/raw/bdg2/meters/kaggle/kaggle.csv", usecols=["building_id", "meter", "timestamp", "meter_reading"],
                  dtype={"building_id": "int32", "meter": "int8", "meter_reading": "float32"})
kag["name"] = kag["building_id"].map(name_of)
kag = kag.dropna(subset=["name"])
kag["site"] = kag["name"].map(site_of)
rows = []
for code, meter in enumerate(["electricity", "chilledwater", "steam", "hotwater"]):
    k = kag[kag["meter"] == code]
    sample = k.groupby("site")["name"].apply(lambda s: sorted(s.unique())[:6]).to_dict()
    cols = sorted({b for bs in sample.values() for b in bs})
    raw = pd.read_csv(root / f"data/raw/bdg2/meters/raw/{meter}.csv", usecols=lambda c: c == "timestamp" or c in cols)
    raw = raw.melt(id_vars="timestamp", var_name="name", value_name="raw")
    k = k[k["name"].isin(cols)]
    m = k.merge(raw, on=["name", "timestamp"], how="inner")
    m = m[(m["raw"] > 0) & (m["meter_reading"] > 0)]
    for site, g in m.groupby("site"):
        r = g["raw"] / g["meter_reading"]
        rows.append({"meter": meter, "site": site, "buildings": g["name"].nunique(), "hours": len(g),
                     "median_ratio": round(float(r.median()), 6), "p10": round(float(r.quantile(.1)), 6),
                     "p90": round(float(r.quantile(.9)), 6)})
    del raw, m
out = pd.DataFrame(rows).sort_values(["meter", "site"])
pd.set_option("display.width", 200)
print(out.to_string(index=False))
out.to_csv(sys.argv[2], index=False)
