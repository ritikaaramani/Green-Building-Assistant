"""Write the v1 parity fixture from the DVC-tracked Phase 1 outputs (needs `dvc pull dvc.yaml`).

    .venv/Scripts/python.exe -m tests.fixtures.v1_parity.make_fixture

Copies, never computes: readings and weather from the unified tables, the stored Model 2 predictions and Model 3
scores for the sample building, the exact model files (gzipped) and that building's detector. The md5 of every
source file is recorded in sample.json and checked again when the fixture is unpacked.
"""
from __future__ import annotations

import gzip
import json
import shutil
import subprocess

import pandas as pd
import pyarrow.dataset as ds

from src.green_building.config import ROOT, load_config, path
from tests.fixtures.v1_parity import loader as L

CFG = load_config()
UNIFIED, OUTPUTS, MODELS = path("unified", CFG), path("outputs", CFG), path("models", CFG)


def _nullable(values) -> list:
    return [None if pd.isna(v) else float(v) for v in values]


def main() -> None:
    index = json.loads((MODELS / "anomaly" / "detectors" / "index.json").read_text(encoding="utf-8"))
    bid = sorted(index["buildings"])[0]
    buildings = pd.read_parquet(UNIFIED / "buildings.parquet")
    row = buildings[buildings["building_id"] == bid].iloc[0]
    site = row["site_id"]

    r0, r1 = L.READINGS_RANGE
    readings = ds.dataset(UNIFIED / "meter_readings", format="parquet", partitioning="hive").to_table(
        columns=["timestamp", "value"], filter=(ds.field("meter_type") == "electricity") & (ds.field("building_id") == bid)).to_pandas()
    readings = readings.set_index("timestamp")["value"].sort_index().loc[r0:r1]
    w0, w1 = L.WEATHER_RANGE
    weather = pd.read_parquet(UNIFIED / "weather_hourly.parquet")
    weather = weather[weather["site_id"] == site].set_index("timestamp").sort_index().loc[w0:w1, L.WEATHER_COLS]

    predictions = {}
    for h in (1, 24):
        t = ds.dataset(OUTPUTS / "prediction" / f"predictions_h{h}.parquet").to_table(
            columns=["timestamp", "xgboost"], filter=(ds.field("building_id") == bid) & ds.field("timestamp").isin(L.TARGETS)).to_pandas()
        stored = dict(zip(t["timestamp"], t["xgboost"]))
        predictions[f"h{h}"] = {ts.isoformat(): (None if ts not in stored else float(stored[ts])) for ts in L.TARGETS}

    a0, a1 = L.WINDOW
    anomaly = ds.dataset(OUTPUTS / "anomaly" / "anomaly_scores.parquet").to_table(
        columns=["timestamp", "forecast", "anomaly_score", "zscore", "is_anomaly", "severity"],
        filter=(ds.field("building_id") == bid) & (ds.field("timestamp") >= a0) & (ds.field("timestamp") <= a1)).to_pandas().sort_values("timestamp")
    if anomaly.empty:
        raise SystemExit(f"{bid} has no stored anomaly scores in {a0}..{a1}; pick another window")
    fc = ds.dataset(OUTPUTS / "prediction" / "predictions_h1.parquet").to_table(
        columns=["timestamp", "xgboost"], filter=(ds.field("building_id") == bid) & (ds.field("timestamp") >= a0 - 24 * L.H) & (ds.field("timestamp") <= a1)).to_pandas().sort_values("timestamp")

    L.DIR.mkdir(parents=True, exist_ok=True)
    sources = {}
    for name, gz in L.MODEL_GZ.items():
        data = (MODELS / "prediction" / name).read_bytes()
        sources[f"prediction/{name}"] = L.md5(data)
        gz.write_bytes(gzip.compress(data, compresslevel=9, mtime=0))
    if L.DETECTORS.exists():
        shutil.rmtree(L.DETECTORS)
    L.DETECTORS.mkdir()
    det = MODELS / "anomaly" / "detectors" / f"{bid}.joblib"
    shutil.copyfile(det, L.DETECTORS / det.name)
    sources[f"anomaly/detectors/{bid}.joblib"] = L.md5(det.read_bytes())
    reduced = {**index, "buildings": [bid]}
    with open(L.DETECTORS / "index.json", "w", encoding="utf-8", newline="\n") as fh:
        json.dump(reduced, fh, indent=1)
        fh.write("\n")
    rule = json.loads((MODELS / "anomaly" / "transition_hours.json").read_text(encoding="utf-8"))
    sources["anomaly/transition_hours.json"] = L.md5((MODELS / "anomaly" / "transition_hours.json").read_bytes())
    with open(L.DIR / "transition_hours.json", "w", encoding="utf-8", newline="\n") as fh:  # the rule, reduced to this building
        json.dump({**rule, "hours": {bid: rule["hours"][bid]}}, fh)
        fh.write("\n")
    for p in ("data/processed/unified/buildings.parquet", "data/processed/unified/weather_hourly.parquet",
              "data/outputs/prediction/predictions_h1.parquet", "data/outputs/prediction/predictions_h24.parquet",
              "data/outputs/anomaly/anomaly_scores.parquet"):
        sources[p] = L.md5((ROOT / p).read_bytes())

    git_sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    sample = {
        "generated": {"date": pd.Timestamp.today().strftime("%Y-%m-%d"), "git_sha": git_sha,
                      "script": "tests/fixtures/v1_parity/make_fixture.py"},
        "building": {c: (None if pd.isna(row[c]) else (bool(row[c]) if c == "has_electricity" else
                        (float(row[c]) if isinstance(row[c], float) else row[c]))) for c in L.STATIC_COLS},
        "categories": {"primaryspaceusage": sorted(buildings["primaryspaceusage"].fillna("Missing").unique()),
                       "site_id": sorted(buildings["site_id"].unique())},
        "readings": {"timestamp": [t.isoformat() for t in readings.index], "kwh": _nullable(readings.to_numpy())},
        "weather": {"timestamp": [t.isoformat() for t in weather.index], **{c: _nullable(weather[c].to_numpy()) for c in L.WEATHER_COLS}},
        "expected": {
            "predictions": predictions,
            "anomaly": {"timestamp": [t.isoformat() for t in anomaly["timestamp"]], "forecast": _nullable(anomaly["forecast"]),
                        "anomaly_score": _nullable(anomaly["anomaly_score"]), "zscore": _nullable(anomaly["zscore"]),
                        "is_anomaly": [bool(v) for v in anomaly["is_anomaly"]], "severity": [str(v) for v in anomaly["severity"]]},
            "forecasts_h1": {"timestamp": [t.isoformat() for t in fc["timestamp"]], "kwh": _nullable(fc["xgboost"])},
        },
        "sources": sources,
    }
    with open(L.SAMPLE, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(sample, fh, indent=0, separators=(",", ":"))
        fh.write("\n")
    total = sum(p.stat().st_size for p in L.DIR.rglob("*") if p.is_file())
    print(f"building {bid} (site {site}); readings {len(readings)} h, weather {len(weather)} h, anomaly rows {len(anomaly)}, "
          f"forecasts {len(fc)}; predictions {predictions}; fixture size {total / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
