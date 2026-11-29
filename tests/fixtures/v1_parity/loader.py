"""Committed parity fixture for the v1 inference service: one building, its inputs, the stored outputs and the model files.

Layout of ``tests/fixtures/v1_parity/`` (written by ``make_fixture.py`` from the DVC-tracked Phase 1 outputs):

* ``sample.json``: building metadata, category lists, hourly readings and weather for the sample windows,
  expected Model 2 predictions at ``TARGETS``, expected Model 3 scores over ``WINDOW``, the stored t+1h forecasts
  the anomaly stage used, and the md5 of every source file.
* ``xgb_h1.json.gz`` / ``xgb_h24.json.gz``: the exact ``artifacts/models/phase1/prediction`` files, gzipped.
* ``detectors/<building>.joblib`` + ``detectors/index.json``: that building's Model 3 detector and the index
  reduced to that building (features and training config unchanged).
* ``transition_hours.json``: Model 3's transition-suppression rule (``applied`` flag + that building's hours).

Nothing here trains or re-derives a value; every number is copied from the pipeline outputs.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

import pandas as pd

DIR = Path(__file__).resolve().parent
SAMPLE = DIR / "sample.json"
MODEL_GZ = {"xgb_h1.json": DIR / "xgb_h1.json.gz", "xgb_h24.json": DIR / "xgb_h24.json.gz"}
DETECTORS = DIR / "detectors"

WEATHER_COLS = ["airTemperature", "dewTemperature", "cloudCoverage", "windSpeed", "seaLvlPressure"]
STATIC_COLS = ["building_id", "site_id", "primaryspaceusage", "sqm", "yearbuilt", "numberoffloors", "lat", "has_electricity"]

# The hours the parity tests check (shared with tests/smoke/test_v1_inference.py).
TARGETS = [pd.Timestamp("2017-07-01 13:00"), pd.Timestamp("2017-09-06 10:00"), pd.Timestamp("2017-12-15 03:00")]
WINDOW = (pd.Timestamp("2017-09-10 00:00"), pd.Timestamp("2017-09-12 23:00"))
H = pd.Timedelta(hours=1)
# Readings / weather ranges the tests slice from (superset of what each request sends).
READINGS_RANGE = (min(TARGETS[0] - 25 * H - 400 * H, WINDOW[0] - 200 * H), max(TARGETS[-1], WINDOW[1]))
WEATHER_RANGE = (min(TARGETS[0] - 47 * H, WINDOW[0] - 47 * H), max(TARGETS[-1], WINDOW[1]))


def available() -> bool:
    return SAMPLE.exists() and all(p.exists() for p in MODEL_GZ.values()) and (DETECTORS / "index.json").exists()


def md5(data: bytes) -> str:
    return hashlib.md5(data).hexdigest()


def load() -> dict[str, Any]:
    return json.loads(SAMPLE.read_text(encoding="utf-8"))


def readings(sample: dict[str, Any]) -> pd.Series:
    r = sample["readings"]
    return pd.Series(pd.array(r["kwh"], dtype="Float64").to_numpy(dtype="float64", na_value=float("nan")),
                     index=pd.to_datetime(r["timestamp"]), name="value").sort_index()


def weather(sample: dict[str, Any]) -> pd.DataFrame:
    w = sample["weather"]
    out = pd.DataFrame({c: pd.array(w[c], dtype="Float64").to_numpy(dtype="float64", na_value=float("nan")) for c in WEATHER_COLS},
                       index=pd.to_datetime(w["timestamp"]))
    return out.sort_index()


def buildings_frame(sample: dict[str, Any]) -> pd.DataFrame:
    """A buildings table that encodes the sample building exactly as the full table did.

    ``features.timeseries.building_static`` codes ``primaryspaceusage`` and ``site_id`` as sorted category codes
    over the whole table, so the frame carries one filler row per category (no electricity, never served).
    """
    b = sample["building"]
    usages, sites = sample["categories"]["primaryspaceusage"], sample["categories"]["site_id"]
    rows = [dict(b)]
    for i, u in enumerate(usages):
        rows.append({"building_id": f"_fixture_usage_{i}", "site_id": sites[i % len(sites)],
                     "primaryspaceusage": None if u == "Missing" else u, "sqm": 1.0, "yearbuilt": None,
                     "numberoffloors": None, "lat": None, "has_electricity": False})
    for i, s in enumerate(sites):
        rows.append({"building_id": f"_fixture_site_{i}", "site_id": s, "primaryspaceusage": None, "sqm": 1.0,
                     "yearbuilt": None, "numberoffloors": None, "lat": None, "has_electricity": False})
    frame = pd.DataFrame(rows, columns=STATIC_COLS)
    for c in ("sqm", "yearbuilt", "numberoffloors", "lat"):
        frame[c] = frame[c].astype("float64")
    frame["has_electricity"] = frame["has_electricity"].astype(bool)
    return frame


def install_models(dst: Path, sample: dict[str, Any]) -> Path:
    """Unpack the model files into ``dst/{prediction,anomaly}`` (the layout of ``artifacts/models/phase1``) and verify md5s."""
    pred = dst / "prediction"
    pred.mkdir(parents=True, exist_ok=True)
    for name, gz in MODEL_GZ.items():
        data = gzip.decompress(gz.read_bytes())
        want = sample["sources"][f"prediction/{name}"]
        if md5(data) != want:
            raise ValueError(f"{gz.name} does not unpack to the recorded model file (md5 {md5(data)} != {want})")
        (pred / name).write_bytes(data)
    det_dst = dst / "anomaly" / "detectors"
    det_dst.mkdir(parents=True, exist_ok=True)
    for p in DETECTORS.iterdir():
        shutil.copyfile(p, det_dst / p.name)
    rule = DIR / "transition_hours.json"  # Model 3 post-processing rule (absent in fixtures made before it existed)
    if rule.exists():
        shutil.copyfile(rule, dst / "anomaly" / "transition_hours.json")
    bid = sample["building"]["building_id"]
    got = md5((det_dst / f"{bid}.joblib").read_bytes())
    want = sample["sources"][f"anomaly/detectors/{bid}.joblib"]
    if got != want:
        raise ValueError(f"detector for {bid} differs from the recorded file (md5 {got} != {want})")
    return dst


def expected_prediction(sample: dict[str, Any], ts: pd.Timestamp, horizon: int):
    v = sample["expected"]["predictions"][f"h{horizon}"].get(ts.isoformat())
    return None if v is None else float(v)


def expected_anomaly(sample: dict[str, Any]) -> pd.DataFrame:
    a = sample["expected"]["anomaly"]
    frame = pd.DataFrame(a)
    frame["timestamp"] = pd.to_datetime(frame["timestamp"])
    return frame.set_index("timestamp").sort_index()


def stored_forecasts(sample: dict[str, Any]) -> pd.DataFrame:
    f = sample["expected"]["forecasts_h1"]
    return pd.DataFrame({"timestamp": pd.to_datetime(f["timestamp"]), "xgboost": [float(v) for v in f["kwh"]]})
