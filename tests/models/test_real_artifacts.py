"""Model-level checks on the REAL Phase 1 artifacts (artifacts/models/phase1/*, data/outputs/*).

Same shapes and ranges as tests/models/test_model_level.py, plus consistency with the committed metrics JSON
(row/detector/card counts, flag rate). Marked `data`: every test skips with a "needs DVC data" reason when its
files are not pulled (`dvc pull dvc.yaml`). Large parquet files are streamed in batches to bound memory.
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest
import xgboost as xgb

from src.green_building.config import load_config, path, splits
from src.green_building.models.anomaly import train as m3
from src.green_building.models.anomaly.detector import FEATURES, BuildingDetector

CFG = load_config()
SP = splits(CFG)
MODELS, OUTPUTS, REPORTS = path("models", CFG), path("outputs", CFG), path("reports", CFG)
_REPO = Path(__file__).resolve().parents[2]

BANDS = {"efficient", "typical", "inefficient", "uncertain", "check_data"}
FORMS = {"1P", "3PH", "3PC", "5P"}
EPISODE_TYPES = {"spike", "drop", "level_shift", "elevated_baseload", "weekend_operation", "abnormal_operation"}
SEVERITIES = {"low", "medium", "high"}

pytestmark = pytest.mark.data


def needs(*files: Path):
    missing = [str(p.relative_to(_REPO)) if p.is_relative_to(_REPO) else str(p) for p in files if not p.exists()]
    return pytest.mark.skipif(bool(missing), reason="needs DVC data (Phase 1 pipeline outputs not pulled; "
                              f"run `dvc pull dvc.yaml`): missing {missing}")


def _metrics(model: str) -> dict:
    return json.loads((REPORTS / model / "metrics.json").read_text())


def _batches(file: Path, columns: list[str], size: int = 2_000_000):
    for b in pq.ParquetFile(file).iter_batches(batch_size=size, columns=columns):
        yield b.to_pandas()


# =============================================================================== M1
EFF = OUTPUTS / "efficiency" / "efficiency.parquet"
PEERS = MODELS / "efficiency" / "peer_distributions.parquet"


@needs(EFF, PEERS)
def test_real_m1_loads_and_ranges():
    eff, peers = pd.read_parquet(EFF), pd.read_parquet(PEERS)
    ind = eff["efficiency_band"] == "indicative"  # solar generation per m2: listed, never ranked against peers
    assert set(eff.loc[ind, "meter_type"]) <= {"solar"} and eff.loc[ind, "efficiency_percentile"].isna().all()
    eff = eff[~ind]
    # no valid readings (dead all of 2016 or intensity 0): "check_data", no percentile, not a peer
    nv = eff["check_data_reason"] == "no_valid_readings"
    x = eff[nv]
    assert (x["efficiency_band"] == "check_data").all() and x["efficiency_percentile"].isna().all() and x["peer_group"].isna().all()
    assert (x["dead_all_reference_year"] | (x["intensity_per_sqm_yr"] == 0)).all()
    assert set(eff.loc[eff["efficiency_band"] == "check_data", "check_data_reason"]) <= {"too_high", "no_valid_readings"}
    assessed_all = eff["meter_type"].value_counts().to_dict()
    eff = eff[~nv]
    sizes = eff.groupby(["meter_type", "peer_group"]).size().rename("ranked").reset_index()
    assert (sizes.merge(peers, on=["meter_type", "peer_group"])[["ranked", "n"]].diff(axis=1)["n"] == 0).all(), \
        "peer group sizes count only ranked rows"
    assert not peers.duplicated(["meter_type", "peer_group"]).any()
    j = eff.merge(peers, on=["meter_type", "peer_group"], how="left", validate="many_to_one")
    assert j["n"].notna().all() and (j["n"] == j["peer_n"]).all()
    assert not eff.duplicated(["building_id", "meter_type"]).any(), "one row per building-meter"
    assert eff["efficiency_percentile"].between(0, 100).all()
    assert set(eff["efficiency_band"]) <= BANDS
    assert eff["confidence"].between(0, 1).all()
    assessed = {m: v["assessed"] for m, v in _metrics("efficiency")["meters"].items() if not v.get("indicative_only")}
    assert assessed_all == assessed


# =============================================================================== M2
@pytest.mark.parametrize("h", [1, 24])
def test_real_m2_loads_and_ranges(h):
    mfile, pfile = MODELS / "prediction" / f"xgb_h{h}.json", OUTPUTS / "prediction" / f"predictions_h{h}.parquet"
    missing = [p for p in (mfile, pfile) if not p.exists()]
    if missing:
        pytest.skip("needs DVC data (Phase 1 pipeline outputs not pulled; run `dvc pull dvc.yaml`): "
                    f"missing {[str(p.relative_to(_REPO)) for p in missing]}")
    hm = _metrics("prediction")["horizons"][str(h)]
    booster = xgb.Booster()
    booster.load_model(str(mfile))
    assert booster.num_features() == len(hm["feature_names"])
    pred = booster.predict(xgb.DMatrix(np.ones((3, len(hm["feature_names"])), dtype=np.float32), feature_names=hm["feature_names"]))
    assert np.isfinite(pred).all()

    n = {"test": 0, "validation": 0, "train_crossfit": 0}
    lo = {k: pd.Timestamp.max for k in n}
    hi = {k: pd.Timestamp.min for k in n}
    for b in _batches(pfile, ["timestamp", "split", "xgboost"]):
        x = b["xgboost"].to_numpy()
        assert np.isfinite(x).all() and (x >= 0).all()
        for s, g in b.groupby("split", observed=True):
            n[str(s)] += len(g)
            lo[str(s)], hi[str(s)] = min(lo[str(s)], g["timestamp"].min()), max(hi[str(s)], g["timestamp"].max())
    assert n["test"] == hm["splits"]["test"]["xgboost"]["rows"], "one prediction per eligible test row"
    assert n["validation"] == hm["splits"]["validation"]["xgboost"]["rows"]
    assert lo["test"] >= pd.Timestamp("2017-07-01")
    assert lo["validation"] >= SP["validation"].start and hi["validation"] < SP["test"].start
    if h == 1:
        assert n["train_crossfit"] > 0 and hi["train_crossfit"] < SP["validation"].start


# =============================================================================== M3
INDEX = MODELS / "anomaly" / "detectors" / "index.json"
SCORES = OUTPUTS / "anomaly" / "anomaly_scores.parquet"
EPISODES = OUTPUTS / "anomaly" / "episodes.parquet"


@needs(INDEX, SCORES, EPISODES)
def test_real_m3_loads_and_ranges():
    m = _metrics("anomaly")
    idx = json.loads(INDEX.read_text())
    assert idx["features"] == FEATURES and len(idx["buildings"]) == m["detectors"]
    for bid in (idx["buildings"][0], idx["buildings"][-1]):
        det = m3.load_detector(MODELS / "anomaly", bid)
        assert isinstance(det, BuildingDetector) and det.building_id == bid
        s = det.pipeline.decision_function(np.zeros((5, len(FEATURES))))
        assert np.isfinite(s).all()

    flags = ["flag_iforest", "flag_zscore", "is_anomaly", "flag_zscore_raw", "flag_time_of_week"]
    flagged, hours = 0, 0
    for b in _batches(SCORES, flags + ["split"]):
        for c in flags:
            assert b[c].dtype == bool, f"{c} is {b[c].dtype}, expected bool"
        t = b[b["split"] == "test"]
        flagged, hours = flagged + int(t["is_anomaly"].sum()), hours + len(t)
    rate = flagged / hours
    assert 0 < rate < 0.2, f"M3 test flag rate {rate} must be strictly between 0 and 0.2"
    assert rate == pytest.approx(m["real_data"]["test"]["flag_rate"], rel=1e-9)

    eps = pd.read_parquet(EPISODES, columns=["type", "severity", "split"])
    assert eps["type"].notna().all() and set(eps["type"]) <= EPISODE_TYPES
    assert eps["severity"].notna().all() and set(eps["severity"]) <= SEVERITIES
    assert int((eps["split"] == "test").sum()) == m["real_data"]["test"]["episodes"]


# =============================================================================== M4
PERF = OUTPUTS / "performance" / "performance.parquet"
RF = MODELS / "performance" / "rf_drivers.joblib"


@needs(PERF, RF)
def test_real_m4_loads_and_ranges():
    b = joblib.load(RF)
    assert b["features"] == _metrics("performance")["random_forest_drivers"]["features"]
    assert np.isfinite(b["model"].predict(pd.DataFrame(np.zeros((2, len(b["features"]))), columns=b["features"]))).all()

    perf = pd.read_parquet(PERF)
    assert not perf.duplicated(["building_id", "meter_type"]).any()
    assert set(perf["model_form"]) <= FORMS
    # a card can lack a test CV(RMSE) (fit_stats returns NaN for < 10 test days or a non-positive mean);
    # every value that exists must be finite and >= 0
    cv = perf["test_cvrmse"].dropna().to_numpy(dtype=float)
    assert len(cv) > 0 and np.isfinite(cv).all() and (cv >= 0).all()
    cards = {k: v["cards"] for k, v in _metrics("performance")["changepoint"].items()}
    assert perf["meter_type"].value_counts().to_dict() == cards
