"""Model-level tests for M1-M4 on the fixed synthetic sample (tests/conftest.py, built once per session).

For each model: (1) LOADS - the saved artifacts load AND reproduce the outputs the pipeline stored;
(2) SHAPE & RANGE of its outputs; (3) BEATS ITS BASELINE on this sample, with both values read from the
fixture's own metrics.json. No DVC data, no W&B, no src/ changes: runs in CI.

Every measured value is written with `record_property`, so it lands in the JUnit XML (`--junitxml`) and two
runs can be compared for determinism.
"""
from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
import pytest
import xgboost as xgb

from src.green_building.config import splits
from src.green_building.features import timeseries as fts
from src.green_building.models.anomaly import train as m3
from src.green_building.models.anomaly.detector import BuildingDetector, FEATURES, postprocess, score
from src.green_building.models.performance import analysis as m4
from src.green_building.models.prediction import train as m2

BANDS = {"efficient", "typical", "inefficient", "uncertain"}
FORMS = {"1P", "3PH", "3PC", "5P"}
EPISODE_TYPES = {"spike", "drop", "level_shift", "elevated_baseload", "weekend_operation", "abnormal_operation"}
SEVERITIES = {"low", "medium", "high"}


def _metrics(p, model: str) -> dict:
    return json.loads((p["root"] / f"reports/phase1/{model}/metrics.json").read_text())


@pytest.fixture(scope="module")
def sp(pipeline):
    return splits(pipeline["cfg"])


def test_fixture_build_time(pipeline, record_property):
    record_property("fixture_build_seconds", pipeline["build_seconds"])
    assert pipeline["build_seconds"] > 0


# =============================================================================== M1 efficiency
@pytest.fixture(scope="module")
def eff(pipeline):
    return pd.read_parquet(pipeline["root"] / "data/outputs/efficiency/efficiency.parquet")


def test_m1_loads(pipeline, eff):
    """artifacts/models/phase1/efficiency/peer_distributions.parquet loads and every scored row's peer group
    (size, median) is the one stored in the artifact."""
    peers = pd.read_parquet(pipeline["root"] / "artifacts/models/phase1/efficiency/peer_distributions.parquet")
    assert {"meter_type", "peer_group", "n", "median_intensity", "p33", "p67"} <= set(peers.columns)
    assert len(peers) > 0 and not peers.duplicated(["meter_type", "peer_group"]).any()
    j = eff.merge(peers, on=["meter_type", "peer_group"], how="left", validate="many_to_one")
    assert j["n"].notna().all(), "every efficiency row must have its peer group in the artifact"
    assert (j["n"] == j["peer_n"]).all()
    np.testing.assert_allclose(j["median_intensity"], j["peer_median_intensity"], rtol=0, atol=0)


def test_m1_shape_and_range(eff):
    assert len(eff) > 0
    assert not eff.duplicated(["building_id", "meter_type"]).any(), "one row per building-meter"
    assert eff["efficiency_percentile"].between(0, 100).all()
    assert set(eff["efficiency_band"]) <= BANDS
    assert eff["confidence"].between(0, 1).all()


def test_m1_beats_baseline(pipeline, record_property):
    """Baseline for M1 = a fixed bar: 2016-vs-2017 Spearman rank stability of the peer percentile > 0.8."""
    rho = _metrics(pipeline, "efficiency")["meters"]["electricity"]["stability_spearman_2016_vs_2017"]
    record_property("M1_electricity_stability_spearman", rho)
    assert rho > 0.8, f"M1 electricity 2016-vs-2017 Spearman {rho} must be > 0.8"


# =============================================================================== M2 prediction
@pytest.fixture(scope="module")
def m2_inputs(pipeline):
    unified = pipeline["root"] / "data/processed/unified"
    return m2._load_inputs(unified)


def _design(m2_inputs, h):
    y_wide, weather, static = m2_inputs
    return m2.build_design(h, y_wide, weather, static)


@pytest.mark.parametrize("h", [1, 24])
def test_m2_loads(pipeline, m2_inputs, sp, h):
    """xgb_h{h}.json loads into xgboost.Booster with the training feature schema, and re-predicting the stored
    test rows from the saved model reproduces the stored predictions."""
    mpath = pipeline["root"] / f"artifacts/models/phase1/prediction/xgb_h{h}.json"
    booster = xgb.Booster()
    booster.load_model(str(mpath))
    names = _metrics(pipeline, "prediction")["horizons"][str(h)]["feature_names"]
    assert booster.num_features() == len(names)
    assert booster.feature_names is None or list(booster.feature_names) == names

    model = xgb.XGBRegressor()
    model.load_model(mpath)
    d = _design(m2_inputs, h)
    preds = pd.read_parquet(pipeline["root"] / f"data/outputs/prediction/predictions_h{h}.parquet")
    test = preds[preds["split"] == "test"]
    ti = d.index.get_indexer(test["timestamp"])
    bi = pd.Index(d.buildings).get_indexer(test["building_id"].astype(str))
    assert (ti >= 0).all() and (bi >= 0).all()
    again = m2.predict_kwh(model, d, ti, bi).astype("float32")
    np.testing.assert_array_equal(again, test["xgboost"].to_numpy())


@pytest.mark.parametrize("h", [1, 24])
def test_m2_shape_and_range(pipeline, m2_inputs, sp, h):
    preds = pd.read_parquet(pipeline["root"] / f"data/outputs/prediction/predictions_h{h}.parquet")
    assert np.isfinite(preds["xgboost"]).all() and (preds["xgboost"] >= 0).all()
    test, val = preds[preds["split"] == "test"], preds[preds["split"] == "validation"]
    assert test["timestamp"].min() >= pd.Timestamp("2017-07-01")
    assert val["timestamp"].min() >= sp["validation"].start and val["timestamp"].max() < sp["test"].start
    if h == 1:   # cross-fitted rows feed Model 3; they must be 2016 only
        cf = preds[preds["split"] == "train_crossfit"]
        assert len(cf) > 0 and cf["timestamp"].max() < sp["validation"].start
    # one prediction per eligible row: the stored test rows are exactly the eligible (building, hour) cells
    d = _design(m2_inputs, h)
    ok_te = m2.eligible(d, sp["test"].mask(pd.Series(d.index)).to_numpy())
    ti, bi = np.nonzero(ok_te)
    expected = pd.MultiIndex.from_arrays([np.array(d.buildings)[bi], d.index[ti]])
    got = pd.MultiIndex.from_arrays([test["building_id"].astype(str).to_numpy(), test["timestamp"]])
    assert not got.duplicated().any(), "one prediction per eligible row"
    assert len(got) == len(expected) and got.sort_values().equals(expected.sort_values())


@pytest.mark.parametrize("h", [1, 24])
def test_m2_no_test_timestamps_in_fitting(pipeline, m2_inputs, sp, h, record_property):
    """Rebuild the training and early-stopping samples with the pipeline's own functions and seed, refit, and
    show the refit equals the saved model (so these ARE the samples used). Then: every training target is in
    2016 (train split) and every early-stopping target is before the test split."""
    cfg = pipeline["cfg"]
    pc = cfg["prediction"]
    d = _design(m2_inputs, h)
    ts = pd.Series(d.index)
    m_train, m_val = (sp[s].mask(ts).to_numpy() for s in ("train", "validation"))
    rng = np.random.default_rng(pc["seed"] + h)
    tr = m2.stratified_sample(m2.eligible(d, m_train), pc["rows_per_building"], rng)
    va = m2.stratified_sample(m2.eligible(d, m_val), max(200, pc["rows_per_building"] // 5), rng)

    refit = m2.fit_xgb(d, tr, va, pc["xgb"], pc["seed"])
    saved = xgb.XGBRegressor()
    saved.load_model(pipeline["root"] / f"artifacts/models/phase1/prediction/xgb_h{h}.json")
    probe = (np.arange(0, len(d.index), 97), np.arange(0, len(d.index), 97) % len(d.buildings))
    np.testing.assert_array_equal(refit.predict(d.rows(*probe)), saved.predict(d.rows(*probe)))

    train_ts, val_ts = d.index[tr[0]], d.index[va[0]]
    record_property(f"M2_h{h}_train_rows", int(len(tr[0])))
    record_property(f"M2_h{h}_max_train_target_ts", str(train_ts.max()))
    record_property(f"M2_h{h}_max_early_stopping_target_ts", str(val_ts.max()))
    assert train_ts.max() < sp["validation"].start, "a training target lies outside 2016"
    assert val_ts.max() < sp["test"].start, "an early-stopping target lies in the test split"
    # features of row t use values up to t-h only, so they are earlier still than the targets checked above


@pytest.mark.parametrize("h", ["1", "24"])
def test_m2_beats_persistence(pipeline, h, record_property):
    t = _metrics(pipeline, "prediction")["horizons"][h]["splits"]["test"]
    mae, base = t["xgboost"]["mae"], t["persistence"]["mae"]
    record_property(f"M2_h{h}_test_mae", mae)
    record_property(f"M2_h{h}_persistence_mae", base)
    assert mae < base, f"M2 h{h} test MAE {mae} must be < persistence {base}"


# =============================================================================== M3 anomaly
@pytest.fixture(scope="module")
def m3_index(pipeline):
    return json.loads((pipeline["root"] / "artifacts/models/phase1/anomaly/detectors/index.json").read_text())


@pytest.fixture(scope="module")
def anomaly_scores(pipeline):
    return pd.read_parquet(pipeline["root"] / "data/outputs/anomaly/anomaly_scores.parquet")


def test_m3_loads(pipeline, m3_index, anomaly_scores):
    """detectors/index.json lists the detectors; each one loads and re-scoring the stored 2017 rows with it
    reproduces the stored scores and flags."""
    model_dir = pipeline["root"] / "artifacts/models/phase1/anomaly"
    assert m3_index["features"] == FEATURES
    assert len(m3_index["buildings"]) == _metrics(pipeline, "anomaly")["detectors"] > 0
    preds = pd.read_parquet(pipeline["root"] / "data/outputs/prediction/predictions_h1.parquet",
                            columns=["building_id", "timestamp", "split", "actual", "xgboost"])
    evalrows = preds[preds["split"].isin(["validation", "test"])]
    rule = json.loads((model_dir / "transition_hours.json").read_text())  # the published post-processing rule
    assert isinstance(rule["applied"], bool) and set(rule["hours"]) == set(m3_index["buildings"])
    for bid in m3_index["buildings"]:
        det = m3.load_detector(model_dir, bid)
        assert isinstance(det, BuildingDetector) and det.building_id == bid
        again = score(det, evalrows[evalrows["building_id"] == bid], pipeline["cfg"])
        again = postprocess(again, rule, pipeline["cfg"]["anomaly"]["episode_gap_hours"]).reset_index(drop=True)
        stored = anomaly_scores[anomaly_scores["building_id"] == bid].sort_values("timestamp").reset_index(drop=True)
        assert len(again) == len(stored) > 0
        np.testing.assert_array_equal(again["timestamp"].to_numpy(), stored["timestamp"].to_numpy())
        # stored at the parquet's dtype (float32); compare exactly at that precision
        np.testing.assert_array_equal(again["anomaly_score"].to_numpy().astype(stored["anomaly_score"].dtype),
                                      stored["anomaly_score"].to_numpy())
        np.testing.assert_array_equal(again["is_anomaly"].to_numpy(), stored["is_anomaly"].to_numpy())


def test_m3_shape_and_range(pipeline, anomaly_scores, record_property):
    for c in ("flag_iforest", "flag_zscore", "is_anomaly", "flag_zscore_raw", "flag_time_of_week"):
        assert anomaly_scores[c].dtype == bool, f"{c} is {anomaly_scores[c].dtype}, expected bool"
    test = anomaly_scores[anomaly_scores["split"] == "test"]
    rate = float(test["is_anomaly"].mean())
    record_property("M3_test_flag_rate", rate)
    assert 0 < rate < 0.2, f"M3 test flag rate {rate} must be strictly between 0 and 0.2"
    assert rate == pytest.approx(_metrics(pipeline, "anomaly")["real_data"]["test"]["flag_rate"], rel=1e-12)
    eps = pd.read_parquet(pipeline["root"] / "data/outputs/anomaly/episodes.parquet")
    assert len(eps) > 0
    assert eps["type"].notna().all() and set(eps["type"]) <= EPISODE_TYPES
    assert eps["severity"].notna().all() and set(eps["severity"]) <= SEVERITIES


def test_m3_beats_time_of_week_baseline(pipeline, record_property):
    """Injected-anomaly hour-level F1 of Model 3 vs the time-of-week median/MAD rule (models/anomaly/train.py)."""
    hl = _metrics(pipeline, "anomaly")["injection"]["hour_level"]
    f1, base = hl["iforest_residual (Model 3)"]["f1"], hl["time_of_week (baseline)"]["f1"]
    record_property("M3_injection_hour_f1", f1)
    record_property("M3_time_of_week_baseline_f1", base)
    assert f1 > base, f"M3 injected-anomaly hour F1 {f1} must be > time-of-week (MAD) baseline F1 {base}"


# =============================================================================== M4 performance
@pytest.fixture(scope="module")
def perf(pipeline):
    return pd.read_parquet(pipeline["root"] / "data/outputs/performance/performance.parquet")


def _card_fit(c: pd.Series) -> dict:
    th = None if pd.isna(c["heating_balance_c"]) else float(c["heating_balance_c"])
    tc = None if pd.isna(c["cooling_balance_c"]) else float(c["cooling_balance_c"])
    beta = [c["baseload_daily"], c["weekend_offset_daily"]]
    beta += [c["heating_slope_per_c_day"]] if th is not None else []
    beta += [c["cooling_slope_per_c_day"]] if tc is not None else []
    return {"th": th, "tc": tc, "beta": np.array(beta, dtype=float)}


def test_m4_loads(pipeline, perf, sp, record_property):
    """rf_drivers.joblib loads and reproduces its stored test MAE; every stored change-point card, re-evaluated
    on the daily table, reproduces its stored test CV(RMSE)."""
    root = pipeline["root"]
    b = joblib.load(root / "artifacts/models/phase1/performance/rf_drivers.joblib")
    assert {"model", "features", "target"} <= set(b)
    rf_metrics = _metrics(pipeline, "performance")["random_forest_drivers"]
    assert b["features"] == rf_metrics["features"]
    assert b["model"].n_features_in_ == len(b["features"])

    daily = pd.read_parquet(root / "data/processed/unified/building_daily.parquet")
    buildings = pd.read_parquet(root / "data/processed/unified/buildings.parquet")
    d = daily[daily["electricity_total"].notna() & daily["temp_mean_c"].notna() & (daily["electricity_total"] > 0)].copy()
    d["weekend"] = (d["date"].dt.dayofweek >= 5).astype(float)
    d["target"] = np.log10(d["electricity_total"] / d["sqm"])
    d = d[np.isfinite(d["target"])]
    d = d.join(fts.building_static(buildings, sorted(d["building_id"].unique())), on="building_id")
    d["day_of_week"], d["month"] = d["date"].dt.dayofweek, d["date"].dt.month
    doy = d["date"].dt.dayofyear
    d["doy_sin"], d["doy_cos"] = np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)
    t = d[(d["date"] >= sp["test"].start) & (d["date"] < sp["test"].end)]
    pred = b["model"].predict(t[b["features"]])
    assert np.isfinite(pred).all()
    assert float(np.mean(np.abs(pred - t["target"].to_numpy()))) == pytest.approx(rf_metrics["test"]["rf"]["mae_log10"], rel=1e-9)

    daily["weekend"] = (daily["date"].dt.dayofweek >= 5).astype(float)
    checked = 0
    for _, c in perf.iterrows():
        col = f"{c['meter_type']}_total"
        g = daily[(daily["building_id"] == c["building_id"]) & daily[col].notna() & daily["temp_mean_c"].notna()]
        g = g[(g["date"] >= sp["test"].start) & (g["date"] < sp["test"].end)]
        s = m4.fit_stats(g[col].to_numpy(), m4.predict_cp(_card_fit(c), g["temp_mean_c"].to_numpy(), g["weekend"].to_numpy()), 0)
        assert s["cvrmse"] == pytest.approx(c["test_cvrmse"], rel=1e-9), (c["building_id"], c["meter_type"])
        checked += 1
    record_property("M4_cards_reproduced", checked)
    assert checked == len(perf) > 0


def test_m4_shape_and_range(perf):
    assert len(perf) > 0 and not perf.duplicated(["building_id", "meter_type"]).any()
    assert set(perf["model_form"]) <= FORMS
    cv = perf["test_cvrmse"].to_numpy(dtype=float)
    assert np.isfinite(cv).all() and (cv >= 0).all()


def test_m4_beats_1p_baseline(pipeline, record_property):
    e = _metrics(pipeline, "performance")["changepoint"]["electricity"]
    cv, base = e["median_test_cvrmse"], e["median_test_baseline_cvrmse"]
    record_property("M4_electricity_median_test_cvrmse", cv)
    record_property("M4_electricity_median_test_1P_cvrmse", base)
    assert cv < base, f"M4 electricity median test CV(RMSE) {cv} must be < 1P baseline {base}"
