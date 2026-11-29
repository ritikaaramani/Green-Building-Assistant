"""Train a new version of the electricity Model 2 (gba-prediction) into the Phase 3 folders, one horizon per process.

    python scripts/train_m2_version.py train --label v1 --horizon 24      # then --horizon 1
    python scripts/train_m2_version.py finalize --label v1                # gate layout + candidate record
    python scripts/train_m2_version.py train --label v2 --horizon 24 --scenario new_equipment --cutoff 2017-10-30

`train`: the "full" all-meters feature set of the per-meter models (models/prediction/train_meters.py:
`load_inputs(..., "full")` + `build_design_x`) on ALL electricity buildings, with exactly train.py's recipe otherwise
(split from configs/phase1.yaml, `stratified_sample` with the same per-horizon seed, `fit_xgb` with the same XGBoost
settings and early stopping on 2017 H1). Nothing of Phase 1 is read for writing: outputs go to
artifacts/models/phase3/prediction/<label>/ and reports/phase3/versions/<label>/. On the test split it scores, on the
same rows: the new version, v0 (the published artifacts/models/phase1/prediction model, rebuilt from the same design's
train.py feature columns) and persistence; v0's recomputed forecasts are compared with the stored ones in
data/outputs/prediction (max absolute difference). No cross-fit: that exists for Model 3 only.

`train --scenario S --cutoff D` (v2): v0's base features, recipe, hyperparameters and seed; only the training data
changes: the train split + the drifted weeks [drift start, D) of data/monitoring/scenarios/S (real history before
2017-07-01 + the scenario's 2017 H2, docs/DRIFT.md §8). Early stopping on 2017 H1 as v0. [D, end of 2017) of the
drifted copy is held out (never in training or validation); v0, v1, this version and persistence are scored there on
identical rows, separately for the scenario's drifted buildings and all others. The model file has v0's format and
feature names, so /api/v1 can serve it like v0.

`train --recent UNTIL` (the live tab's Full retrain, scripts/full_retrain.py): v0's base features, recipe,
hyperparameters and seed on REAL data only; training rows = the train split (2016) + [2017-01-01, UNTIL), early stopping
on [UNTIL, 2017-07-01) (the rest of 2017 H1); the Phase 1 test split (2017 H2) is untouched and v0, this version and
persistence are scored on it on identical rows, so promote.py's gates and champion-vs-challenger apply unchanged.

`finalize`: writes reports/phase3/versions/<label>/phase1/prediction/metrics.json in train.py's format plus byte copies
of the other metrics files configs/quality_gates.yaml reads, so `promote.py --metrics-root reports/phase3/versions/<label>`
evaluates the unchanged gates on this version; runs those gates; registers the version in the committed history
(reports/phase3/model_versions.json, never the dry-run demo copy) as a candidate. Registration is local (nothing is
logged to W&B), so the record and its `register` event have dry_run false and wandb_version null ("W&B access pending").
"""
from __future__ import annotations

import argparse
import gc
import json
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.green_building import versioning as V  # noqa: E402
from src.green_building.config import load_config, path, splits  # noqa: E402
from src.green_building.models.prediction import train as m2  # noqa: E402
from src.green_building.models.prediction import train_meters as tm  # noqa: E402

MODEL = "gba-prediction"
INPUTS = {"unified.meter_readings": "data/processed/unified/meter_readings",
          "unified.weather_hourly": "data/processed/unified/weather_hourly.parquet",
          "unified.buildings": "data/processed/unified/buildings.parquet"}


def dirs(label: str) -> tuple[Path, Path]:
    return ROOT / "artifacts" / "models" / "phase3" / "prediction" / label, ROOT / "reports" / "phase3" / "versions" / label


def _write(p: Path, obj) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(obj, indent=2, default=str) + "\n")


def _peak_rss_gb() -> Optional[float]:
    """Peak memory of this process (GB); None on Windows, which has no `resource` module."""
    try:
        import resource
    except ImportError:
        return None
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss   # bytes on macOS, KiB on Linux
    return round(r / (1024 ** 3 if sys.platform == "darwin" else 1024 ** 2), 2)


def _summ(f: pd.DataFrame, col: str) -> dict:
    pb = m2.per_building(f.rename(columns={col: "_m"}), ["_m"])
    return {**m2.metrics(f["actual"].to_numpy(), f[col].to_numpy()),
            "median_nmae": float(pb["_m_nmae"].median()), "mean_nmae": float(pb["_m_nmae"].mean()),
            "median_cvrmse": float(pb["_m_cvrmse"].median()),
            "median_nmbe_pct": m2.median_nmbe_pct(pb["_m_nmbe_pct"]), "buildings": int(len(pb))}


def train(label: str, h: int, feature_set: str = "full") -> dict:
    cfg = load_config()
    pc = cfg["prediction"]
    unified = path("unified", cfg)
    model_dir, rep_dir = dirs(label)
    model_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    log = lambda msg: print(f"[{label} h={h} {time.time() - t0:6.0f}s rss_max={_peak_rss_gb()}GB] {msg}", flush=True)  # noqa: E731
    rng = np.random.default_rng(pc["seed"] + h)                       # train.py's per-horizon stream
    y_wide, weather, static, others, sites = tm.load_inputs(unified, "electricity", feature_set, cfg)  # all buildings
    log(f"inputs loaded: {y_wide.shape[1]} buildings, other meters {sorted(others or {})}")
    d = tm.build_design_x(h, "electricity", feature_set, y_wide, weather, static, others)
    del y_wide, weather, others
    gc.collect()
    log(f"design built: {len(d.feature_names)} features")
    sp = splits(cfg)
    ts = d.index
    m_train, m_val, m_test = (sp[s].mask(pd.Series(ts)).to_numpy() for s in ("train", "validation", "test"))
    ok_tr, ok_va, ok_te = m2.eligible(d, m_train), m2.eligible(d, m_val), m2.eligible(d, m_test)
    tr = m2.stratified_sample(ok_tr, pc["rows_per_building"], rng)
    va = m2.stratified_sample(ok_va, max(200, pc["rows_per_building"] // 5), rng)
    del ok_tr
    model = m2.fit_xgb(d, tr, va, pc["xgb"], pc["seed"])
    model.save_model(model_dir / f"xgb_h{h}.json")
    with open(model_dir / f"features_h{h}.json", "w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(d.feature_names))
    log(f"model fitted, best_iteration {model.best_iteration}")
    dummy_value = float(np.mean(d.y[tr]))
    res = {"label": label, "model": MODEL, "meter": "electricity", "horizon": h, "feature_set": feature_set,
           "recipe": "train.py (split, stratified_sample, fit_xgb, configs/phase1.yaml prediction) + train_meters.build_design_x",
           "train_sample_rows": int(len(tr[0])), "train_buildings": int(len(np.unique(tr[1]))),
           "best_iteration": int(model.best_iteration), "target_clip_ratio": model.target_clip_,
           "features": d.feature_names, "n_features": len(d.feature_names), "splits": {}}
    # v0 on the same design: train.py's columns (the base wide arrays + log_scale + calendar + the six static), in the
    # order of the published v0 feature names (reports/phase1/prediction/metrics.json)
    v0_names =json.loads((path("reports", cfg) / "prediction" / "metrics.json").read_text())["horizons"][str(h)]["feature_names"]
    base_keys = [k for k in v0_names if k not in ("log_scale", *m2.CALENDAR, *m2.STATIC)]
    d0 = m2.Design(h, d.index, d.buildings, d.y, d.scale, {k: d.wide[k] for k in base_keys}, d.cal, d.static)
    if d0.feature_names != v0_names:
        raise RuntimeError("rebuilt v0 feature columns differ from the published v0 feature names")
    from xgboost import XGBRegressor
    v0 = XGBRegressor()
    v0.load_model(path("models", cfg) / "prediction" / f"xgb_h{h}.json")
    for name, ok in (("validation", ok_va), ("test", ok_te)):
        ti, bi = np.nonzero(ok)
        f = m2._frame(d, model, ti, bi, name, dummy_value)
        split_res = {m: m2.metrics(f["actual"].to_numpy(), f[m].to_numpy()) for m in ["xgboost", "persistence", "seasonal_naive", "dummy"]}
        pb = m2.per_building(f, ["xgboost", "persistence", "seasonal_naive"])
        split_res.update(buildings=int(f["building_id"].nunique()), per_building={
            "median_cvrmse": {c: float(pb[f"{c}_cvrmse"].median()) for c in ["xgboost", "persistence", "seasonal_naive"]},
            "median_nmae": {c: float(pb[f"{c}_nmae"].median()) for c in ["xgboost", "persistence", "seasonal_naive"]},
            "median_nmbe_pct": {c: m2.median_nmbe_pct(pb[f"{c}_nmbe_pct"]) for c in ["xgboost", "persistence", "seasonal_naive"]},
            "share_buildings_xgb_beats_persistence_mae": float((pb["xgboost_mae"] < pb["persistence_mae"]).mean()),
            "share_buildings_xgb_beats_seasonal_mae": float((pb["xgboost_mae"] < pb["seasonal_naive_mae"]).mean())})
        if name == "test":
            f["v0"] = m2.predict_kwh(v0, d0, ti, bi).astype("float32")
            split_res["comparison_same_rows"] = {label: _summ(f, "xgboost"), "v0": _summ(f, "v0"),
                                                 "persistence": _summ(f, "persistence")}
            stored = pd.read_parquet(path("outputs", cfg) / "prediction" / f"predictions_h{h}.parquet",
                                     columns=["building_id", "timestamp", "split", "xgboost"], filters=[("split", "==", "test")])
            stored["building_id"] = stored["building_id"].astype(str)
            j = f[["building_id", "timestamp", "v0"]].assign(building_id=f["building_id"].astype(str)).merge(
                stored[["building_id", "timestamp", "xgboost"]], on=["building_id", "timestamp"], how="outer", indicator=True)
            both = j["_merge"] == "both"
            split_res["v0_recomputed_vs_stored"] = {
                "rows_compared": int(both.sum()), "rows_only_recomputed": int((j["_merge"] == "left_only").sum()),
                "rows_only_stored": int((j["_merge"] == "right_only").sum()),
                "max_abs_diff_kwh": float((j.loc[both, "v0"] - j.loc[both, "xgboost"]).abs().max())}
            del stored, j
        res["splits"][name] = split_res
        log(f"{name} scored: {len(ti):,} rows")
        del f, pb
        gc.collect()
    imp = pd.Series(model.feature_importances_, index=d.feature_names).sort_values(ascending=False)
    res["top_features"] = imp.head(10).round(4).to_dict()
    res["test_set"] = {"split": "test", "date_range": list(cfg["splits"]["test"]), "rows": res["splits"]["test"]["xgboost"]["rows"],
                       "buildings": res["splits"]["test"]["buildings"],
                       "description": "Phase 1 test split, eligible rows (train.eligible) of the same design; v0, this version "
                                      "and persistence scored on identical rows"}
    res.update(seconds=round(time.time() - t0, 1), peak_rss_gb=_peak_rss_gb(), git_sha=V.git_sha(),
               generated=datetime.now(timezone.utc).isoformat(timespec="seconds"))
    _write(rep_dir / f"m2_electricity_h{h}.json", res)
    log(f"done: {rep_dir / f'm2_electricity_h{h}.json'}")
    return res


SCENARIOS = ROOT / "data" / "monitoring" / "scenarios"


def apply_scenario(y_wide: pd.DataFrame, others: dict[str, pd.DataFrame], scenario: str, unified: Path) -> dict:
    """Replace the 2017 H2 block of every meter frame (T x B, in place) with the drift scenario's copy
    (docs/DRIFT.md §8: real history before 2017-07-01 + the scenario's H2). Refuses a scenario that changes the
    weather (only heatwave does), because the weather frames are not rebuilt here. Returns what changed."""
    sc = SCENARIOS / scenario
    man = json.loads((sc / "manifest.json").read_text(encoding="utf-8"))
    w_real = pd.read_parquet(unified / "weather_hourly.parquet")
    w_sc = pd.read_parquet(sc / "weather_hourly.parquet")
    lo = w_sc["timestamp"].min()
    w_real = w_real[w_real["timestamp"] >= lo]
    key = ["site_id", "timestamp"]
    if not w_real.sort_values(key).reset_index(drop=True).equals(w_sc[w_real.columns].sort_values(key).reset_index(drop=True)):
        raise ValueError(f"scenario {scenario!r} changes the weather; not supported by this script")
    r = pd.read_parquet(sc / "meter_readings.parquet")
    r["meter_type"] = r["meter_type"].astype(str)
    out = {"scenario": scenario, "h2_from": str(lo), "changed_cells": {}, "drift_start": man["start"],
           "factor": man.get("factor"), "affected": man["affected"]}
    for meter, frame in {"electricity": y_wide, **others}.items():
        p = r[r["meter_type"] == meter].pivot(index="timestamp", columns="building_id", values="value")
        rows = frame.index >= lo
        new = p.reindex(index=frame.index[rows], columns=frame.columns).to_numpy(dtype="float32")
        old = frame.to_numpy()[rows]
        diff = ~((old == new) | (np.isnan(old) & np.isnan(new)))
        out["changed_cells"][meter] = {"cells": int(diff.sum()), "buildings": int(diff.any(axis=0).sum()),
                                       "first": str(frame.index[rows][diff.any(axis=1)].min()) if diff.any() else None}
        frame.iloc[np.flatnonzero(rows), :] = new
    return out


def _h(ts: pd.DatetimeIndex, lo: str | None, hi: str | None) -> np.ndarray:
    m = np.ones(len(ts), bool)
    if lo:
        m &= ts >= pd.Timestamp(lo)
    if hi:
        m &= ts < pd.Timestamp(hi)
    return m


def train_scenario(label: str, h: int, scenario: str, cutoff: str) -> dict:
    """v0's base features, recipe, hyperparameters and seed; only the training data changes: 2016 + the scenario's
    drifted weeks before `cutoff`. Early stopping on 2017 H1 as v0. Held out: [cutoff, end of 2017 H2) of the drifted
    copy, never seen in training or validation; v0, v1 (full features, if present), this version and persistence are
    scored there on identical rows, for the drifted buildings and for all others."""
    cfg = load_config()
    pc = cfg["prediction"]
    unified = path("unified", cfg)
    model_dir, rep_dir = dirs(label)
    model_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    log = lambda msg: print(f"[{label} h={h} {time.time() - t0:6.0f}s rss_max={_peak_rss_gb()}GB] {msg}", flush=True)  # noqa: E731
    rng = np.random.default_rng(pc["seed"] + h)                       # train.py's per-horizon stream
    y_wide, weather, static, others, sites = tm.load_inputs(unified, "electricity", "full", cfg)   # full: v1 is scored too
    sc = apply_scenario(y_wide, others, scenario, unified)
    log(f"inputs loaded + scenario {scenario} applied: {json.dumps(sc['changed_cells'])}")
    drift_start, test_end = sc["drift_start"], cfg["splits"]["test"][1]
    if not (pd.Timestamp(drift_start) < pd.Timestamp(cutoff) < pd.Timestamp(test_end)):
        raise ValueError(f"cutoff {cutoff} must lie inside the drift period [{drift_start}, {test_end})")
    d = tm.build_design_x(h, "electricity", "full", y_wide, weather, static, others)
    del y_wide, weather, others
    gc.collect()
    v0_names = json.loads((path("reports", cfg) / "prediction" / "metrics.json").read_text())["horizons"][str(h)]["feature_names"]
    base_keys = [k for k in v0_names if k not in ("log_scale", *m2.CALENDAR, *m2.STATIC)]
    d0 = m2.Design(h, d.index, d.buildings, d.y, d.scale, {k: d.wide[k] for k in base_keys}, d.cal, d.static)
    if d0.feature_names != v0_names:
        raise RuntimeError("rebuilt v0 feature columns differ from the published v0 feature names")
    log(f"design built: {len(d0.feature_names)} base features (v0's), {len(d.feature_names)} full (for v1)")
    sp, ts = splits(cfg), d.index
    m_train = sp["train"].mask(pd.Series(ts)).to_numpy() | _h(ts, drift_start, cutoff)
    m_val = sp["validation"].mask(pd.Series(ts)).to_numpy()
    m_hold = _h(ts, cutoff, test_end)
    ok_tr, ok_va, ok_ho = m2.eligible(d0, m_train), m2.eligible(d0, m_val), m2.eligible(d0, m_hold)
    tr = m2.stratified_sample(ok_tr, pc["rows_per_building"], rng)
    va = m2.stratified_sample(ok_va, max(200, pc["rows_per_building"] // 5), rng)
    drift_rows = int(_h(ts, drift_start, cutoff)[tr[0]].sum())
    del ok_tr
    model = m2.fit_xgb(d0, tr, va, pc["xgb"], pc["seed"])
    model.save_model(model_dir / f"xgb_h{h}.json")
    with open(model_dir / f"features_h{h}.json", "w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(d0.feature_names))
    log(f"model fitted, best_iteration {model.best_iteration}; {drift_rows:,} of {len(tr[0]):,} training rows in drifted weeks")
    dummy_value = float(np.mean(d0.y[tr]))
    res = {"label": label, "model": MODEL, "meter": "electricity", "horizon": h, "feature_set": "base",
           "scenario": scenario, "cutoff": cutoff, "drift_start": drift_start, "scenario_factor": sc["factor"],
           "scenario_changed_cells": sc["changed_cells"],
           "recipe": "train.py (stratified_sample, fit_xgb, configs/phase1.yaml prediction, v0 base features); training rows "
                     f"= train split + [{drift_start}, {cutoff}) of the drifted copy; validation = 2017 H1",
           "train_sample_rows": int(len(tr[0])), "train_sample_rows_drifted_weeks": drift_rows,
           "train_buildings": int(len(np.unique(tr[1]))), "best_iteration": int(model.best_iteration),
           "target_clip_ratio": model.target_clip_, "features": d0.feature_names, "n_features": len(d0.feature_names),
           "splits": {}}
    from xgboost import XGBRegressor
    v0 = XGBRegressor()
    v0.load_model(path("models", cfg) / "prediction" / f"xgb_h{h}.json")
    v1_dir = dirs("v1")[0]
    v1 = None
    if (v1_dir / f"xgb_h{h}.json").exists():
        if json.loads((v1_dir / f"features_h{h}.json").read_text()) != d.feature_names:
            raise RuntimeError("v1 feature names differ from the rebuilt full design")
        v1 = XGBRegressor()
        v1.load_model(v1_dir / f"xgb_h{h}.json")
    drifted = set(sc["affected"]["electricity"])
    for name, ok in (("validation", ok_va), ("test", ok_ho)):
        ti, bi = np.nonzero(ok)
        f = m2._frame(d0, model, ti, bi, name, dummy_value)
        split_res = {m: m2.metrics(f["actual"].to_numpy(), f[m].to_numpy()) for m in ["xgboost", "persistence", "seasonal_naive", "dummy"]}
        pb = m2.per_building(f, ["xgboost", "persistence", "seasonal_naive"])
        split_res.update(buildings=int(f["building_id"].nunique()), per_building={
            "median_cvrmse": {c: float(pb[f"{c}_cvrmse"].median()) for c in ["xgboost", "persistence", "seasonal_naive"]},
            "median_nmae": {c: float(pb[f"{c}_nmae"].median()) for c in ["xgboost", "persistence", "seasonal_naive"]},
            "median_nmbe_pct": {c: m2.median_nmbe_pct(pb[f"{c}_nmbe_pct"]) for c in ["xgboost", "persistence", "seasonal_naive"]},
            "share_buildings_xgb_beats_persistence_mae": float((pb["xgboost_mae"] < pb["persistence_mae"]).mean()),
            "share_buildings_xgb_beats_seasonal_mae": float((pb["xgboost_mae"] < pb["seasonal_naive_mae"]).mean())})
        if name == "test":
            f["v0"] = m2.predict_kwh(v0, d0, ti, bi).astype("float32")
            cols = {label: "xgboost", "v0": "v0", "persistence": "persistence"}
            if v1 is not None:
                f["v1"] = m2.predict_kwh(v1, d, ti, bi).astype("float32")
                cols = {label: "xgboost", "v0": "v0", "v1": "v1", "persistence": "persistence"}
            is_d = f["building_id"].astype(str).isin(drifted).to_numpy()
            split_res["comparison_same_rows"] = {k: _summ(f, c) for k, c in cols.items()}
            split_res["comparison_by_group"] = {
                g: {"rows": int(m.sum()), **{k: _summ(f[m], c) for k, c in cols.items()}}
                for g, m in (("drifted_buildings", is_d), ("other_buildings", ~is_d))}
            split_res["v0_recomputed_vs_stored"] = _v0_vs_stored(f, h, cfg, scenario, drifted)
        res["splits"][name] = split_res
        log(f"{name} scored: {len(ti):,} rows")
        del f, pb
        gc.collect()
    imp = pd.Series(model.feature_importances_, index=d0.feature_names).sort_values(ascending=False)
    res["top_features"] = imp.head(10).round(4).to_dict()
    res["test_set"] = {"split": "held-out drifted weeks", "date_range": [cutoff, test_end], "scenario": scenario,
                       "rows": res["splits"]["test"]["xgboost"]["rows"], "buildings": res["splits"]["test"]["buildings"],
                       "description": f"{scenario} drifted copy, [{cutoff}, {test_end}), eligible rows (train.eligible) of "
                                      "v0's base design; never used for training or early stopping; v0, v1, this version "
                                      "and persistence scored on identical rows"}
    res.update(seconds=round(time.time() - t0, 1), peak_rss_gb=_peak_rss_gb(), git_sha=V.git_sha(),
               generated=datetime.now(timezone.utc).isoformat(timespec="seconds"))
    _write(rep_dir / f"m2_electricity_h{h}.json", res)
    log(f"done: {rep_dir / f'm2_electricity_h{h}.json'}")
    return res


def _model_file(label: str, h: int, cfg: dict, name: str = "xgb") -> Path:
    """A registered version's model file (v0: the Phase 1 model; vN: its committed folder, even when dirs() is redirected)."""
    folder = path("models", cfg) / "prediction" if label == "v0" else ROOT / "artifacts" / "models" / "phase3" / "prediction" / label
    return folder / f"{name}_h{h}.json"


def _continue_fit(d0, tr, va, params: dict, seed: int, base_label: str, h: int, cfg: dict, log):
    """XGBoost continued training (`xgb_model=`): the trees `base_label` predicts with are kept, up to
    params['n_estimators'] trees are added on the training sample, early stopping on `va` (train.fit_xgb otherwise)."""
    from xgboost import XGBRegressor
    base = XGBRegressor()
    base.load_model(_model_file(base_label, h, cfg))
    best = getattr(base, "best_iteration", None)
    booster = base.get_booster()[: best + 1] if best is not None else base.get_booster()
    booster.set_attr(best_iteration=None, best_score=None)
    n_base = booster.num_boosted_rounds()
    Xtr, ytr = d0.rows(*tr), d0.target(*tr)
    cap = float(np.nanquantile(ytr, 0.999))
    Xva, yva = d0.rows(*va), np.clip(d0.target(*va), 0, cap)
    p = dict(params)
    esr = p.pop("early_stopping_rounds")
    log(f"continuing from {base_label} ({n_base} trees): adding up to {p.get('n_estimators')} trees (learning rate "
        f"{p.get('learning_rate')}), stops after {esr} without improvement")
    model = XGBRegressor(objective="reg:squarederror", random_state=seed, n_jobs=-1, early_stopping_rounds=esr, **p)
    model.fit(Xtr, np.clip(ytr, 0, cap), eval_set=[(Xva, yva)], xgb_model=booster, verbose=False)
    model.set_params(early_stopping_rounds=None)
    model.target_clip_ = cap
    model.continued_from_ = {"label": base_label, "base_trees": int(n_base),
                             "added_trees": int(model.best_iteration) + 1 - int(n_base)}
    log(f"added {model.continued_from_['added_trees']} trees to {base_label}'s {n_base}")
    return model


def train_recent(label: str, h: int, until: str = "2017-06-01", log_fn=None, inputs=None,
                 max_estimators: Optional[int] = None, rows_per_building: Optional[int] = None,
                 learning_rate: Optional[float] = None, champion: Optional[str] = None, continue_from: Optional[str] = None) -> dict:
    """v0's base design and recipe on real data, with the newer weeks of 2017 H1 added to training (see module doc)."""
    cfg = load_config()
    pc = cfg["prediction"]
    unified = path("unified", cfg)
    model_dir, rep_dir = dirs(label)
    model_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    log = log_fn or (lambda msg: print(f"[{label} h={h} {time.time() - t0:6.0f}s] {msg}", flush=True))  # noqa: E731
    val_lo, val_hi = cfg["splits"]["validation"]
    if not (pd.Timestamp(val_lo) < pd.Timestamp(until) < pd.Timestamp(val_hi)):
        raise ValueError(f"--recent {until} must lie inside the validation split ({val_lo} .. {val_hi})")
    rng = np.random.default_rng(pc["seed"] + h)                       # train.py's per-horizon stream
    if inputs is None:
        log(f"horizon t+{h} h: loading the hourly electricity readings, weather and building data of all buildings")
        y_wide, weather, static, others, sites = tm.load_inputs(unified, "electricity", "base", cfg)
    else:
        log(f"horizon t+{h} h: reusing the shared hourly readings, weather and building data")
        y_wide, weather, static, others, sites = inputs
    log(f"loaded {y_wide.shape[1]:,} buildings x {y_wide.shape[0]:,} hours; building the features (lags, calendar, weather)")
    d = tm.build_design_x(h, "electricity", "base", y_wide, weather, static, others)
    del y_wide, weather, others
    gc.collect()
    v0_names = json.loads((path("reports", cfg) / "prediction" / "metrics.json").read_text())["horizons"][str(h)]["feature_names"]
    base_keys = [k for k in v0_names if k not in ("log_scale", *m2.CALENDAR, *m2.STATIC)]
    d0 = m2.Design(h, d.index, d.buildings, d.y, d.scale, {k: d.wide[k] for k in base_keys}, d.cal, d.static)
    if d0.feature_names != v0_names:
        raise RuntimeError("rebuilt v0 feature columns differ from the published v0 feature names")
    del d
    sp, ts = splits(cfg), d0.index
    m_train = sp["train"].mask(pd.Series(ts)).to_numpy() | _h(ts, val_lo, until)
    m_val = _h(ts, until, val_hi)
    m_test = sp["test"].mask(pd.Series(ts)).to_numpy()
    ok_tr, ok_va, ok_te = m2.eligible(d0, m_train), m2.eligible(d0, m_val), m2.eligible(d0, m_test)
    row_cap = int(rows_per_building or pc["rows_per_building"])
    tr = m2.stratified_sample(ok_tr, row_cap, rng)
    va = m2.stratified_sample(ok_va, max(200, row_cap // 5), rng)
    new_rows = int(_h(ts, val_lo, until)[tr[0]].sum())
    del ok_tr
    log(f"{len(d0.feature_names)} features (v0's); training sample {len(tr[0]):,} rows of {len(np.unique(tr[1])):,} buildings "
        f"({new_rows:,} of them from {val_lo} .. {until}); early stopping on {until} .. {val_hi}")
    xgb_params = dict(pc["xgb"])
    if max_estimators is not None:
        xgb_params["n_estimators"] = min(int(xgb_params.get("n_estimators", max_estimators)), int(max_estimators))
    if learning_rate is not None:      # a larger step needs fewer trees: the same fit in less time
        xgb_params["learning_rate"] = float(learning_rate)
    if continue_from:   # keep that version's trees and add new ones fitted on this (newer) sample
        model = _continue_fit(d0, tr, va, xgb_params, pc["seed"], continue_from, h, cfg, log)
    else:
        log(f"fitting XGBoost (learning rate {xgb_params.get('learning_rate')}, up to {xgb_params.get('n_estimators', '?')} trees, stops after {xgb_params.get('early_stopping_rounds')} without improvement)")
        model = m2.fit_xgb(d0, tr, va, xgb_params, pc["seed"])
    model.save_model(model_dir / f"xgb_h{h}.json")
    with open(model_dir / f"features_h{h}.json", "w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(d0.feature_names))
    log(f"model fitted: best iteration {model.best_iteration}")
    dummy_value = float(np.mean(d0.y[tr]))
    res = {"label": label, "model": MODEL, "meter": "electricity", "horizon": h, "feature_set": "base", "train_until": until,
           "recipe": f"train.py (stratified_sample, fit_xgb, configs/phase1.yaml prediction, v0 base features; cap {xgb_params.get('n_estimators')} trees); training rows "
                     f"= train split + [{val_lo}, {until}) (real data); early stopping on [{until}, {val_hi}); test split untouched",
           "train_sample_rows": int(len(tr[0])), "train_sample_rows_2017": new_rows,
           "max_estimators": xgb_params.get("n_estimators"), "rows_per_building_cap": row_cap,
           "train_buildings": int(len(np.unique(tr[1]))), "best_iteration": int(model.best_iteration),
           "target_clip_ratio": model.target_clip_, "features": d0.feature_names, "n_features": len(d0.feature_names), "splits": {},
           "continued_from": getattr(model, "continued_from_", None)}
    from xgboost import XGBRegressor
    v0 = XGBRegressor()
    v0.load_model(path("models", cfg) / "prediction" / f"xgb_h{h}.json")
    for name, ok in (("validation", ok_va), ("test", ok_te)):
        ti, bi = np.nonzero(ok)
        log(f"scoring the {name} split ({len(ti):,} rows){': this version, v0 and persistence on the same rows' if name == 'test' else ''}")
        f = m2._frame(d0, model, ti, bi, name, dummy_value)
        split_res = {m: m2.metrics(f["actual"].to_numpy(), f[m].to_numpy()) for m in ["xgboost", "persistence", "seasonal_naive", "dummy"]}
        pb = m2.per_building(f, ["xgboost", "persistence", "seasonal_naive"])
        split_res.update(buildings=int(f["building_id"].nunique()), per_building={
            "median_cvrmse": {c: float(pb[f"{c}_cvrmse"].median()) for c in ["xgboost", "persistence", "seasonal_naive"]},
            "median_nmae": {c: float(pb[f"{c}_nmae"].median()) for c in ["xgboost", "persistence", "seasonal_naive"]},
            "median_nmbe_pct": {c: m2.median_nmbe_pct(pb[f"{c}_nmbe_pct"]) for c in ["xgboost", "persistence", "seasonal_naive"]},
            "share_buildings_xgb_beats_persistence_mae": float((pb["xgboost_mae"] < pb["persistence_mae"]).mean()),
            "share_buildings_xgb_beats_seasonal_mae": float((pb["xgboost_mae"] < pb["seasonal_naive_mae"]).mean())})
        if name == "test":
            f["v0"] = m2.predict_kwh(v0, d0, ti, bi).astype("float32")
            split_res["comparison_same_rows"] = {label: _summ(f, "xgboost"), "v0": _summ(f, "v0"), "persistence": _summ(f, "persistence")}
            if champion and champion not in ("v0", label):   # the current production version, on the same rows
                if json.loads(_model_file(champion, h, cfg, "features").read_text()) != d0.feature_names:
                    raise RuntimeError(f"{champion} feature names differ from v0's base design; cannot score it on the same rows")
                cm = XGBRegressor()
                cm.load_model(_model_file(champion, h, cfg))
                f[champion] = m2.predict_kwh(cm, d0, ti, bi).astype("float32")
                split_res["comparison_same_rows"][champion] = _summ(f, champion)
            c = split_res["comparison_same_rows"]
            log(f"test MAE on the same {c['v0']['rows']:,} rows (kWh): {label} {c[label]['mae']:.4f}, "
                + (f"production {champion} {c[champion]['mae']:.4f}, " if champion in c and champion != label else "")
                + f"v0 {c['v0']['mae']:.4f}, "
                f"persistence {c['persistence']['mae']:.3f}")
        res["splits"][name] = split_res
        del f, pb
        gc.collect()
    imp = pd.Series(model.feature_importances_, index=d0.feature_names).sort_values(ascending=False)
    res["top_features"] = imp.head(10).round(4).to_dict()
    res["test_set"] = {"split": "test", "date_range": list(cfg["splits"]["test"]), "rows": res["splits"]["test"]["xgboost"]["rows"],
                       "buildings": res["splits"]["test"]["buildings"],
                       "description": "Phase 1 test split, eligible rows (train.eligible) of v0's base design; v0, this version "
                                      "and persistence scored on identical rows"}
    res.update(seconds=round(time.time() - t0, 1), peak_rss_gb=_peak_rss_gb(), git_sha=V.git_sha(),
               generated=datetime.now(timezone.utc).isoformat(timespec="seconds"))
    _write(rep_dir / f"m2_electricity_h{h}.json", res)
    log(f"horizon t+{h} h done in {res['seconds']:.0f} s")
    return res


def _v0_vs_stored(f: pd.DataFrame, h: int, cfg: dict, scenario: str, drifted: set) -> dict:
    """v0 recomputed on the drifted copy vs what was stored: the scenario's re-run forecasts (t+1 h, drifted series
    only) and the Phase 1 predictions for the series the scenario did not change."""
    out = {}
    g = f[["building_id", "timestamp", "v0"]].assign(building_id=f["building_id"].astype(str))
    stored = pd.read_parquet(path("outputs", cfg) / "prediction" / f"predictions_h{h}.parquet",
                             columns=["building_id", "timestamp", "split", "xgboost"], filters=[("split", "==", "test")])
    stored["building_id"] = stored["building_id"].astype(str)
    sets = {"unchanged_series_vs_phase1": (g[~g["building_id"].isin(drifted)], stored[~stored["building_id"].isin(drifted)])}
    if h == 1:
        s = pd.read_parquet(SCENARIOS / scenario / "predictions_h1.parquet")
        s = s[s["meter_type"].astype(str) == "electricity"].assign(building_id=lambda x: x["building_id"].astype(str))
        sets["drifted_series_vs_scenario_rerun"] = (g[g["building_id"].isin(drifted)], s)
    for k, (a, b) in sets.items():
        j = a.merge(b[["building_id", "timestamp", "xgboost"]], on=["building_id", "timestamp"], how="left")
        hit = j["xgboost"].notna()
        out[k] = {"rows_compared": int(hit.sum()), "rows_without_stored": int((~hit).sum()),
                  "max_abs_diff_kwh": float((j.loc[hit, "v0"] - j.loc[hit, "xgboost"]).abs().max()) if hit.any() else None}
    if h != 1:
        out["drifted_series_vs_scenario_rerun"] = None
        out["note"] = "the scenario stores re-run forecasts for t+1 h only (docs/DRIFT.md §8)"
    return out


def _lock_md5() -> dict[str, str]:
    stages = yaml.safe_load((ROOT / "dvc.lock").read_text(encoding="utf-8"))["stages"]
    found = {}
    for st in stages.values():
        for o in st.get("outs", []):
            found[o["path"]] = o["md5"]
    return {name: found[p] for name, p in INPUTS.items() if p in found}


def _lock_md5_path(p: str) -> str:
    stages = yaml.safe_load((ROOT / "dvc.lock").read_text(encoding="utf-8"))["stages"]
    return next(o["md5"] for st in stages.values() for o in st.get("outs", []) if o["path"] == p)


def _dir_md5(p: Path) -> str:
    """md5 over the files of a folder (sorted relative path + bytes); `dvc add` records DVC's own .dir hash in <p>.dvc."""
    import hashlib
    h = hashlib.md5()
    for f in sorted(x for x in p.rglob("*") if x.is_file()):
        h.update(f.relative_to(p).as_posix().encode())
        h.update(f.read_bytes())
    return h.hexdigest()


def finalize(label: str, notes: str) -> int:
    from scripts import promote
    cfg = load_config()
    model_dir, rep_dir = dirs(label)
    per_h = {h: json.loads((rep_dir / f"m2_electricity_h{h}.json").read_text(encoding="utf-8")) for h in ("1", "24")}
    # gate layout: train.py's metrics.json format for this version + byte copies of the other files the gates read
    gate_files = {g["file"] for g in yaml.safe_load((ROOT / "configs" / "quality_gates.yaml").read_text(encoding="utf-8"))["gates"]}
    gate_files |= {g["file"] for g in yaml.safe_load((ROOT / "configs" / "quality_gates.yaml").read_text(encoding="utf-8"))["known_exceptions"]}
    for rel in sorted(gate_files - {"phase1/prediction/metrics.json"}):
        (rep_dir / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / "reports" / rel, rep_dir / rel)   # gate files are relative to reports/ (quality_gates metrics_root)
    m = {"generated": datetime.now(timezone.utc).isoformat(timespec="seconds"), "params": cfg["prediction"]["xgb"],
         "rows_per_building": cfg["prediction"]["rows_per_building"], "version": label,
         "horizons": {h: {k: r[k] for k in ("train_sample_rows", "train_buildings", "best_iteration", "target_clip_ratio",
                                            "features", "splits", "top_features", "seconds")} for h, r in per_h.items()}}
    for h in m["horizons"]:
        m["horizons"][h]["feature_names"] = m["horizons"][h].pop("features")
    _write(rep_dir / "phase1" / "prediction" / "metrics.json", m)
    with open(rep_dir / "README.md", "w", encoding="utf-8", newline="\n") as fh:   # LF on Windows too
        fh.write(
        f"# {MODEL} {label} (candidate)\n\nWritten by `scripts/train_m2_version.py`. `m2_electricity_h*.json`: training and "
        "evaluation of this version, with v0 and persistence on the same test rows. `phase1/...` and `model1/...` are laid out "
        "like `reports/` so `scripts/promote.py --metrics-root reports/phase3/versions/" + label + "` runs the unchanged quality "
        "gates: `phase1/prediction/metrics.json` is this version's; every other file is a byte copy of the committed "
        "`reports/` file (the other models are unchanged).\n")
    try:
        results = promote.check_gates(MODEL, rep_dir)
        gates = V.gate_summary(results)
    except promote.GateFailure as exc:
        print(f"gates FAIL: {exc}")
        gates = {"status": "fail", "passed": 0, "total": 2, "failed": [str(exc).splitlines()[0]], "reason": None}
    print("gates:", json.dumps(gates))
    data = V.load()
    v0 = V.get(data, MODEL, "v0")
    r = {f: None for f in V.FIELDS}
    r.update(model=MODEL, component="prediction", meter="electricity", label=label, aliases=[], status="candidate",
             trained_on={"dataset": "BDG2 unified tables (real data)", "scenario": None,
                         "date_range": list(cfg["splits"]["train"]),
                         "buildings": {h: per_h[h]["train_buildings"] for h in per_h}},
             data_md5={**_lock_md5(), "model_files": _dir_md5(model_dir)}, git_sha=per_h["1"].get("git_sha"),
             created_at=max(per_h[h]["generated"] for h in per_h), gates=gates, dry_run=False, origin="train_m2_version",
             metrics={h: {"mae": per_h[h]["splits"]["test"]["comparison_same_rows"][label]["mae"],
                          "persistence_mae": per_h[h]["splits"]["test"]["comparison_same_rows"]["persistence"]["mae"], "mae_unit": "kWh",
                          "median_nmae": per_h[h]["splits"]["test"]["comparison_same_rows"][label]["median_nmae"],
                          "persistence_median_nmae": per_h[h]["splits"]["test"]["comparison_same_rows"]["persistence"]["median_nmae"]}
                      for h in per_h},
             metrics_test_set={"split": per_h["1"]["test_set"].get("split", "test"),
                               "date_range": per_h["1"]["test_set"].get("date_range", list(cfg["splits"]["test"])),
                               "rows": {h: per_h[h]["test_set"]["rows"] for h in per_h},
                               "buildings": {h: per_h[h]["test_set"]["buildings"] for h in per_h},
                               "description": per_h["1"]["test_set"]["description"]},
             notes=notes, nulls={}, sources={})
    until = per_h["1"].get("train_until")
    if until:      # real data: 2016 + 2017 up to `until`; early stopping on the rest of 2017 H1
        r["trained_on"].update(dataset=f"BDG2 unified tables (real data): 2016 + 2017-01-01 .. {until}; early stopping on "
                                       f"{until} .. {cfg['splits']['validation'][1]}", date_range=[cfg["splits"]["train"][0], until])
    scenario = per_h["1"].get("scenario")
    if scenario:   # synthetic drift: 2016 + the drifted weeks before the cutoff (docs/DRIFT.md §4, §8)
        r["trained_on"].update(dataset=f"BDG2 unified tables 2016 + {scenario} drifted copy {per_h['1']['drift_start']} .. "
                                       f"{per_h['1']['cutoff']} (synthetic drift, not real data); early stopping on real 2017 H1",
                               scenario=scenario, date_range=[cfg["splits"]["train"][0], per_h["1"]["cutoff"]])
        r["data_md5"]["monitoring.scenarios"] = _lock_md5_path("data/monitoring/scenarios")
    r["nulls"].update(wandb_version="not logged yet: W&B access pending", wandb_run_id="not logged yet: W&B access pending",
                      previous_version="never promoted")
    r["sources"].update(metrics=f"reports/phase3/versions/{label}/m2_electricity_h*.json", data_md5="dvc.lock + model files",
                        gates=f"scripts/promote.py check_gates on reports/phase3/versions/{label}")
    r["sources"]["v0_reference"] = f"v0 metrics in this record's source files are on the same rows ({v0['label']})"
    V.upsert(data, r)
    V.add_event(data, "register", model=MODEL, label=label, wandb_version=None, by="scripts/train_m2_version.py",
                reason=notes, dry_run=False, gates=gates, git_sha=V.git_sha())   # local registration, no W&B action
    print(f"registered {MODEL} {label} as candidate in {V.save(data)}")
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--label", required=True)
    t.add_argument("--horizon", type=int, choices=[1, 24], required=True)
    t.add_argument("--feature-set", choices=["full", "base"], default="full")
    t.add_argument("--scenario", help="drift scenario (data/monitoring/scenarios/<name>): v0's base features and recipe, "
                                      "trained on 2016 + the drifted weeks before --cutoff")
    t.add_argument("--cutoff", help="with --scenario: first held-out day (YYYY-MM-DD) inside the drift period")
    t.add_argument("--recent", metavar="UNTIL", help="real data: add 2017-01-01 .. UNTIL to training (early stopping on UNTIL .. 2017-07-01)")
    f = sub.add_parser("finalize")
    f.add_argument("--label", required=True)
    f.add_argument("--notes", required=True)
    a = ap.parse_args(argv)
    if a.label in ("v0",) or not a.label.startswith("v"):
        ap.error("--label must be a new label such as v1 (v0 is the published Phase 1 model)")
    if a.cmd == "train":
        if bool(a.scenario) != bool(a.cutoff):
            ap.error("--scenario and --cutoff go together")
        if a.scenario:
            train_scenario(a.label, a.horizon, a.scenario, a.cutoff)
            return 0
        if a.recent:
            train_recent(a.label, a.horizon, a.recent)
            return 0
        train(a.label, a.horizon, a.feature_set)
        return 0
    return finalize(a.label, a.notes)


if __name__ == "__main__":
    sys.exit(main())
