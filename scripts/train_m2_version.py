"""Train a new version of the electricity Model 2 (gba-prediction) into the Phase 3 folders, one horizon per process.

    python scripts/train_m2_version.py train --label v1 --horizon 24      # then --horizon 1
    python scripts/train_m2_version.py finalize --label v1                # gate layout + candidate record

`train`: the "full" all-meters feature set of the per-meter models (models/prediction/train_meters.py:
`load_inputs(..., "full")` + `build_design_x`) on ALL electricity buildings, with exactly train.py's recipe otherwise
(split from configs/phase1.yaml, `stratified_sample` with the same per-horizon seed, `fit_xgb` with the same XGBoost
settings and early stopping on 2017 H1). Nothing of Phase 1 is read for writing: outputs go to
artifacts/models/phase3/prediction/<label>/ and reports/phase3/versions/<label>/. On the test split it scores, on the
same rows: the new version, v0 (the published artifacts/models/phase1/prediction model, rebuilt from the same design's
train.py feature columns) and persistence; v0's recomputed forecasts are compared with the stored ones in
data/outputs/prediction (max absolute difference). No cross-fit: that exists for Model 3 only.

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
import resource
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


def _peak_rss_gb() -> float:
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss   # bytes on macOS, KiB on Linux
    return round(r / (1024 ** 3 if sys.platform == "darwin" else 1024 ** 2), 2)


def _summ(f: pd.DataFrame, col: str) -> dict:
    pb = m2.per_building(f.rename(columns={col: "_m"}), ["_m"])
    return {**m2.metrics(f["actual"].to_numpy(), f[col].to_numpy()),
            "median_nmae": float(pb["_m_nmae"].median()), "mean_nmae": float(pb["_m_nmae"].mean()),
            "median_cvrmse": float(pb["_m_cvrmse"].median()), "buildings": int(len(pb))}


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


def _lock_md5() -> dict[str, str]:
    stages = yaml.safe_load((ROOT / "dvc.lock").read_text(encoding="utf-8"))["stages"]
    found = {}
    for st in stages.values():
        for o in st.get("outs", []):
            found[o["path"]] = o["md5"]
    return {name: found[p] for name, p in INPUTS.items() if p in found}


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
    (rep_dir / "README.md").write_text(
        f"# {MODEL} {label} (candidate)\n\nWritten by `scripts/train_m2_version.py`. `m2_electricity_h*.json`: training and "
        "evaluation of this version, with v0 and persistence on the same test rows. `phase1/...` and `model1/...` are laid out "
        "like `reports/` so `scripts/promote.py --metrics-root reports/phase3/versions/" + label + "` runs the unchanged quality "
        "gates: `phase1/prediction/metrics.json` is this version's; every other file is a byte copy of the committed "
        "`reports/` file (the other models are unchanged).\n", encoding="utf-8")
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
             metrics_test_set={"split": "test", "date_range": list(cfg["splits"]["test"]),
                               "rows": {h: per_h[h]["test_set"]["rows"] for h in per_h},
                               "buildings": {h: per_h[h]["test_set"]["buildings"] for h in per_h},
                               "description": per_h["1"]["test_set"]["description"]},
             notes=notes, nulls={}, sources={})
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
    f = sub.add_parser("finalize")
    f.add_argument("--label", required=True)
    f.add_argument("--notes", required=True)
    a = ap.parse_args(argv)
    if a.label in ("v0",) or not a.label.startswith("v"):
        ap.error("--label must be a new label such as v1 (v0 is the published Phase 1 model)")
    if a.cmd == "train":
        train(a.label, a.horizon, a.feature_set)
        return 0
    return finalize(a.label, a.notes)


if __name__ == "__main__":
    sys.exit(main())
