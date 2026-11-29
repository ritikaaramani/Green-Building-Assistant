"""A new Model 3 version (gba-anomaly, electricity): refit every building's detector on newer REAL data, score v0 and the
new version on the same injected test hours, write the gate layout and register the version as a candidate.

train     The recipe of `models/anomaly/train.py` (`fit_building`: scaler + IsolationForest on Model 2 residual features;
          the two baselines; the transition hours) per building, on the residual rows of the train split (2016,
          cross-fitted forecasts) PLUS the validation split (real 2017 H1 readings with the production Model 2 forecast).
          v0 (Phase 1) saw 2016 only. Only buildings that have a v0 detector, so both versions cover the same buildings.
evaluate  The Phase 1 injection protocol (`configs/phase1.yaml` anomaly: seed, injection_buildings; `train.inject`) on the
          2017 H2 test split, which neither version trained on. The injected sample is drawn exactly as in Phase 1 and
          uses v0's injection scale, so v0's detectors and this version's score identical hours; v0's hour F1 here is
          checked against its committed Phase 1 figure.
register  reports/phase3/versions/gba-anomaly/<label>/ laid out like reports/ (phase1/anomaly/metrics.json is this
          version's; every other gate file a byte copy), `m3_electricity.json` (both versions on the same rows), and a
          candidate record in reports/phase3/model_versions.json. Detector files: artifacts/models/phase3/anomaly/<label>/
          (about 1 GB, git-ignored; uploaded to W&B by log_version_to_wandb.py).

    python scripts/train_m3_version.py LABEL [--out-dir DIR]
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import pandas as pd
import yaml
from joblib import Parallel, delayed

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.green_building import versioning as V  # noqa: E402
from src.green_building.config import load_config, path, splits  # noqa: E402
from src.green_building.models.anomaly import train as A  # noqa: E402
from src.green_building.models.anomaly.detector import FEATURES, score, suppress_transitions  # noqa: E402

MODEL = "gba-anomaly"
M3_NAME = "iforest_residual (Model 3)"
TRAIN_SPLITS = ("train_crossfit", "validation")      # 2016 (cross-fitted residuals) + real 2017 H1
M_NULL = ("the version metrics field holds Model 2's MAE per horizon; this Model 3 version's injected-anomaly F1 (and v0's on "
          "the same hours) is in sources.metrics and its gates")


def dirs(label: str) -> tuple[Path, Path]:
    """(detector folder, report folder) of a Model 3 version."""
    return ROOT / "artifacts" / "models" / "phase3" / "anomaly" / label, ROOT / "reports" / "phase3" / "versions" / MODEL / label


def _write(p: Path, obj) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(obj, indent=2, default=str))


def _say(msg: str) -> None:
    print(msg, flush=True)


def train(label: str, log: Callable[[str], None] = _say) -> dict:
    t0 = time.time()
    cfg = load_config()
    ac = cfg["anomaly"]
    model_dir, rep_dir = dirs(label)
    v0_dir = path("models", cfg) / "anomaly"
    v0_ids = json.loads((v0_dir / "detectors" / "index.json").read_text(encoding="utf-8"))["buildings"]
    (model_dir / "detectors").mkdir(parents=True, exist_ok=True)
    log(f"loading Model 2's hourly residual rows (2016 + 2017 H1) for the {len(v0_ids):,} buildings with a v0 detector")
    pred_file = A.dirs(cfg, "electricity")[3]
    preds = pd.read_parquet(pred_file, columns=["building_id", "timestamp", "split", "actual", "xgboost"],
                            filters=[("split", "in", list(TRAIN_SPLITS))])
    preds = preds[preds["building_id"].isin(v0_ids)]
    rows_2017 = int((preds["split"] == "validation").sum())
    log(f"{len(preds):,} rows ({rows_2017:,} of them real 2017 H1); fitting one detector per building, {A.N_JOBS} at a time")
    empty = preds.iloc[:0]
    jobs = Parallel(n_jobs=A.N_JOBS, batch_size=4, return_as="generator_unordered")(
        delayed(A._fit_score)(b, g, empty, cfg, model_dir) for b, g in preds.groupby("building_id", observed=True))
    base_params, done = {}, 0
    for bid, _, bp in jobs:
        done += 1
        if bp is not None:
            base_params[bid] = bp
        if done % 200 == 0:
            log(f"  {done:,} buildings fitted ({time.time() - t0:.0f} s)")
    del preds
    ids = sorted(base_params)
    with open(model_dir / "detectors" / "index.json", "w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps({"buildings": ids, "features": FEATURES, "config": ac, "trained_on": list(TRAIN_SPLITS)}, indent=1))
    log(f"fitted {len(ids):,} detectors in {time.time() - t0:.0f} s; injection test on 2017 H2 (v0 and {label}, same hours)")
    res = same_rows_injection(cfg, label, ids, base_params, model_dir, v0_dir, log)
    trans = {b: base_params[b]["transition_hours"] for b in ids}
    rule = {"applied": res["transition_suppression"]["kept"], "gap_hours": ac["episode_gap_hours"],
            "rule": "as models/anomaly/train.py, learned on this version's training rows", "hours": trans}
    with open(model_dir / "transition_hours.json", "w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(rule))
    res.update(detectors=len(ids), train_rows_2017=rows_2017, seconds=round(time.time() - t0, 1),
               generated=datetime.now(timezone.utc).isoformat(timespec="seconds"), git_sha=V.git_sha())
    _write(rep_dir / "m3_electricity.json", res)
    c = res["comparison_same_rows"]
    log(f"injected-anomaly hour F1 on the same {res['scored_hours']:,} hours: {label} {c[label]['f1']:.4f}, v0 {c['v0']['f1']:.4f}"
        f" (v0 committed Phase 1: {res['v0_phase1_f1']:.4f})")
    return res


def _eval(scored: pd.DataFrame, truth: np.ndarray, trans: dict, applied: Optional[bool], gap: int) -> tuple[dict, bool, dict]:
    """Hour-level P/R/F1 of one detector set with train.py's transition rule (kept if F1 does not drop, or v0's choice)."""
    sup = suppress_transitions(scored, trans, gap).to_numpy()
    before, after = A.prf(scored["is_anomaly"].to_numpy(), truth), A.prf(scored["is_anomaly"].to_numpy() & ~sup, truth)
    kept = bool(after["f1"] >= before["f1"]) if applied is None else bool(applied)
    ts = {"f1_before": before["f1"], "f1_after": after["f1"], "precision_before": before["precision"],
          "precision_after": after["precision"], "recall_before": before["recall"], "recall_after": after["recall"],
          "suppressed_hours": int(sup.sum()), "kept": kept, "rule": "kept only if hour-level F1 on the injected test does not drop"}
    return (after if kept else before), kept, ts


def same_rows_injection(cfg, label, ids, base_params, model_dir: Path, v0_dir: Path, log) -> dict:
    ac = cfg["anomaly"]
    sp = splits(cfg)
    rng = np.random.default_rng(ac["seed"])                        # train.py's stream: the Phase 1 sample and injections
    y_all = A.fts.load_meter_wide(path("unified", cfg), "electricity")
    cover = y_all.loc[y_all.index >= sp["test"].start].notna().mean()
    v0_ids = json.loads((v0_dir / "detectors" / "index.json").read_text(encoding="utf-8"))["buildings"]
    cands = sorted(b for b in v0_ids if cover.get(b, 0) > 0.9)       # exactly Phase 1's candidates
    chosen = list(rng.choice(cands, size=min(ac["injection_buildings"], len(cands)), replace=False))
    chosen = [b for b in chosen if b in base_params]                  # (all of them unless a refit had too few rows)
    v0 = {b: A.load_detector(v0_dir, b) for b in chosen}
    new = {b: A.load_detector(model_dir, b) for b in chosen}
    y = y_all[chosen].copy()
    del y_all
    labels = {}
    for b in chosen:                                                  # v0's 2016 scale: the Phase 1 injections
        y[b], labels[b] = A.inject(y[b], v0[b].scale, sp["test"].start, rng)
    d, model = A._forecast_design(cfg, "electricity", y, chosen)
    ok = A.m2.eligible(d, (y.index >= sp["validation"].start))
    ti, bi = np.nonzero(ok)
    frame = pd.DataFrame({"building_id": np.array(chosen)[bi], "timestamp": y.index[ti], "actual": d.y[ti, bi].astype(float),
                          "xgboost": A.m2.predict_kwh(model, d, ti, bi)})
    out = {}
    for name, dets in (("v0", v0), (label, new)):
        s = pd.concat([score(dets[b], g, cfg) for b, g in frame.groupby("building_id", observed=True)], ignore_index=True)
        out[name] = s[s["timestamp"] >= sp["test"].start].reset_index(drop=True)
    s_new = out[label]
    key = pd.MultiIndex.from_frame(s_new[["building_id", "timestamp"]])
    if not key.equals(pd.MultiIndex.from_frame(out["v0"][["building_id", "timestamp"]])):
        raise RuntimeError("v0 and the new version were not scored on the same hours")
    truth_type = pd.Series("", index=s_new.index, dtype=object)
    windows = []
    for b, labs in labels.items():
        for lab in labs:
            hit = key.isin(pd.MultiIndex.from_product([[b], lab["hours"]]))
            truth_type[hit] = lab["type"]
            windows.append((b, lab["type"], hit))
    truth = (truth_type != "").to_numpy()
    v0_rule = json.loads((v0_dir / "transition_hours.json").read_text(encoding="utf-8"))
    v0_prf, _, _ = _eval(out["v0"], truth, v0_rule["hours"], v0_rule["applied"], ac["episode_gap_hours"])
    new_trans = {b: base_params[b]["transition_hours"] for b in chosen}
    new_prf, kept, ts = _eval(s_new, truth, new_trans, None, ac["episode_gap_hours"])
    s_new = s_new.join(pd.concat([A.baselines_flags(g, base_params[b], ac["zscore_threshold"])
                                  for b, g in s_new.groupby("building_id", observed=True)]))
    s_new["m3"] = s_new["is_anomaly"].to_numpy() & ~suppress_transitions(s_new, new_trans, ac["episode_gap_hours"]).to_numpy() \
        if kept else s_new["is_anomaly"].to_numpy()
    cols = {M3_NAME: "m3", "zscore_raw (baseline)": "flag_zscore_raw", "time_of_week (baseline)": "flag_time_of_week"}
    inj = {"buildings": len(chosen), "injected_windows": len(windows), "labelled_hours": int(truth.sum()), "scored_hours": int(len(s_new)),
           "hour_level": {}, "window_detection_rate": {}, "hour_recall_by_type": {}}
    for name, col in cols.items():
        flag = s_new[col].to_numpy()
        inj["hour_level"][name] = A.prf(flag, truth)
        inj["window_detection_rate"][name] = {t: (float(np.mean([flag[h].any() for _, tt, h in windows if tt == t]))
                                                 if any(tt == t for _, tt, _ in windows) else None)
                                              for t in ("spike", "level_shift", "elevated_baseload", "weekend_operation")}
        inj["hour_recall_by_type"][name] = {t: (float(flag[(truth_type == t).to_numpy()].mean()) if (truth_type == t).any() else None)
                                            for t in ("spike", "level_shift", "elevated_baseload", "weekend_operation")}
    if abs(inj["hour_level"][M3_NAME]["f1"] - new_prf["f1"]) > 1e-12:
        raise RuntimeError("internal check: two F1 computations of the new version differ")
    inj["windows_by_type"] = pd.Series([w[1] for w in windows]).value_counts().to_dict()
    inj["transition_suppression"] = ts
    phase1 = json.loads((path("reports", cfg) / "anomaly" / "metrics.json").read_text(encoding="utf-8"))
    v0_phase1 = phase1["injection"]["hour_level"][M3_NAME]["f1"]
    log(f"v0 on these hours: F1 {v0_prf['f1']:.4f} (committed Phase 1 figure {v0_phase1:.4f})")
    keep = ("precision", "recall", "f1", "tp", "fp", "fn", "flag_rate_clean_hours")
    return {"label": label, "model": MODEL, "meter": "electricity", "injection": inj, "transition_suppression": ts,
            "comparison_same_rows": {label: {k: new_prf[k] for k in keep}, "v0": {k: v0_prf[k] for k in keep}},
            "scored_hours": int(len(s_new)), "v0_phase1_f1": v0_phase1,
            "test_set": {"split": "test", "date_range": list(cfg["splits"]["test"]), "buildings": len(chosen), "hours": int(len(s_new)),
                         "description": "Phase 1 injection test (seed and sample of configs/phase1.yaml anomaly, v0's injection "
                                        "scale) on the 2017 H2 test split; v0 and this version scored on identical hours"},
            "train_splits": list(TRAIN_SPLITS)}


def finalize(label: str, notes: str, by: str = "scripts/train_m3_version.py") -> dict:
    """Gate layout + candidate record (+ register event). Returns the gate summary."""
    from scripts import promote
    from scripts.log_version_to_wandb import dir_md5
    cfg = load_config()
    model_dir, rep_dir = dirs(label)
    r3 = json.loads((rep_dir / "m3_electricity.json").read_text(encoding="utf-8"))
    gates_cfg = yaml.safe_load((ROOT / "configs" / "quality_gates.yaml").read_text(encoding="utf-8"))
    files = {g["file"] for g in gates_cfg["gates"]} | {g["file"] for g in gates_cfg.get("known_exceptions", [])}
    for rel in sorted(files - {"phase1/anomaly/metrics.json"}):
        (rep_dir / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / "reports" / rel, rep_dir / rel)
    _write(rep_dir / "phase1" / "anomaly" / "metrics.json",
           {"generated": r3["generated"], "meter": "electricity", "version": label, "detectors": r3["detectors"],
            "injection": r3["injection"], "transition_suppression": r3["transition_suppression"], "seconds": r3["seconds"],
            "method_note": "Unsupervised: no ground-truth labels exist in BDG2. Injection metrics measure detection of known "
                           "synthetic anomalies; precision is a lower bound."})
    with open(rep_dir / "README.md", "w", encoding="utf-8", newline="\n") as fh:
        fh.write(f"# {MODEL} {label} (candidate)\n\nWritten by `scripts/train_m3_version.py`. `m3_electricity.json`: this version "
                 "and v0 on the same injected 2017 H2 hours. `phase1/...` and `model1/...` are laid out like `reports/` so "
                 f"`scripts/promote.py --model {MODEL} --metrics-root reports/phase3/versions/{MODEL}/{label}` runs the unchanged "
                 "quality gates: `phase1/anomaly/metrics.json` is this version's; every other file is a byte copy of the "
                 "committed `reports/` file. Detector files: `artifacts/models/phase3/anomaly/" + label + "` (git-ignored; W&B).\n")
    try:
        gates = V.gate_summary(promote.check_gates(MODEL, rep_dir))
    except promote.GateFailure as exc:
        gates = {"status": "fail", "passed": 0, "total": 2, "failed": [str(exc).splitlines()[0]], "reason": None}
    data = V.load()
    rec = {f: None for f in V.FIELDS}
    rec.update(model=MODEL, component="anomaly", meter="electricity", label=label, aliases=[], status="candidate",
               trained_on={"dataset": f"BDG2 Model 2 residuals (real data): 2016 cross-fitted + 2017 H1 "
                                      f"({cfg['splits']['validation'][0]} .. {cfg['splits']['validation'][1]})",
                           "scenario": None, "date_range": [cfg["splits"]["train"][0], cfg["splits"]["validation"][1]],
                           "buildings": r3["detectors"]},
               data_md5={"model_files": dir_md5(model_dir)}, git_sha=r3.get("git_sha"), created_at=r3["generated"], gates=gates,
               dry_run=False, origin="train_m3_version",
               metrics=None,
               metrics_test_set={"split": "test", "date_range": r3["test_set"]["date_range"],
                                 "rows": {"injection": r3["test_set"]["hours"]}, "buildings": {"injection": r3["test_set"]["buildings"]},
                                 "description": r3["test_set"]["description"]},
               notes=notes, nulls={"wandb_version": "not logged yet", "wandb_run_id": "not logged yet",
                                   "previous_version": "never promoted", "metrics": M_NULL},
               sources={"metrics": f"reports/phase3/versions/{MODEL}/{label}/m3_electricity.json",
                        "gates": f"scripts/promote.py check_gates on reports/phase3/versions/{MODEL}/{label}"})
    V.upsert(data, rec)
    V.add_event(data, "register", model=MODEL, label=label, wandb_version=None, by=by, reason=notes, dry_run=False, gates=gates,
                git_sha=V.git_sha())
    V.save(data)
    return gates


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("label")
    ap.add_argument("--no-register", action="store_true", help="train and evaluate only (no history change)")
    a = ap.parse_args(argv)
    train(a.label)
    if not a.no_register:
        print("gates:", json.dumps(finalize(a.label, "Model 3 refit on 2016 + real 2017 H1 residuals")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
