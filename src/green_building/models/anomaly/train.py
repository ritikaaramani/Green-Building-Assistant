"""Model 3 pipeline: fit per-building detectors, score validation/test, build episodes,
and evaluate with synthetic anomaly injection (BDG2 has no ground-truth anomaly labels).

Injection protocol (test period, `injection_buildings` buildings sampled with a fixed seed):
  spike             +150% of the building's 2016 mean load for 2 consecutive hours
  level_shift       x1.4 for 72 consecutive hours
  elevated_baseload +60% of the 2016 mean in night hours (00-05) on 5 consecutive nights
  weekend_operation a Saturday 08-18 replaced by the preceding Friday's 08-18 profile
After injection the Model 2 forecast is recomputed from the modified series (so lags and the
forecast "see" the anomaly exactly as they would in operation) and every detector - this model
and two baselines fitted on 2016 (raw-consumption z-score, time-of-week median/MAD rule) - is
scored on the same hours. Injected hours are labelled test fixtures, not dataset labels;
genuine anomalies in the test period count as false positives, so precision is a lower bound.

Per meter: `--meter <m>` runs the same pipeline on that meter's Model 2 residuals (train_meters.py outputs) and writes
to data/outputs/anomaly_meters/<m>/, artifacts/models/phase1/anomaly_meters/<m>/ and reports/phase1/anomaly_meters/.
Electricity (the default) keeps its Phase 1 paths, seed and protocol.

Post-processing (quality fixes): hours flagged only by the z-score rule are capped at "low" severity (detector.score);
single-hour flags at a building's usual schedule-transition hours (learned on 2016, transition_hours.json) are
suppressed only if the injection test shows that hour-level F1 does not drop; both F1 values are reported.

Usage: python -m src.green_building.models.anomaly.train [--meter steam]
"""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from xgboost import XGBRegressor

from src.green_building.config import load_config, path, splits
from src.green_building.features import timeseries as fts
from src.green_building.models.anomaly.detector import (FEATURES, episodes, fit_building, postprocess, score, suppress_transitions,
                                                        transition_hours)
from src.green_building.models.prediction import train as m2


N_JOBS = 4  # each worker holds one building at a time; bounded to keep peak memory low


def detector_file(model_dir, bid: str):
    return model_dir / "detectors" / f"{bid}.joblib"


def load_detector(model_dir, bid: str):
    return joblib.load(detector_file(model_dir, bid))


def _fit_score(bid, train_g, eval_g, cfg, model_dir):
    """Fit one building's detector on 2016, persist it, score 2017. Only scores + small params return,
    so the parent never holds every Isolation Forest in memory at once."""
    det = fit_building(bid, train_g, cfg)
    if det is None:
        return bid, None, None
    joblib.dump(det, detector_file(model_dir, bid), compress=3)
    scored = score(det, eval_g, cfg) if len(eval_g) else pd.DataFrame()
    for c in ("actual", "forecast", "residual_norm", "anomaly_score", "zscore"):
        if c in scored:
            scored[c] = scored[c].astype("float32")
    return bid, scored, baselines_fit(train_g) | {"transition_hours": transition_hours(train_g)}


def baselines_fit(train: pd.DataFrame) -> dict:
    t = train.assign(how=train["timestamp"].dt.dayofweek * 24 + train["timestamp"].dt.hour)
    med = t.groupby("how")["actual"].median().reindex(range(168))
    mad = t.groupby("how")["actual"].apply(lambda s: (s - s.median()).abs().median()).reindex(range(168))
    fill_mad = float((t["actual"] - t["actual"].median()).abs().median()) or 1e-6
    return {"mean": float(train["actual"].mean()), "std": float(train["actual"].std()) or 1e-6,
            "tow_med": med.fillna(t["actual"].median()).to_numpy(), "tow_mad": mad.fillna(fill_mad).clip(lower=1e-6).to_numpy()}


def baselines_flags(rows: pd.DataFrame, b: dict, thr: float) -> pd.DataFrame:
    how = (rows["timestamp"].dt.dayofweek * 24 + rows["timestamp"].dt.hour).to_numpy()
    return pd.DataFrame({"flag_zscore_raw": np.abs(rows["actual"].to_numpy() - b["mean"]) / b["std"] > thr,
                         "flag_time_of_week": np.abs(rows["actual"].to_numpy() - b["tow_med"][how]) / (1.4826 * b["tow_mad"][how]) > thr},
                        index=rows.index)


def inject(series: pd.Series, scale: float, test_start, rng) -> tuple[pd.Series, list[dict]]:
    s = series.copy()
    labels = []
    test = s.index[s.index >= test_start]
    used = np.zeros(len(s), dtype=bool)
    pos = {t: i for i, t in enumerate(s.index)}

    def free(i0, n):
        return i0 + n < len(s) and not used[max(0, i0 - 24):i0 + n + 24].any() and s.iloc[i0:i0 + n].notna().mean() > 0.9

    def pick(n, cond=lambda t: True):
        for _ in range(3000):
            t0 = test[rng.integers(200, len(test) - n - 200)]
            if cond(t0) and free(pos[t0], n):
                return pos[t0]
        return None

    i = pick(2)
    if i is not None:
        s.iloc[i:i + 2] += 1.5 * scale
        used[i:i + 2] = True
        labels.append({"type": "spike", "hours": s.index[i:i + 2]})
    i = pick(72)
    if i is not None:
        s.iloc[i:i + 72] *= 1.4
        used[i:i + 72] = True
        labels.append({"type": "level_shift", "hours": s.index[i:i + 72]})
    i = pick(5 * 24, cond=lambda t: t.hour == 0)
    if i is not None:
        hrs = s.index[i:i + 120]
        night = hrs[hrs.hour < 6]
        s.loc[night] += 0.6 * scale
        used[i:i + 120] = True
        labels.append({"type": "elevated_baseload", "hours": night})
    i = pick(24, cond=lambda t: t.dayofweek == 5 and t.hour == 0)
    if i is not None:
        sat = s.index[i + 8:i + 19]
        fri = sat - pd.Timedelta(days=1)
        if s.loc[fri].mean() > 1.3 * s.loc[sat].mean():
            s.loc[sat] = s.loc[fri].to_numpy()
            used[i:i + 24] = True
            labels.append({"type": "weekend_operation", "hours": sat})
    return s, labels


def prf(flag: np.ndarray, truth: np.ndarray) -> dict:
    tp, fp, fn = int((flag & truth).sum()), int((flag & ~truth).sum()), int((~flag & truth).sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {"precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0, "tp": tp, "fp": fp, "fn": fn,
            "flag_rate_clean_hours": float(flag[~truth].mean()) if (~truth).any() else 0.0}


def dirs(cfg: dict, meter: str):
    """(outputs, models, reports, predictions_h1) for a meter; electricity keeps the Phase 1 locations."""
    if meter == "electricity":
        return (path("outputs", cfg) / "anomaly", path("models", cfg) / "anomaly", path("reports", cfg) / "anomaly",
                path("outputs", cfg) / "prediction" / "predictions_h1.parquet")
    return (path("outputs", cfg) / "anomaly_meters" / meter, path("models", cfg) / "anomaly_meters" / meter,
            path("reports", cfg) / "anomaly_meters" / meter, path("outputs", cfg) / "prediction_meters" / meter / "predictions_h1.parquet")


def _write_json(p, obj, indent=2) -> None:
    with open(p, "w", encoding="utf-8", newline="\n") as fh:  # LF on Windows too
        fh.write(json.dumps(obj, indent=indent, default=str))


def run(cfg: dict | None = None, meter: str = "electricity") -> dict:
    cfg = cfg or load_config()
    t0 = time.time()
    ac = cfg["anomaly"]
    rng = np.random.default_rng(ac["seed"])
    out_dir, model_dir, rep_dir, pred_file = dirs(cfg, meter)
    for p in (out_dir, model_dir, rep_dir):
        p.mkdir(parents=True, exist_ok=True)
    preds = pd.read_parquet(pred_file, columns=["building_id", "timestamp", "split", "actual", "xgboost"])
    train = preds[preds["split"] == "train_crossfit"]
    evalrows = preds[preds["split"].isin(["validation", "test"])]
    del preds
    (model_dir / "detectors").mkdir(parents=True, exist_ok=True)
    eval_groups = {b: g for b, g in evalrows.groupby("building_id", observed=True)}
    empty = evalrows.iloc[:0]
    jobs = Parallel(n_jobs=N_JOBS, batch_size=4, return_as="generator_unordered")(
        delayed(_fit_score)(b, g, eval_groups.get(b, empty), cfg, model_dir) for b, g in train.groupby("building_id", observed=True))
    n_train_buildings = int(train["building_id"].nunique())
    scored_parts, base_params = [], {}
    for bid, sc, bp in jobs:
        if bp is None:
            continue
        base_params[bid] = bp
        if len(sc):
            scored_parts.append(sc)
    del train, evalrows, eval_groups
    detector_ids = sorted(base_params)
    _write_json(model_dir / "detectors" / "index.json", {"buildings": detector_ids, "features": FEATURES, "config": cfg["anomaly"]}, indent=1)
    trans = {b: base_params[b]["transition_hours"] for b in detector_ids}
    print(f"fitted {len(detector_ids)} detectors and scored 2017 in {time.time() - t0:.0f}s", flush=True)
    scored = pd.concat(scored_parts, ignore_index=True)
    del scored_parts
    scored["building_id"] = scored["building_id"].astype("category")
    sp = splits(cfg)
    scored["split"] = pd.Categorical(np.where(scored["timestamp"] >= sp["test"].start, "test", "validation"))
    bf = pd.concat([baselines_flags(g, base_params[b], ac["zscore_threshold"]) for b, g in scored.groupby("building_id", observed=True)])
    scored = scored.join(bf)
    # injection first: it decides whether transition suppression is applied to the real outputs
    inj = injection_eval(cfg, detector_ids, base_params, rng, meter, trans)
    rule = {"applied": bool(inj["transition_suppression"]["kept"]), "gap_hours": ac["episode_gap_hours"],
            "rule": "isolated flagged hours at the two largest hour-to-hour changes of the 2016 weekday median profile "
                    "(each with the following hour) are unflagged; applied only if injected hour-level F1 does not drop",
            "hours": trans}
    _write_json(model_dir / "transition_hours.json", rule, indent=None)
    scored = postprocess(scored, rule, ac["episode_gap_hours"])
    m2.write_sorted(scored, out_dir / "anomaly_scores.parquet")
    eps = episodes(scored, ac["episode_gap_hours"])
    eps["split"] = np.where(eps["start"] >= sp["test"].start, "test", "validation")
    eps.to_parquet(out_dir / "episodes.parquet", index=False)

    real = {}
    for name, g in scored.groupby("split", observed=True):
        e = eps[eps["split"] == name]
        real[name] = {"buildings": int(g["building_id"].nunique()), "hours": int(len(g)),
                      "flag_rate": float(g["is_anomaly"].mean()), "flag_rate_iforest": float(g["flag_iforest"].mean()),
                      "flag_rate_zscore": float(g["flag_zscore"].mean()),
                      "suppressed_transition_hours": int(g["suppressed_transition"].sum()),
                      "flag_rate_baseline_zscore_raw": float(g["flag_zscore_raw"].mean()),
                      "flag_rate_baseline_time_of_week": float(g["flag_time_of_week"].mean()),
                      "episodes": int(len(e)), "episodes_by_type": e["type"].value_counts().to_dict(),
                      "episodes_by_severity": e["severity"].value_counts().to_dict(),
                      "monthly_flag_rate": {str(k): round(float(v), 4) for k, v in g.groupby(g["timestamp"].dt.to_period("M"))["is_anomaly"].mean().items()}}

    result = {"generated": datetime.now(timezone.utc).isoformat(), "meter": meter, "detectors": len(detector_ids),
              "buildings_with_crossfit_residuals": n_train_buildings, "real_data": real, "injection": inj,
              "method_note": ("Unsupervised: no ground-truth labels exist in BDG2. Real-data figures are flag rates, not accuracy. "
                              "Injection metrics measure detection of known synthetic anomalies; precision is a lower bound."),
              "transition_suppression": inj["transition_suppression"], "seconds": round(time.time() - t0, 1)}
    _write_json(rep_dir / "metrics.json", result)
    if meter != "electricity":  # one combined file for the site and the gates
        allp = rep_dir.parent / "metrics.json"
        allm = json.loads(allp.read_text(encoding="utf-8")) if allp.exists() else {"meters": {}}
        allm["meters"][meter] = result
        allm["meters"] = dict(sorted(allm["meters"].items()))
        _write_json(allp, allm)
    return result


def _forecast_design(cfg, meter: str, y: pd.DataFrame, chosen: list[str]):
    """Model 2 (h=1) design + model for the injected series: train.py's for electricity, train_meters.py's otherwise."""
    unified = path("unified", cfg)
    model = XGBRegressor()
    if meter == "electricity":
        buildings = pd.read_parquet(unified / "buildings.parquet")
        sites = buildings.set_index("building_id").loc[chosen, "site_id"]
        weather = {v: fts.site_weather_wide(unified, v, sites, y.index) for v in m2.WEATHER}
        model.load_model(path("models", cfg) / "prediction" / "xgb_h1.json")
        return m2.build_design(1, y, weather, fts.building_static(buildings, chosen)), model
    from src.green_building.models.prediction import train_meters as tm
    _, weather, static, others, _ = tm.load_inputs(unified, meter, "full", cfg, chosen)
    names = json.loads((path("models", cfg) / "prediction_meters" / meter / "features_h1.json").read_text())
    # the sample may miss a meter the training buildings had: that meter's features are NaN, as for any building without it
    others = {o: others[o] if o in others else pd.DataFrame(np.nan, index=y.index, columns=y.columns, dtype="float32")
              for o in cfg["meters"] if f"x_{o}_lag" in names}
    d = tm.build_design_x(1, meter, "full", y, weather, static, others)
    model.load_model(path("models", cfg) / "prediction_meters" / meter / "xgb_h1.json")
    if d.feature_names != names:
        raise ValueError(f"{meter}: rebuilt features differ from the saved model's")
    return d, model


def injection_eval(cfg, detector_ids, base_params, rng, meter: str = "electricity", trans: dict | None = None) -> dict:
    ac = cfg["anomaly"]
    sp = splits(cfg)
    unified = path("unified", cfg)
    y_all = fts.load_meter_wide(unified, meter)
    test_mask = (y_all.index >= sp["test"].start)
    cover = y_all.loc[test_mask].notna().mean()
    cands = sorted(b for b in detector_ids if cover.get(b, 0) > 0.9)
    chosen = list(rng.choice(cands, size=min(ac["injection_buildings"], len(cands)), replace=False))
    model_dir = dirs(cfg, meter)[1]
    detectors = {b: load_detector(model_dir, b) for b in chosen}   # only the sampled buildings
    y = y_all[chosen].copy()
    del y_all
    labels = {}
    for b in chosen:
        y[b], labels[b] = inject(y[b], detectors[b].scale, sp["test"].start, rng)
    d, model = _forecast_design(cfg, meter, y, chosen)
    ok = m2.eligible(d, (y.index >= sp["validation"].start))  # include validation as warm-up context for rolling features
    ti, bi = np.nonzero(ok)
    frame = pd.DataFrame({"building_id": np.array(chosen)[bi], "timestamp": y.index[ti], "actual": d.y[ti, bi].astype(float),
                          "xgboost": m2.predict_kwh(model, d, ti, bi)})
    scored = pd.concat([score(detectors[b], g, cfg) for b, g in frame.groupby("building_id", observed=True)], ignore_index=True)
    scored = scored[scored["timestamp"] >= sp["test"].start].reset_index(drop=True)
    scored = scored.join(pd.concat([baselines_flags(g, base_params[b], ac["zscore_threshold"]) for b, g in scored.groupby("building_id", observed=True)]))
    truth_type = pd.Series("", index=scored.index, dtype=object)
    key = pd.MultiIndex.from_frame(scored[["building_id", "timestamp"]])
    windows = []
    for b, labs in labels.items():
        for lab in labs:
            hit = key.isin(pd.MultiIndex.from_product([[b], lab["hours"]]))
            truth_type[hit] = lab["type"]
            windows.append((b, lab["type"], hit))
    truth = (truth_type != "").to_numpy()
    sup = suppress_transitions(scored, trans or {}, ac["episode_gap_hours"]).to_numpy()
    scored["is_anomaly_suppressed"] = scored["is_anomaly"].to_numpy() & ~sup
    before, after = prf(scored["is_anomaly"].to_numpy(), truth), prf(scored["is_anomaly_suppressed"].to_numpy(), truth)
    kept = bool(after["f1"] >= before["f1"])
    detectors_cols = {"iforest_residual (Model 3)": "is_anomaly_suppressed" if kept else "is_anomaly",
                      "zscore_raw (baseline)": "flag_zscore_raw", "time_of_week (baseline)": "flag_time_of_week"}
    res = {"buildings": len(chosen), "injected_windows": len(windows), "labelled_hours": int(truth.sum()), "scored_hours": int(len(scored)),
           "hour_level": {}, "window_detection_rate": {}, "hour_recall_by_type": {}}
    for name, col in detectors_cols.items():
        flag = scored[col].to_numpy()
        res["hour_level"][name] = prf(flag, truth)
        det = {}
        rec = {}
        for t in ["spike", "level_shift", "elevated_baseload", "weekend_operation"]:
            ws = [w for w in windows if w[1] == t]
            det[t] = float(np.mean([flag[h].any() for _, _, h in ws])) if ws else None
            m = (truth_type == t).to_numpy()
            rec[t] = float(flag[m].mean()) if m.any() else None
        res["window_detection_rate"][name] = det
        res["hour_recall_by_type"][name] = rec
    res["windows_by_type"] = pd.Series([w[1] for w in windows]).value_counts().to_dict()
    res["transition_suppression"] = {"f1_before": before["f1"], "f1_after": after["f1"], "precision_before": before["precision"],
                                     "precision_after": after["precision"], "recall_before": before["recall"], "recall_after": after["recall"],
                                     "suppressed_hours": int(sup.sum()), "kept": kept,
                                     "rule": "kept only if hour-level F1 on the injected test does not drop"}
    return res


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--meter", action="append", default=None)
    for m in ap.parse_args().meter or ["electricity"]:
        print(json.dumps(run(meter=m), indent=1, default=str)[:3000], flush=True)
