"""Phase 3 drift: calibrate thresholds on 2017 H1, then evaluate "none" (real drift) and the induced scenarios.

    python -m src.green_building.monitoring.run calibrate   # -> configs/monitoring.yaml
    python -m src.green_building.monitoring.run results     # -> data/monitoring/drift_results.json + reports/phase3/*

`calibrate` uses only the 25 normal 2017 H1 weeks (validation; nothing induced). `results` reads the thresholds from
configs/monitoring.yaml, so H2 ("none") is never used to set a threshold: alerts there are the false-alarm headline.

Alert rule (calibrated): a detector alerts when its value is above the threshold set just above its largest value on
the normal H1 weeks (KS statistic per meter x feature, prediction PSI per meter, error ratio per meter, data-quality
runs per building). PSI of each feature is shown with the industry bands 0.1 / 0.25 (`status`) and sets the severity;
how often the bands alone would fire is reported as the "PSI-band rule" (reports/phase3/drift_summary.json).
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import sys
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import yaml

from src.green_building.config import ROOT, load_config
from src.green_building.monitoring import compute as c
from src.green_building.monitoring import drift

CONFIG = ROOT / "configs" / "monitoring.yaml"
SCEN_DIR = ROOT / "data" / "monitoring" / "scenarios"
RESULTS = ROOT / "data" / "monitoring" / "drift_results.json"
REPORTS = ROOT / "reports" / "phase3"
SCENARIOS = ["heatwave", "sensor_fault", "new_equipment", "schedule_change"]
DQ_CHECKS = ["stuck_value", "zero_run", "missing_run"]
DQ_MIN_RUN_HOURS = 24   # owner decision 2026-11-23: a data-quality alert needs a run of at least 24 h
REFERENCES = {"seasonal": "2016 train, same calendar weeks ±2", "full_year": "2016 train, whole year"}
FEATURE_LABEL = {"airTemperature": "Air temperature", "dewTemperature": "Dew point", "windSpeed": "Wind speed",
                 "cloudCoverage": "Cloud cover", "consumption": "Consumption", "lag_1h": "Consumption 1 h earlier",
                 "lag_24h": "Consumption 24 h earlier", "lag_168h": "Consumption 1 week earlier", "hour": "Hour of day",
                 "day_of_week": "Day of week"}
CHECK_LABEL = {"stuck_value": "stuck at one value", "zero_run": "reading zero", "missing_run": "missing"}


def meters(cfg: dict) -> list[str]:
    return list(cfg["meters"])


# ------------------------------------------------------------------ helpers
def _h(a: np.ndarray) -> str:
    return hashlib.blake2b(np.ascontiguousarray(a).view(np.uint8), digest_size=16).hexdigest()


class Detector:
    """week_detectors with memoisation: KS/PSI are recomputed only when the window's values changed (scenarios
    leave most features and weeks identical to "none")."""

    def __init__(self):
        self.ref_cache = c.RefCache(maxsize=len(c.FEATURES) * 60)
        self.memo: dict = {}

    def week(self, md: c.MeterData, w: pd.Timestamp, reference: str) -> dict:
        a = md.t(w)
        out = {"features": {}}
        ra, rb = c.reference_span(md, w, reference)
        for f in c.FEATURES:
            cur = c.feature_values(md, f, a, a + 168)
            k = (md.meter, f, w, reference, _h(cur))
            if k not in self.memo:
                ref, edges = c._reference(md, f, ra, rb, self.ref_cache)
                stat, p = drift.ks(ref, cur)
                self.memo[k] = {"psi": drift.psi(ref, cur, edges=edges), "ks_stat": stat, "ks_p": p, "n": int(cur.size)}
            out["features"][f] = self.memo[k]
        ref, edges = c._reference(md, "__prediction__", ra, rb, self.ref_cache)
        out["prediction_psi"] = drift.psi(ref, c.prediction_values(md, a, a + 168), edges=edges)
        out["error"] = c.window_error(md, a, a + 168)
        return out


def _f(x, nd: int = 4):
    return None if x is None or not np.isfinite(x) else round(float(x), nd)


# ------------------------------------------------------------------ calibration
def calibrate(cfg: dict | None = None, margin: float = 0.05) -> dict:
    cfg = cfg or load_config()
    out: dict = {"ks_stat": {}, "prediction_psi": {}, "error_ratio": {}, "data_quality": {}, "test_error": {},
                 "calibration": {}}
    for ref in REFERENCES:
        out["calibration"][ref] = {}
    full: dict = {"ks_stat": {}, "prediction_psi": {}, "error_ratio": {}}
    for m in meters(cfg):
        t0 = time.time()
        md = c.load_meter(m, cfg)
        te = c.test_error(md)
        out["test_error"][m] = _f(te, 6)
        det = Detector()
        for ref in REFERENCES:
            rows = []
            for w in c.weeks("validation"):
                r = det.week(md, w, ref)
                rows.append({"week": str(w.date()), **{f: r["features"][f]["ks_stat"] for f in c.FEATURES},
                             "prediction_psi": r["prediction_psi"], "error_ratio": drift.error_ratio(r["error"], te)})
            df = pd.DataFrame(rows).set_index("week")
            cal = {}
            for col in df.columns:
                s = df[col].dropna()
                cal[col] = {"max_normal": _f(s.max()), "week_of_max": s.idxmax() if len(s) else None,
                            "median_normal": _f(s.median()), "weeks": int(len(s)),
                            "threshold": _f(drift.calibrated_threshold(s, margin))}
            out["calibration"][ref][m] = cal
            tgt = out if ref == "seasonal" else full
            tgt["ks_stat"][m] = {f: cal[f]["threshold"] for f in c.FEATURES}
            tgt["prediction_psi"][m] = cal["prediction_psi"]["threshold"]
            tgt["error_ratio"][m] = cal["error_ratio"]["threshold"]
        runs = {k: np.stack([c.week_data_quality(md, w)[k] for w in c.weeks("validation")]).max(0) for k in DQ_CHECKS}
        out["data_quality"][m] = {k: {b: max(int(v) + 1, DQ_MIN_RUN_HOURS) for b, v in zip(md.buildings, runs[k])}
                                  for k in DQ_CHECKS}
        out["calibration"]["seasonal"][m]["data_quality"] = {
            k: {"meter_max_normal_hours": int(runs[k].max()), "buildings": len(md.buildings),
                "buildings_threshold_over_168": int((runs[k] >= 168).sum()),
                "median_building_threshold": float(np.median(np.maximum(runs[k] + 1, DQ_MIN_RUN_HOURS))),
                "buildings_at_floor": int((runs[k] + 1 <= DQ_MIN_RUN_HOURS).sum())} for k in DQ_CHECKS}
        print(f"calibrated {m} in {time.time() - t0:.0f}s", flush=True)
        del md, det
        gc.collect()
    out["full_year"] = full
    return out


def write_config(cal: dict, margin: float) -> None:
    """configs/monitoring.yaml: thresholds + how each was set. Per-building data-quality thresholds are long, so they
    go to reports/phase3/dq_thresholds.json (referenced from the yaml)."""
    REPORTS.mkdir(parents=True, exist_ok=True)
    dq_file = REPORTS / "dq_thresholds.json"
    with open(dq_file, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(cal["data_quality"], fh, indent=0, sort_keys=True)
        fh.write("\n")
    with open(REPORTS / "calibration.json", "w", encoding="utf-8", newline="\n") as fh:
        json.dump(cal["calibration"], fh, indent=1)
        fh.write("\n")
    dq_summary = {m: {k: v for k, v in cal["calibration"]["seasonal"][m]["data_quality"].items()} for m in cal["data_quality"]}

    def block(d: dict) -> str:
        return yaml.safe_dump(d, sort_keys=False, default_flow_style=False, width=120).rstrip("\n")

    text = f"""# Phase 3 drift monitoring thresholds. GENERATED by `python -m src.green_building.monitoring.run calibrate`
# ({datetime.now(timezone.utc).date()}); do not edit by hand. The numbers behind every threshold (largest and median
# value on the normal weeks, week of the largest) are in reports/phase3/calibration.json. See docs/DRIFT.md.
#
# Normal weeks = the 25 Monday-aligned weeks of 2017 H1 (validation split, 2017-01-02 .. 2017-06-25), real data, no
# induced drift. Reference = 2016 training data from the same calendar weeks +-2 weeks. 2017 H2 is never used here.

# PSI: industry rule of thumb (credit-scoring / model-risk practice): < 0.1 no meaningful shift, 0.1-0.25 moderate,
# >= 0.25 significant. NOT calibrated; used for each feature's status and the alert severity.
psi_moderate: 0.1
psi_significant: 0.25

# Calibrated thresholds = largest value on the normal weeks x (1 + margin), so no normal week alerts.
margin: {margin}

# KS statistic (max CDF gap, 0..1) per meter x feature. The p-value is not used (see monitoring/drift.py).
{block({"ks_stat": cal["ks_stat"]})}

# PSI of Model 2's t+1 h forecasts (divided by the building's 2016 mean) per meter, vs the 2016 cross-fitted forecasts.
{block({"prediction_psi": cal["prediction_psi"]})}

# Error ratio = weekly Model 2 t+1 h error / its error over the whole 2017 H2 test period (test_error below), per meter.
{block({"error_ratio": cal["error_ratio"]})}
{block({"test_error": cal["test_error"]})}

# Data quality, per building: alert when the longest run in a week reaches the building's own largest run on the
# normal weeks + 1 hour, but never below dq_min_run_hours (stuck at one non-zero value, zeros, missing). One value per meter cannot work: every meter
# has buildings with a 168-h run in some normal week (that would set the threshold to 169 h, which a week can never
# reach). Per-building values: reports/phase3/dq_thresholds.json. Summary per meter:
dq_min_run_hours: {DQ_MIN_RUN_HOURS}   # minimum run length (owner decision): without it a building complete in H1 gets 1 h
data_quality_thresholds_file: reports/phase3/dq_thresholds.json
{block({"data_quality_summary": dq_summary})}

# Same calibration against the whole of 2016 as reference (for the comparison in docs/DRIFT.md only).
{block({"full_year": cal["full_year"]})}
"""
    with open(CONFIG, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)


# ------------------------------------------------------------------ scenarios
def scenario_meter(md: c.MeterData, name: str) -> c.MeterData:
    """A copy of the real meter data with the scenario's 2017 H2 readings, weather and re-made forecasts."""
    d = SCEN_DIR / name
    man = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    s = md.copy()
    cols = {b: i for i, b in enumerate(s.buildings)}
    h2 = s.t("2017-07-01")
    r = pq.read_table(d / "meter_readings.parquet", columns=["building_id", "timestamp", "value"],
                      filters=[("meter_type", "=", md.meter)]).to_pandas()
    s.y[h2:] = np.nan
    c._wide_from_long(r, "value", s.index, cols, s.y)
    if name == "heatwave":
        w = pd.read_parquet(d / "weather_hourly.parquet", columns=["site_id", "timestamp", "airTemperature"])
        w["site_id"] = w["site_id"].astype(str)
        site_list = sorted(set(s.sites))
        p = w.pivot(index="timestamp", columns="site_id", values="airTemperature").reindex(columns=site_list)
        s.weather["airTemperature"][h2:] = p.reindex(s.index[h2:]).to_numpy(dtype="float32")
    p = pq.read_table(d / "predictions_h1.parquet", columns=["building_id", "timestamp", "xgboost"],
                      filters=[("meter_type", "=", md.meter)]).to_pandas()
    a, b = s.t(man["reran"]["from"]), s.t(man["reran"]["until"]) if man["reran"]["until"] < "2018" else len(s.index)
    for bld in p["building_id"].astype(str).unique():
        s.pred[a:b, cols[bld]] = np.nan
    c._wide_from_long(p, "xgboost", s.index, cols, s.pred)
    return s


# ------------------------------------------------------------------ alerts
def week_record(md: c.MeterData, r: dict, w: pd.Timestamp, thr: dict, dq_thr: dict, te: float, ref: str,
                none_alerts: set | None) -> tuple[dict, list[tuple]]:
    m = md.meter
    pm, ps = thr["psi_moderate"], thr["psi_significant"]
    feats, alerts, keys = [], [], []
    for f in c.FEATURES:
        v = r["features"][f]
        status = drift.psi_status(v["psi"], pm, ps)
        kt = thr["ks_stat"][m][f]
        feats.append({"name": f, "psi": _f(v["psi"]), "ks_stat": _f(v["ks_stat"]), "ks_p": _f(v["ks_p"], 6),
                      "status": status, "ks_threshold": kt})
        if kt is not None and np.isfinite(v["ks_stat"]) and v["ks_stat"] > kt:
            sev = status if status != "ok" else "moderate"
            keys.append(("data_drift", f))
            alerts.append({"type": "data_drift", "feature": f, "severity": sev,
                           "message": f"{FEATURE_LABEL[f]} has shifted from the same weeks of 2016 "
                                      f"(KS {v['ks_stat']:.2f} above {kt:.2f}; PSI {v['psi']:.2f})."
                           if ref == "seasonal" else f"{FEATURE_LABEL[f]} has shifted from 2016 (KS {v['ks_stat']:.2f})."})
    pp, pt = r["prediction_psi"], thr["prediction_psi"][m]
    if pt is not None and np.isfinite(pp) and pp > pt:
        keys.append(("prediction_drift", None))
        alerts.append({"type": "prediction_drift", "feature": None, "severity": drift.psi_status(pp, pm, ps) if pp >= pm else "moderate",
                       "message": f"Model 2's forecasts are distributed differently from the same weeks of 2016 (PSI {pp:.2f} above {pt:.2f})."})
    er, et = drift.error_ratio(r["error"], te), thr["error_ratio"][m]
    if et is not None and np.isfinite(er) and er > et:
        keys.append(("performance_drift", None))
        alerts.append({"type": "performance_drift", "feature": None, "severity": "significant" if er > 1.5 * et else "moderate",
                       "message": f"Model 2's error this week is {er:.2f} x its 2017 H2 test error (threshold {et:.2f})."})
    dq = []
    runs = c.week_data_quality(md, w)
    for k in DQ_CHECKS:
        th = dq_thr[m][k]
        for i in np.nonzero(runs[k] >= np.array([th.get(b, 10 ** 9) for b in md.buildings]))[0]:
            b = md.buildings[i]
            dq.append({"building_id": b, "check": k, "hours": int(runs[k][i]), "threshold": int(th[b])})
            keys.append(("data_quality", f"{b}:{k}"))
            alerts.append({"type": "data_quality", "feature": None, "building_id": b, "severity": "significant",
                           "message": f"{b}: {md.meter} meter {CHECK_LABEL[k]} for {int(runs[k][i])} h "
                                      f"(this building's normal maximum is {int(th[b]) - 1} h)."})
    if none_alerts is not None:
        for a_, k_ in zip(alerts, keys):
            a_["also_in_none"] = k_ in none_alerts
    a0 = md.t(w)
    rec = {"week_start": str(w.date()), "meter": m,
           "buildings_observed": int(np.isfinite(md.y[a0:a0 + 168]).any(axis=0).sum()), "features": feats, "prediction_psi": _f(pp), "error_ratio": _f(er),
           "error": _f(r["error"], 6), "data_quality": dq, "alerts": alerts}
    return rec, keys


def psi_band_fires(r: dict, thr: dict) -> dict:
    """What the PSI bands alone would flag this week (for the PSI-band rule comparison)."""
    pm, ps = thr["psi_moderate"], thr["psi_significant"]
    f = [r["features"][x]["psi"] for x in c.FEATURES]
    return {"feature_moderate": any(np.isfinite(v) and v >= pm for v in f),
            "feature_significant": any(np.isfinite(v) and v >= ps for v in f),
            "prediction_moderate": bool(np.isfinite(r["prediction_psi"]) and r["prediction_psi"] >= pm),
            "prediction_significant": bool(np.isfinite(r["prediction_psi"]) and r["prediction_psi"] >= ps)}


def summarize(windows: list[dict], start: str | None, none_err: dict[str, float]) -> dict:
    """Contract summary. For a scenario only alerts from the drift start on that do not also fire in "none" the same
    week count ("attributable"); for "none" every 2017 H2 alert counts (these are false alarms)."""
    ws = [w for w in windows if start is None and w["week_start"] >= "2017-07-01" or start is not None and w["week_start"] >= start]
    fired, first = [], None
    for w in ws:
        new = [a for a in w["alerts"] if not a.get("also_in_none", False)]
        if new and first is None:
            first = w["week_start"]
        for a in new:
            if a["type"] not in fired:
                fired.append(a["type"])
    er = [w["error_ratio"] for w in ws if w["error_ratio"] is not None]
    inc = [w["error"] / none_err[w["week_start"]] - 1 for w in ws
           if w["error"] is not None and none_err.get(w["week_start"])]
    return {"detected": first is not None, "first_alert_week": first,
            "delay_days": (pd.Timestamp(first) - pd.Timestamp(start)).days if first and start else None,
            "detectors_fired": fired, "max_error_ratio": _f(max(er)) if er else None,
            "max_error_increase_vs_none": _f(max(inc)) if inc else None}


def results(cfg: dict | None = None) -> dict:
    cfg = cfg or load_config()
    thr_all = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    dq_thr = json.loads((ROOT / thr_all["data_quality_thresholds_file"]).read_text(encoding="utf-8"))
    out = {ref: {s: {"reference": REFERENCES[ref], "scenario": s,
                     "drift_start": None if s == "none" else json.loads((SCEN_DIR / s / "manifest.json").read_text(encoding="utf-8"))["start"],
                     "windows": [], "by_meter": {}} for s in ["none", *SCENARIOS]} for ref in REFERENCES}
    for m in meters(cfg):
        t0 = time.time()
        md = c.load_meter(m, cfg)
        te = c.test_error(md)
        det = Detector()
        for ref in REFERENCES:
            thr = {"psi_moderate": thr_all["psi_moderate"], "psi_significant": thr_all["psi_significant"],
                   **({k: thr_all[k] for k in ("ks_stat", "prediction_psi", "error_ratio")} if ref == "seasonal"
                      else thr_all["full_year"])}
            med = {k: int(np.median(list(dq_thr[m][k].values()))) for k in DQ_CHECKS}
            mthr = {"psi_moderate": thr["psi_moderate"], "psi_significant": thr["psi_significant"],
                    # contract: one KS value; the per-feature thresholds actually used are in ks_stat_by_feature
                    "ks_stat": max(v for v in thr["ks_stat"][m].values() if v is not None),
                    "ks_stat_by_feature": thr["ks_stat"][m], "prediction_psi": thr["prediction_psi"][m],
                    "error_ratio": thr["error_ratio"][m],
                    # contract: one value per check; thresholds are per building (median shown, each data_quality
                    # entry carries its building's threshold)
                    "stuck_hours": med["stuck_value"], "zero_run_hours": med["zero_run"],
                    "missing_run_hours": med["missing_run"], "data_quality_per_building": True}
            none_keys: dict[str, set] = {}
            none_err: dict[str, float] = {}
            for s in ["none", *SCENARIOS]:
                smd = md if s == "none" else scenario_meter(md, s)
                wins = c.weeks("validation") + c.weeks("test") if s == "none" else c.weeks("test")
                recs = []
                for w in wins:
                    r = det.week(smd, w, ref)
                    rec, keys = week_record(smd, r, w, thr, dq_thr, te, ref, None if s == "none" else none_keys.get(str(w.date()), set()))
                    if s == "none":
                        none_keys[str(w.date())] = set(keys)
                        none_err[str(w.date())] = rec["error"]
                    rec["psi_band"] = psi_band_fires(r, thr)
                    recs.append(rec)
                sc = out[ref][s]
                sc["windows"] += recs
                sc["by_meter"][m] = {"summary": summarize(recs, sc["drift_start"], none_err), "thresholds": mthr}
                if s != "none":
                    del smd
                    gc.collect()
        print(f"results {m} in {time.time() - t0:.0f}s", flush=True)
        del md, det
        gc.collect()
    return out


def _strip_internal(sc: dict) -> dict:
    """The served file: contract fields + documented extras (ks_threshold, threshold, also_in_none, error, by_meter)."""
    wins = []
    for w in sc["windows"]:
        w = dict(w)
        w.pop("psi_band", None)
        wins.append(w)
    return {**sc, "windows": wins}


def write_results(res: dict) -> None:
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    served = {"generated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "contract": "docs/DRIFT.md#contract", "thresholds_config": "configs/monitoring.yaml",
              "scenarios": {s: _strip_internal(v) for s, v in res["seasonal"].items()}}
    with open(RESULTS, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(served, fh, separators=(",", ":"))
    REPORTS.mkdir(parents=True, exist_ok=True)
    with open(REPORTS / "drift_summary.json", "w", encoding="utf-8", newline="\n") as fh:
        json.dump({**report(res), "affected_series_error": affected_error()}, fh, indent=1)
        fh.write("\n")


# ------------------------------------------------------------------ Model 2 on the affected series
def affected_error(cfg: dict | None = None) -> dict:
    """Model 2's error on the series a scenario changed, drift period only: median per-building nMAE on the drifted
    copy vs on the real data (same buildings, same period), and the same for the first drift week. The pooled
    weekly error ratio hides a drift that touches 10 % of buildings, so this is the honest 'error increase'."""
    cfg = cfg or load_config()
    out: dict = {}

    def nmae(f: pd.DataFrame) -> float:
        f = f.dropna(subset=["actual", "xgboost"])
        g = f.assign(e=(f["xgboost"].astype("float64") - f["actual"]).abs()).groupby("building_id", observed=True)
        r = g["e"].mean() / g["actual"].mean()
        r = r[(g.size() >= c.MIN_ERROR_ROWS) & np.isfinite(r)]
        return float(r.median()) if len(r) else float("nan")

    for s in SCENARIOS:
        man = json.loads((SCEN_DIR / s / "manifest.json").read_text(encoding="utf-8"))
        start = pd.Timestamp(man["start"])
        end = pd.Timestamp(man["end"]) if man.get("end") else pd.Timestamp("2018-01-01")
        out[s] = {}
        for m, ids in man["affected"].items():
            if not ids:
                continue
            scen = pq.read_table(SCEN_DIR / s / "predictions_h1.parquet", columns=["building_id", "timestamp", "actual", "xgboost"],
                                 filters=[("meter_type", "=", m), ("building_id", "in", ids)]).to_pandas()
            real = pq.read_table(c.prediction_file(m, 1, cfg), columns=["building_id", "timestamp", "actual", "xgboost"],
                                 filters=[("building_id", "in", ids), ("timestamp", ">=", start), ("timestamp", "<", end)]).to_pandas()
            real["building_id"] = real["building_id"].astype(str)
            res = {"series": len(ids)}
            for label, (a, b) in {"drift_period": (start, end), "first_week": (start, start + pd.Timedelta(days=7))}.items():
                sw = scen[(scen["timestamp"] >= a) & (scen["timestamp"] < b)]
                rw = real[(real["timestamp"] >= a) & (real["timestamp"] < b)]
                e_s, e_r = nmae(sw), nmae(rw)
                res[label] = {"nmae_drifted": _f(e_s), "nmae_real": _f(e_r),
                              "increase": _f(e_s / e_r - 1) if np.isfinite(e_s) and np.isfinite(e_r) and e_r > 0 else None}
            out[s][m] = res
    return out


# ------------------------------------------------------------------ report
def report(res: dict) -> dict:
    """False alarms per detector on the normal weeks, scenario outcomes, both references and both alert rules."""
    out: dict = {}
    for ref, scs in res.items():
        r: dict = {"false_alarms": {}, "scenarios": {}}
        for split, (lo, hi) in {"validation_H1_calibration": ("2017-01-01", "2017-07-01"),
                                "test_H2_headline": ("2017-07-01", "2018-01-01")}.items():
            ws = [w for w in scs["none"]["windows"] if lo <= w["week_start"] < hi]
            fa: dict = {}
            for m in sorted({w["meter"] for w in ws}):
                mw = [w for w in ws if w["meter"] == m]
                n = len(mw)
                cnt = {t: sum(any(a["type"] == t for a in w["alerts"]) for w in mw)
                       for t in ("data_drift", "prediction_drift", "performance_drift", "data_quality")}
                fa[m] = {"weeks": n, **{f"{t}_weeks": v for t, v in cnt.items()},
                         "data_quality_alerts": sum(sum(a["type"] == "data_quality" for a in w["alerts"]) for w in mw),
                         "data_quality_buildings": len({a["building_id"] for w in mw for a in w["alerts"] if a["type"] == "data_quality"}),
                         "data_quality_building_weeks": sum(len({a["building_id"] for a in w["alerts"] if a["type"] == "data_quality"}) for w in mw),
                         "building_weeks_observed": sum(w["buildings_observed"] for w in mw),
                         "psi_band_rule": {k: sum(w["psi_band"][k] for w in mw) for k in mw[0]["psi_band"]} if mw else {}}
            r["false_alarms"][split] = fa
        for s, sc in scs.items():
            r["scenarios"][s] = {"drift_start": sc["drift_start"],
                                 "by_meter": {m: v["summary"] for m, v in sc["by_meter"].items()}}
            if s == "sensor_fault":
                man = json.loads((SCEN_DIR / s / "manifest.json").read_text(encoding="utf-8"))
                hits = {}
                for m, bs in man["affected"].items():
                    for b in bs:
                        ws = [w for w in sc["windows"] if w["meter"] == m]
                        hits[f"{m}:{b}"] = [{"week": w["week_start"], "check": d["check"], "hours": d["hours"],
                                              "threshold": d["threshold"]} for w in ws for d in w["data_quality"] if d["building_id"] == b]
                r["scenarios"][s]["faulty_building_data_quality"] = hits
        out[ref] = r
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["calibrate", "results"])
    ap.add_argument("--margin", type=float, default=0.05)
    a = ap.parse_args(argv)
    if a.step == "calibrate":
        write_config(calibrate(margin=a.margin), a.margin)
    else:
        write_results(results())
    return 0


if __name__ == "__main__":
    sys.exit(main())
