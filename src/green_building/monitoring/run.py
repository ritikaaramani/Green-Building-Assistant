"""Phase 3 drift: compute every detector once, calibrate on 2017 H1, compare calibration rules, write results.

    python -m src.green_building.monitoring.run [--rule B] [--margin 0.05]

One pass per meter computes all detector values for "none" (real 2017 data: 25 H1 + 26 H2 weeks) and the four
induced scenarios (26 H2 weeks each). Thresholds come from the 25 normal H1 weeks only, under two rules:

  rule A = largest normal H1 value x (1 + margin)          (no H1 week alerts)
  rule B = second-largest normal H1 value x (1 + margin)   (one outlier H1 week does not set the threshold)

Both rules are applied to the same values; reports/phase3/drift_summary.json compares them (scenarios detected,
delays, false alarms on the real H2 weeks), and the rule given by --rule (configs/monitoring.yaml `rule`) is used for
configs/monitoring.yaml and data/monitoring/drift_results.json. H2 is never used to set a threshold.

Detectors
* pooled per meter: KS statistic per input feature, prediction PSI, error ratio (median per-building nMAE / H2 test);
  PSI per feature with the 0.1 / 0.25 bands sets status and severity only;
* per building: data quality (stuck / zero / missing runs, never below 24 h), level (log of weekly mean vs the same
  2016 weeks +-2), schedule (weekend/weekday ratio minus the same ratio in 2016), error (own weekly nMAE / own H1 nMAE);
* portfolio: more than N buildings of a meter fire the same per-building check in one week (N from the H1 counts).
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
BUILDING_CHECKS = {"level": "data_drift", "schedule": "data_drift", "error": "performance_drift"}
TWO_SIDED = {"level", "schedule"}
MIN_CAL_WEEKS = 10      # a per-building threshold needs >= 10 valid normal weeks, else the building is not monitored
RULES = {"A": "largest normal 2017 H1 week + margin", "B": "second-largest normal 2017 H1 week + margin"}
REFERENCES = {"seasonal": "2016 train, same calendar weeks ±2", "full_year": "2016 train, whole year"}
FEATURE_LABEL = {"airTemperature": "Air temperature", "dewTemperature": "Dew point", "windSpeed": "Wind speed",
                 "cloudCoverage": "Cloud cover", "consumption": "Consumption", "lag_1h": "Consumption 1 h earlier",
                 "lag_24h": "Consumption 24 h earlier", "lag_168h": "Consumption 1 week earlier", "hour": "Hour of day",
                 "day_of_week": "Day of week"}
CHECK_LABEL = {"stuck_value": "stuck at one value", "zero_run": "reading zero", "missing_run": "missing"}
SITE_FEATURES = c.WEATHER_FEATURES   # site-level weather drift: one KS per site and feature, shared by every meter there
DEAD_MIN_HOURS = int(np.floor(drift.DEAD_SHARE * 168)) + 1   # 152 of 168 h zero or missing = dead meter (fixed rule)
ACTIONS = ["check_meter", "monitor", "investigate_building", "retrain_candidate"]
RETRAIN_WEEKS = 2       # the meter's pooled error-ratio alert in 2 consecutive weeks = a model problem
INVESTIGATE_WEEKS = 3   # a per-building level/schedule/error alert in 3 consecutive weeks = one building changed


def _f(x, nd: int = 4):
    return None if x is None or not np.isfinite(x) else round(float(x), nd)


def _h(a: np.ndarray) -> str:
    return hashlib.blake2b(np.ascontiguousarray(a).view(np.uint8), digest_size=16).hexdigest()


class Detector:
    """Pooled detectors for one week, memoised on the window's values (scenarios leave most features unchanged)."""

    def __init__(self):
        self.ref_cache = c.RefCache(maxsize=len(c.FEATURES) * 60)
        self.memo: dict = {}

    def week(self, md: c.MeterData, w: pd.Timestamp, reference: str) -> dict:
        a = md.t(w)
        ra, rb = c.reference_span(md, w, reference)
        out = {"features": {}}
        for f in c.FEATURES:
            cur = c.feature_values(md, f, a, a + 168)
            k = (md.meter, f, w, reference, _h(cur))
            if k not in self.memo:
                ref, edges = c._reference(md, f, ra, rb, self.ref_cache)
                stat, p = drift.ks(ref, cur)
                self.memo[k] = {"psi": drift.psi(ref, cur, edges=edges), "ks_stat": stat, "ks_p": p}
            out["features"][f] = self.memo[k]
        ref, edges = c._reference(md, "__prediction__", ra, rb, self.ref_cache)
        out["prediction_psi"] = drift.psi(ref, c.prediction_values(md, a, a + 168), edges=edges)
        out["error"] = c.window_error(md, a, a + 168)
        return out


# ------------------------------------------------------------------ scenario data
def manifest(name: str) -> dict:
    return json.loads((SCEN_DIR / name / "manifest.json").read_text(encoding="utf-8"))


def scenario_meter(md: c.MeterData, name: str) -> c.MeterData:
    """A copy of the real meter data with the scenario's 2017 H2 readings, weather and re-made forecasts."""
    d = SCEN_DIR / name
    man = manifest(name)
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
        p = w.pivot(index="timestamp", columns="site_id", values="airTemperature").reindex(columns=sorted(set(s.sites)))
        s.weather["airTemperature"][h2:] = p.reindex(s.index[h2:]).to_numpy(dtype="float32")
    p = pq.read_table(d / "predictions_h1.parquet", columns=["building_id", "timestamp", "xgboost"],
                      filters=[("meter_type", "=", md.meter)]).to_pandas()
    a = s.t(man["reran"]["from"])
    b = s.t(man["reran"]["until"]) if man["reran"]["until"] < "2018" else len(s.index)
    for bld in p["building_id"].astype(str).unique():
        s.pred[a:b, cols[bld]] = np.nan
    c._wide_from_long(p, "xgboost", s.index, cols, s.pred)
    return s


def add_building_means(allvals: dict, cfg: dict) -> None:
    """Values cached before 2026-11-27 lack week_mean/ref_mean; compute them with the same code (readings only)."""
    for m, v in allvals.items():
        if all("week_mean" in wk["bld"] for sc in v["scenarios"].values() for wk in sc.values()):
            continue
        t0 = time.time()
        md = c.load_meter(m, cfg)
        for s, sc in v["scenarios"].items():
            smd = md if s == "none" else scenario_meter(md, s)
            for w, wk in sc.items():
                wk["bld"]["week_mean"], wk["bld"]["ref_mean"] = c.building_means(smd, pd.Timestamp(w))
            if s != "none":
                del smd
                gc.collect()
        del md
        gc.collect()
        print(f"weekly means {m} in {time.time() - t0:.0f}s", flush=True)


# ------------------------------------------------------------------ energy impact (ranking for the dashboard)
TOP_N = 10
# DATA_CARD: electricity and solar are kWh; the others are the meter's native unit (kWh at some sites only)
ENERGY_UNIT = {"electricity": "kWh", "solar": "kWh"}


def energy_impact(week_mean: float, ref_mean: float) -> tuple[float | None, str | None]:
    """One building-week's energy at stake, in the meter's own unit per week (never summed across meters):
    * "change": |this week's use - the same 2016 weeks' use| (both observed on >= 50 % of hours);
    * "unmeasured": the 2016 reference use, when this week has too few readings for a mean (dead or missing meter:
      that energy is no longer measured; missing hours are not read as zero);
    * None when the building has no reference."""
    if np.isfinite(week_mean) and np.isfinite(ref_mean):
        return float(abs(week_mean - ref_mean) * 168), "change"
    if np.isfinite(ref_mean):
        return float(ref_mean * 168), "unmeasured"
    return None, None


def rank_by_energy(m: str, buildings: list[str], bld: dict, alerts: list[dict]) -> list[dict]:
    """Set energy_impact / energy_impact_basis / energy_impact_rank on every building alert of one meter-week and
    return the TOP_N buildings (one row per building, all its checks), largest impact first."""
    idx = {b: i for i, b in enumerate(buildings)}
    per = {}
    for a in alerts:
        if a.get("scope") != "building":
            continue
        b = a["building_id"]
        if b not in per:
            i = idx[b]
            per[b] = energy_impact(float(bld["week_mean"][i]), float(bld["ref_mean"][i]))
        imp, basis = per[b]
        a["energy_impact"], a["energy_impact_basis"] = _f(imp, 1) if imp is not None else None, basis
    order = sorted((b for b in per if per[b][0] is not None), key=lambda b: (-per[b][0], b))
    rank = {b: r + 1 for r, b in enumerate(order)}
    for a in alerts:
        if a.get("scope") == "building":
            a["energy_impact_rank"] = rank.get(a["building_id"])
    top = []
    for b in order[:TOP_N]:
        mine = [a for a in alerts if a.get("scope") == "building" and a["building_id"] == b]
        top.append({"rank": rank[b], "building_id": b, "energy_impact": _f(per[b][0], 1), "energy_impact_basis": per[b][1],
                    "checks": sorted({a["check"] for a in mine}),
                    "recommended_actions": sorted({a["recommended_action"] for a in mine if a.get("recommended_action")})})
    return top


# ------------------------------------------------------------------ values (computed once)
def meter_values(m: str, cfg: dict) -> dict:
    """All detector values of one meter: {scenario: {week_start: {"seasonal", "full_year", "bld", "observed"}}}."""
    md = c.load_meter(m, cfg)
    h1 = c.h1_building_nmae(md)
    det = Detector()
    out = {"buildings": list(md.buildings), "sites": [str(s) for s in md.sites], "test_error": c.test_error(md),
           "h1_nmae": [float(x) for x in h1], "scenarios": {}}
    for s in ["none", *SCENARIOS]:
        smd = md if s == "none" else scenario_meter(md, s)
        wins = c.weeks("validation") + c.weeks("test") if s == "none" else c.weeks("test")
        wv = {}
        for w in wins:
            a = smd.t(w)
            wv[str(w.date())] = {"seasonal": det.week(smd, w, "seasonal"), "full_year": det.week(smd, w, "full_year"),
                                 "bld": c.building_week(smd, w, h1),
                                 "observed": int(np.isfinite(smd.y[a:a + 168]).any(axis=0).sum())}
        out["scenarios"][s] = wv
        if s != "none":
            del smd
            gc.collect()
    del md, det
    gc.collect()
    return out


def site_values(cfg: dict) -> dict:
    """Weekly KS per site and weather feature for the real data (2017 H1 + H2) and each scenario's weather copy (H2)."""
    sw = c.load_site_weather(cfg)
    out = {"sites": sw.sites, "scenarios": {"none": {str(w.date()): c.site_week(sw, w)
                                                     for w in c.weeks("validation") + c.weeks("test")}}}
    h2 = sw.t("2017-07-01")
    for s in SCENARIOS:
        f = pd.read_parquet(SCEN_DIR / s / "weather_hourly.parquet", columns=["site_id", "timestamp", *SITE_FEATURES])
        scen = c.site_weather(f)
        cp = c.SiteWeather(sw.index, sw.sites, {k: v.copy() for k, v in sw.weather.items()})
        cols = [scen.sites.index(x) if x in scen.sites else None for x in sw.sites]
        for k in SITE_FEATURES:
            for j, jj in enumerate(cols):
                cp.weather[k][h2:, j] = scen.weather[k][h2:, jj] if jj is not None else np.nan
        out["scenarios"][s] = {str(w.date()): c.site_week(cp, w) for w in c.weeks("test")}
    return out


def calibrate_sites(sv: dict, rule: str, margin: float) -> dict:
    """Site weather thresholds {site: {feature: KS threshold}} from the 25 normal 2017 H1 weeks (same rule as the rest)."""
    h1 = [v for w, v in sv["scenarios"]["none"].items() if w < "2017-07-01"]
    return {s: {f: _f(rule_value([v[s][f] for v in h1], rule, margin)) for f in SITE_FEATURES} for s in sv["sites"]}


def attach_sites(allvals: dict, sv: dict, thr: dict, site_thr: dict) -> None:
    """Site weather values go into every meter-week (a site alert applies to every meter at that site); each meter
    gets the thresholds of the sites where it has buildings."""
    for m, vals in allvals.items():
        msites = sorted(set(vals["sites"]))
        for s, wks in vals["scenarios"].items():
            for w, wk in wks.items():
                wk["site"] = sv["scenarios"][s][w]
        for r in thr:
            thr[r][m]["site"] = {x: site_thr[r][x] for x in msites if x in site_thr[r]}


# ------------------------------------------------------------------ calibration rules
def rule_value(values, rule: str, margin: float) -> float:
    """Rule A: largest x (1 + margin); rule B: second-largest x (1 + margin). NaN without enough values."""
    v = np.sort(np.asarray([x for x in values if x is not None and np.isfinite(x)], dtype="float64"))
    need = 1 if rule == "A" else 2
    if v.size < need:
        return float("nan")
    return float(v[-need] * (1 + margin))


def _stat(check: str, x: np.ndarray) -> np.ndarray:
    return np.abs(x) if check in TWO_SIDED else x


def calibrate(vals: dict, rule: str, margin: float) -> dict:
    """Thresholds of one meter under `rule`, from the 25 normal H1 weeks of "none" only."""
    h1 = [v for w, v in vals["scenarios"]["none"].items() if w < "2017-07-01"]
    te = vals["test_error"]
    out: dict = {}
    for ref in REFERENCES:
        out[ref] = {"ks_stat": {f: _f(rule_value([v[ref]["features"][f]["ks_stat"] for v in h1], rule, margin))
                                for f in c.FEATURES},
                    "prediction_psi": _f(rule_value([v[ref]["prediction_psi"] for v in h1], rule, margin)),
                    "error_ratio": _f(rule_value([drift.error_ratio(v[ref]["error"], te) for v in h1], rule, margin))}
    weeks_bld = [v["bld"] for v in h1]
    bld = building_thresholds(weeks_bld, rule, margin)
    out["building"] = bld
    # Portfolio: how many buildings fire each check in a normal week, counted leave-one-week-out (week i against
    # per-building thresholds calibrated on the other 24 weeks). Counting in-sample would always give 0 under rule A
    # (every building's threshold sits above all its own calibration weeks), so N = 0 and one building would alert.
    loo = [building_thresholds(weeks_bld[:i] + weeks_bld[i + 1:], rule, margin) for i in range(len(weeks_bld))]
    counts = {k: [int(_fires(k, weeks_bld[i], loo[i]).sum()) for i in range(len(weeks_bld))]
              for k in [*BUILDING_CHECKS, "data_quality"]}
    out["portfolio"] = {k: int(rule_value(cnt, rule, 0.0)) for k, cnt in counts.items()}
    out["portfolio_h1_counts"] = counts
    return out


def building_thresholds(weeks_bld: list[dict], rule: str, margin: float) -> dict:
    """Per-building thresholds from a list of normal weeks' per-building values (arrays over the meter's buildings)."""
    bld = {}
    for k in DQ_CHECKS:
        runs = np.sort(np.stack([v[k] for v in weeks_bld]), axis=0)
        base = runs[-1] if rule == "A" else runs[-2]
        bld[k] = np.maximum(base + 1, DQ_MIN_RUN_HOURS).astype(float)
    for k in BUILDING_CHECKS:
        x = _stat(k, np.stack([v[k] for v in weeks_bld]))
        n = np.isfinite(x).sum(0)
        xs = np.sort(np.where(np.isfinite(x), x, -np.inf), axis=0)
        base = xs[-1] if rule == "A" else xs[-2]
        with np.errstate(invalid="ignore"):
            bld[k] = np.where((n >= MIN_CAL_WEEKS) & np.isfinite(base), base * (1 + margin), np.nan)
    return bld


def _fires(check: str, bv: dict, bt: dict) -> np.ndarray:
    """Boolean per building: the per-building check fires this week."""
    with np.errstate(invalid="ignore"):
        if check == "data_quality":
            return np.any([bv[k] >= bt[k] for k in DQ_CHECKS], axis=0)
        x = _stat(check, bv[check])
        return np.isfinite(x) & np.isfinite(bt[check]) & (x > bt[check])


# ------------------------------------------------------------------ alerts
def week_alerts(m: str, buildings: list[str], wk: dict, thr: dict, te: float, ref: str = "seasonal") -> list[dict]:
    """All alerts of one meter-week under the given thresholds (each with a `key` used for attribution)."""
    pm, ps = 0.1, 0.25
    p, t = wk[ref], thr[ref]
    alerts = []
    for f in c.FEATURES:
        v, kt = p["features"][f], t["ks_stat"][f]
        if kt is not None and np.isfinite(v["ks_stat"]) and v["ks_stat"] > kt:
            st = drift.psi_status(v["psi"], pm, ps)
            alerts.append({"type": "data_drift", "scope": "meter", "feature": f, "severity": st if st != "ok" else "moderate",
                           "message": f"{FEATURE_LABEL[f]} has shifted from the same weeks of 2016 (KS {v['ks_stat']:.2f} "
                                      f"above {kt:.2f}; PSI {v['psi']:.2f}).", "key": ("ks", f)})
    pp, pt = p["prediction_psi"], t["prediction_psi"]
    if pt is not None and np.isfinite(pp) and pp > pt:
        alerts.append({"type": "prediction_drift", "scope": "meter", "feature": None,
                       "severity": drift.psi_status(pp, pm, ps) if pp >= pm else "moderate",
                       "message": f"Model 2's forecasts differ from the same weeks of 2016 (PSI {pp:.2f} above {pt:.2f}).",
                       "key": ("prediction", None)})
    er, et = drift.error_ratio(p["error"], te), t["error_ratio"]
    if et is not None and np.isfinite(er) and er > et:
        alerts.append({"type": "performance_drift", "scope": "meter", "feature": None,
                       "severity": "significant" if er > 1.5 * et else "moderate",
                       "message": f"Model 2's median error this week is {er:.2f} x its 2017 H2 test error (threshold {et:.2f}).",
                       "key": ("error_ratio", None)})
    if ref != "seasonal":
        return alerts
    for site, ft in sorted(thr.get("site", {}).items()):
        sv = wk.get("site", {}).get(site, {})
        for f, kt in ft.items():
            v = sv.get(f)
            if kt is not None and v is not None and np.isfinite(v) and v > kt:
                alerts.append({"type": "data_drift", "scope": "site", "check": "site_weather", "site_id": site, "feature": f,
                               "severity": "moderate", "value": _f(v), "threshold": _f(kt),
                               "message": f"Site {site}: {FEATURE_LABEL[f].lower()} has shifted from the same weeks of 2016 "
                                          f"(KS {v:.2f} above {kt:.2f}); applies to every {m} building at the site.",
                               "key": ("site", site, f)})
    bv, bt = wk["bld"], thr["building"]
    if "dead_hours" in bv:
        for i in np.nonzero(drift.is_dead(bv["dead_hours"], 168))[0]:
            b, n = buildings[i], int(bv["dead_hours"][i])
            alerts.append({"type": "data_quality", "scope": "building", "check": "dead_meter", "building_id": b, "feature": None,
                           "severity": "significant", "value": n, "threshold": DEAD_MIN_HOURS,
                           "message": f"{b}: dead meter, zero or missing in {n} of 168 hours (more than 90 %).",
                           "key": ("dq", "dead_meter", b)})
    for k in DQ_CHECKS:
        for i in np.nonzero(bv[k] >= bt[k])[0]:
            b = buildings[i]
            alerts.append({"type": "data_quality", "scope": "building", "check": k, "building_id": b, "feature": None,
                           "severity": "significant", "value": int(bv[k][i]), "threshold": int(bt[k][i]),
                           "message": f"{b}: {CHECK_LABEL[k]} for {int(bv[k][i])} h (threshold {int(bt[k][i])} h).",
                           "key": ("dq", k, b)})
    for k, typ in BUILDING_CHECKS.items():
        fire = _fires(k, bv, bt)
        for i in np.nonzero(fire)[0]:
            b, x = buildings[i], float(bv[k][i])
            if k == "level":
                msg = f"{b}: weekly use {np.exp(x):.2f} x the same weeks of 2016 (threshold x{np.exp(bt[k][i]):.2f} or /{np.exp(bt[k][i]):.2f})."
            elif k == "schedule":
                msg = f"{b}: weekend/weekday ratio changed by {x:+.2f} vs the same weeks of 2016 (threshold ±{bt[k][i]:.2f})."
            else:
                msg = f"{b}: Model 2's error this week is {x:.2f} x this building's 2017 H1 error (threshold {bt[k][i]:.2f})."
            alerts.append({"type": typ, "scope": "building", "check": k, "building_id": b, "feature": None,
                           "severity": "moderate", "value": _f(x), "threshold": _f(float(bt[k][i])), "message": msg,
                           "key": ("bld", k, b)})
    for k in [*BUILDING_CHECKS, "data_quality"]:
        n, nt = int(_fires(k, bv, bt).sum()), thr["portfolio"][k]
        if n > nt:
            typ = "data_quality" if k == "data_quality" else BUILDING_CHECKS[k]
            alerts.append({"type": typ, "scope": "portfolio", "check": k, "feature": None, "severity": "significant",
                           "value": n, "threshold": nt,
                           "message": f"{n} {m} buildings fire the {k.replace('_', ' ')} check this week (normal at most {nt}).",
                           "key": ("portfolio", k)})
    return alerts


# ------------------------------------------------------------------ evaluation of one rule
def evaluate(allvals: dict, thr: dict, ref: str = "seasonal") -> dict:
    """Alerts for every scenario/meter/week + attribution against "none"."""
    out: dict = {}
    for m, vals in allvals.items():
        te = vals["test_error"]
        none_keys = {}
        out[m] = {}
        for s in ["none", *SCENARIOS]:
            recs = {}
            for w, wk in vals["scenarios"][s].items():
                al = week_alerts(m, vals["buildings"], wk, thr[m], te, ref)
                if s == "none":
                    none_keys[w] = {tuple(a["key"]) for a in al}
                else:
                    for a in al:
                        a["also_in_none"] = tuple(a["key"]) in none_keys.get(w, set())
                recs[w] = al
            assign_actions(recs)
            out[m][s] = recs
    return out


def recommended_action(a: dict, streak: int) -> str:
    """Action for one alert; `streak` = consecutive weekly windows (this one included) in which the same alert fired.
    check_meter: data-quality alerts (stuck / zero / missing runs, dead meter): the measurement is suspect.
    retrain_candidate: the meter's pooled error-ratio alert in RETRAIN_WEEKS consecutive weeks: Model 2, which is
    shared by every building of the meter, is worse than in every normal week, twice in a row (a model problem).
    investigate_building: one building's level / schedule / own-error alert in INVESTIGATE_WEEKS consecutive weeks: the
    building changed lastingly (an operational question for that building, not a reason to retrain the meter's model).
    monitor: everything else (input and site weather drift, prediction PSI, shorter streaks, portfolio counts)."""
    if a["type"] == "data_quality":
        return "check_meter"
    if a["scope"] == "meter" and a["type"] == "performance_drift" and streak >= RETRAIN_WEEKS:
        return "retrain_candidate"
    if a["scope"] == "building" and a.get("check") in BUILDING_CHECKS and streak >= INVESTIGATE_WEEKS:
        return "investigate_building"
    return "monitor"


def assign_actions(recs: dict) -> None:
    """Set `recommended_action` on every alert of one meter-scenario ({week: alerts}); the streak counts the previous
    weekly windows with the same alert key, without a gap."""
    keys = {w: {tuple(a["key"]) for a in al} for w, al in recs.items()}
    depth = max(RETRAIN_WEEKS, INVESTIGATE_WEEKS)
    for w, al in recs.items():
        prev = [str((pd.Timestamp(w) - pd.Timedelta(days=7 * k)).date()) for k in range(1, depth)]
        for a in al:
            k = tuple(a["key"])
            streak = 1
            for p in prev:
                if k not in keys.get(p, ()):
                    break
                streak += 1
            a["recommended_action"] = recommended_action(a, streak)


def drift_period(s: str) -> tuple[str, str]:
    man = manifest(s)
    return man["start"], man.get("end") or "2018-01-01"


def summary(m: str, s: str, alerts: dict, allvals: dict) -> dict:
    """Contract summary of one scenario + meter (attributable alerts only for scenarios; H2 alerts for none)."""
    start = None if s == "none" else manifest(s)["start"]
    lo = start or "2017-07-01"
    fired, checks, first = [], [], None
    for w in sorted(alerts):
        if w < lo:
            continue
        new = [a for a in alerts[w] if not a.get("also_in_none", False)]
        if new and first is None:
            first = w
        for a in new:
            if a["type"] not in fired:
                fired.append(a["type"])
            ck = f"{a['scope']}:{a.get('check') or a.get('feature') or a['type']}"
            if ck not in checks:
                checks.append(ck)
    te = allvals[m]["test_error"]
    wk = allvals[m]["scenarios"][s]
    er = [drift.error_ratio(wk[w]["seasonal"]["error"], te) for w in wk if w >= lo]
    er = [x for x in er if np.isfinite(x)]
    base = allvals[m]["scenarios"]["none"]
    inc = [wk[w]["seasonal"]["error"] / base[w]["seasonal"]["error"] - 1 for w in wk
           if w >= lo and np.isfinite(wk[w]["seasonal"]["error"]) and base[w]["seasonal"]["error"]]
    return {"detected": first is not None, "first_alert_week": first,
            "delay_days": (pd.Timestamp(first) - pd.Timestamp(start)).days if first and start else None,
            "detectors_fired": fired, "checks_fired": checks, "max_error_ratio": _f(max(er)) if er else None,
            "max_error_increase_vs_none": _f(max(inc)) if inc else None}


DETECTOR_OF = {("ks",): "ks", ("prediction",): "prediction_psi", ("error_ratio",): "error_ratio", ("dq",): "data_quality",
               ("bld", "level"): "building_level", ("bld", "schedule"): "building_schedule", ("bld", "error"): "building_error",
               ("portfolio",): "portfolio", ("site",): "site_weather", ("dq", "dead_meter"): "dead_meter"}


def detector(key: tuple) -> str:
    return DETECTOR_OF.get(key[:2], DETECTOR_OF.get(key[:1], key[0]))


def outcome(alerts: dict, allvals: dict) -> dict:
    """Per meter: false alarms (H1 and real H2) per detector and each scenario's detection (overall and per detector)."""
    res: dict = {}
    dets = ["ks", "prediction_psi", "error_ratio", "data_quality", "building_level", "building_schedule", "building_error",
            "portfolio", "site_weather", "dead_meter"]
    for m in alerts:
        r: dict = {"false_alarms": {}, "scenarios": {}}
        for split, (lo, hi) in {"H1_calibration": ("2017-01-01", "2017-07-01"), "H2_headline": ("2017-07-01", "2018-01-01")}.items():
            ws = {w: a for w, a in alerts[m]["none"].items() if lo <= w < hi}
            fa = {"weeks": len(ws), "building_weeks_observed": sum(allvals[m]["scenarios"]["none"][w]["observed"] for w in ws)}
            for d in dets:
                fa[f"{d}_weeks"] = sum(any(detector(tuple(x["key"])) == d for x in a) for a in ws.values())
                if d in ("data_quality", "building_level", "building_schedule", "building_error", "dead_meter"):
                    fa[f"{d}_building_weeks"] = sum(len({x["building_id"] for x in a if detector(tuple(x["key"])) == d}) for a in ws.values())
            fa["site_weather_site_weeks"] = sum(len({x["site_id"] for x in a if x["scope"] == "site"}) for a in ws.values())
            for act in ACTIONS:
                fa[f"{act}_weeks"] = sum(any(x.get("recommended_action") == act for x in a) for a in ws.values())
                fa[f"{act}_alerts"] = sum(x.get("recommended_action") == act for a in ws.values() for x in a)
            r["false_alarms"][split] = fa
        for s in SCENARIOS:
            sm = summary(m, s, alerts[m][s], allvals)
            per = {}
            for d in dets:
                first = next((w for w in sorted(alerts[m][s]) if w >= manifest(s)["start"] and
                              any(detector(tuple(x["key"])) == d and not x["also_in_none"] for x in alerts[m][s][w])), None)
                per[d] = None if first is None else (pd.Timestamp(first) - pd.Timestamp(manifest(s)["start"])).days
            st = manifest(s)["start"]
            acts = {}
            for act in ACTIONS:   # attributable alerts (not also in the real data that week) from the drift start on
                hits = {w: [x for x in alerts[m][s][w] if x.get("recommended_action") == act and not x["also_in_none"]]
                        for w in sorted(alerts[m][s]) if w >= st}
                first = next((w for w, h in hits.items() if h), None)
                acts[act] = {"first_days": None if first is None else (pd.Timestamp(first) - pd.Timestamp(st)).days,
                             "weeks": sum(bool(h) for h in hits.values()), "alerts": sum(len(h) for h in hits.values()),
                             "buildings": len({x["building_id"] for h in hits.values() for x in h if x.get("building_id")})}
            r["scenarios"][s] = {**sm, "delay_by_detector": per, "actions": acts,
                                 "first_retrain_candidate_days": acts["retrain_candidate"]["first_days"]}
        res[m] = r
    return res


def building_catches(alerts: dict, allvals: dict) -> dict:
    """Per scenario/meter/per-building check: affected series caught (attributable alert in the drift period) and
    unaffected buildings alerting in the same weeks."""
    out: dict = {}
    for s in SCENARIOS:
        man = manifest(s)
        lo, hi = drift_period(s)
        out[s] = {}
        for m in alerts:
            aff = set(man["affected"].get(m, []))
            if not aff:
                continue
            bl = set(allvals[m]["buildings"])
            row = {"affected": len(aff), "unaffected": len(bl - aff)}
            period = [w for w in alerts[m][s] if lo <= w < hi]
            for d in ["data_quality", "dead_meter", "building_level", "building_schedule", "building_error", "any_building_check"]:
                caught, other, delays, aff_any = set(), set(), {}, set()
                wk_aff, wk_un = [], []
                for w in period:
                    fired_w = set()
                    for a in alerts[m][s][w]:
                        dd = detector(tuple(a["key"]))
                        if a["scope"] != "building" or (d != "any_building_check" and dd != d):
                            continue
                        b = a["building_id"]
                        fired_w.add(b)
                        if b in aff:
                            aff_any.add(b)
                            if not a["also_in_none"]:
                                caught.add(b)
                                delays.setdefault(b, (pd.Timestamp(w) - pd.Timestamp(lo)).days)
                        else:
                            other.add(b)
                    wk_aff.append(len(fired_w & aff) / len(aff))
                    if bl - aff:
                        wk_un.append(len(fired_w - aff) / len(bl - aff))
                # caught = attributable (needs the real-data run to subtract, not available in live monitoring);
                # affected_alerting / weekly rates = what a live monitor sees: compare them with the unaffected rates
                row[d] = {"affected_caught": len(caught), "affected_alerting": len(aff_any), "unaffected_alerting": len(other),
                          "weekly_alert_rate_affected": _f(float(np.mean(wk_aff))) if wk_aff else None,
                          "weekly_alert_rate_unaffected": _f(float(np.mean(wk_un))) if wk_un else None,
                          "median_delay_days": float(np.median(list(delays.values()))) if delays else None}
            out[s][m] = row
    return out


# ------------------------------------------------------------------ Model 2 on the affected series
def affected_error(cfg: dict) -> dict:
    """Model 2's error on the series a scenario changed, drift period and first week: median per-building nMAE on the
    drifted copy vs the real data (same buildings, same hours)."""
    out: dict = {}

    def nmae(f: pd.DataFrame) -> float:
        f = f.dropna(subset=["actual", "xgboost"])
        g = f.assign(e=(f["xgboost"].astype("float64") - f["actual"]).abs()).groupby("building_id", observed=True)
        r = g["e"].mean() / g["actual"].mean()
        r = r[(g.size() >= c.MIN_ERROR_ROWS) & np.isfinite(r)]
        return float(r.median()) if len(r) else float("nan")

    for s in SCENARIOS:
        man = manifest(s)
        start, end = pd.Timestamp(man["start"]), pd.Timestamp(man.get("end") or "2018-01-01")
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
                e_s = nmae(scen[(scen["timestamp"] >= a) & (scen["timestamp"] < b)])
                e_r = nmae(real[(real["timestamp"] >= a) & (real["timestamp"] < b)])
                res[label] = {"nmae_drifted": _f(e_s), "nmae_real": _f(e_r),
                              "increase": _f(e_s / e_r - 1) if np.isfinite(e_s) and np.isfinite(e_r) and e_r > 0 else None}
            out[s][m] = res
    return out


# ------------------------------------------------------------------ writing
def windows_json(m: str, s: str, allvals: dict, alerts: dict, thr: dict) -> list[dict]:
    vals = allvals[m]
    out = []
    for w, wk in vals["scenarios"][s].items():
        p, t = wk["seasonal"], thr[m]["seasonal"]
        feats = [{"name": f, "psi": _f(p["features"][f]["psi"]), "ks_stat": _f(p["features"][f]["ks_stat"]),
                  "ks_p": _f(p["features"][f]["ks_p"], 6), "status": drift.psi_status(p["features"][f]["psi"], 0.1, 0.25),
                  "ks_threshold": t["ks_stat"][f]} for f in c.FEATURES]
        al = [{k: v for k, v in a.items() if k != "key"} for a in alerts[m][s][w]]
        top = rank_by_energy(m, vals["buildings"], wk["bld"], al)   # ranked on all of the week's building alerts
        shared = 0
        if s != "none":   # per-building and site alerts identical to the real data's are listed once, under "none"
            shared = sum(a["scope"] in ("building", "site") and a["also_in_none"] for a in al)
            al = [a for a in al if not (a["scope"] in ("building", "site") and a["also_in_none"])]
        bt = thr[m]["building"]
        site = {}
        for f in SITE_FEATURES:   # the meter's site furthest above its threshold, per weather feature
            r = [(wk["site"][x][f] / kt, x) for x, ft in thr[m].get("site", {}).items() if (kt := ft.get(f))
                 and x in wk.get("site", {}) and np.isfinite(wk["site"][x][f])]
            site[f] = {"site_id": max(r)[1], "ks_over_threshold": _f(max(r)[0])} if r else None
        out.append({"week_start": w, "meter": m, "buildings_observed": wk["observed"], "features": feats,
                    "site_weather": site, "site_alerts": sum(a["scope"] == "site" for a in al),
                    "dead_meters": int(drift.is_dead(wk["bld"]["dead_hours"], 168).sum()) if "dead_hours" in wk["bld"] else None,
                    "prediction_psi": _f(p["prediction_psi"]), "error_ratio": _f(drift.error_ratio(p["error"], vals["test_error"])),
                    "error": _f(p["error"], 6),
                    "data_quality": [{"building_id": a["building_id"], "check": a["check"], "hours": a["value"],
                                      "threshold": a["threshold"]} for a in al if a["type"] == "data_quality" and a["scope"] == "building"],
                    "buildings_firing": {k: int(_fires(k, wk["bld"], bt).sum()) for k in [*BUILDING_CHECKS, "data_quality"]},
                    **({"building_alerts_shared_with_none": shared} if s != "none" else {}),
                    "energy_unit": ENERGY_UNIT.get(m, "native"), "buildings_alerting": len({a["building_id"] for a in
                                                                                           alerts[m][s][w] if a["scope"] == "building"}),
                    "top_by_energy_impact": top,
                    "alerts": al})
    return out


def meter_thresholds_json(t: dict) -> dict:
    s = t["seasonal"]
    med = {k: int(np.median(t["building"][k])) for k in DQ_CHECKS}
    return {"psi_moderate": 0.1, "psi_significant": 0.25,
            "ks_stat": max(v for v in s["ks_stat"].values() if v is not None), "ks_stat_by_feature": s["ks_stat"],
            "prediction_psi": s["prediction_psi"], "error_ratio": s["error_ratio"],
            "stuck_hours": med["stuck_value"], "zero_run_hours": med["zero_run"], "missing_run_hours": med["missing_run"],
            "data_quality_per_building": True, "dq_min_run_hours": DQ_MIN_RUN_HOURS,
            "building_checks": {k: {"median": _f(float(np.nanmedian(t["building"][k]))) if np.isfinite(t["building"][k]).any() else None,
                                    "buildings_monitored": int(np.isfinite(t["building"][k]).sum())} for k in BUILDING_CHECKS},
            "portfolio": t["portfolio"], "site_weather_ks": t.get("site", {}), "dead_meter_min_hours": DEAD_MIN_HOURS}


def _json(path, obj, indent=None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(obj, fh, indent=indent, separators=None if indent else (",", ":"))
        if indent:
            fh.write("\n")


def write_config(rule: str, margin: float, thr: dict, allvals: dict) -> None:
    def block(d: dict) -> str:
        return yaml.safe_dump(d, sort_keys=False, default_flow_style=False, width=120).rstrip("\n")
    s = {m: t["seasonal"] for m, t in thr.items()}
    fy = {m: t["full_year"] for m, t in thr.items()}
    text = f"""# Phase 3 drift monitoring thresholds. GENERATED by `python -m src.green_building.monitoring.run --rule {rule}`
# ({datetime.now(timezone.utc).date()}); do not edit by hand. The numbers behind every threshold (largest, second-largest
# and median normal value, week of the largest) are in reports/phase3/calibration.json; rule A vs B in
# reports/phase3/drift_summary.json (rule_comparison). See docs/DRIFT.md.
#
# Normal weeks = the 25 Monday-aligned weeks of 2017 H1 (validation, 2017-01-02 .. 2017-06-25), real data, nothing
# induced. Reference = 2016 training data from the same calendar weeks +-2 weeks. 2017 H2 is never used here.

# Calibration rule for every calibrated threshold (pooled, per building and portfolio):
#   A = largest normal H1 value x (1 + margin); B = second-largest normal H1 value x (1 + margin).
rule: {rule}
margin: {margin}

# PSI: industry rule of thumb (credit scoring / model-risk practice): < 0.1 no meaningful shift, 0.1-0.25 moderate,
# >= 0.25 significant. NOT calibrated; sets each feature's status and the alert severity only.
psi_moderate: 0.1
psi_significant: 0.25

# KS statistic (max CDF gap, 0..1) per meter x feature. The p-value is not used (see monitoring/drift.py).
{block({"ks_stat": {m: v["ks_stat"] for m, v in s.items()}})}

# PSI of Model 2's t+1 h forecasts (divided by the building's 2016 mean), per meter, vs the 2016 cross-fitted forecasts.
{block({"prediction_psi": {m: v["prediction_psi"] for m, v in s.items()}})}

# Error ratio = weekly median per-building nMAE of Model 2 (t+1 h) / the same over the whole 2017 H2 test period.
{block({"error_ratio": {m: v["error_ratio"] for m, v in s.items()}})}
{block({"test_error": {m: _f(v["test_error"], 6) for m, v in allvals.items()}})}

# Per-building checks (thresholds per building in reports/phase3/building_thresholds.json):
# * data quality: longest stuck / zero / missing run in a week >= the rule's normal run + 1 h, never below
#   dq_min_run_hours (owner decision; without it a building complete in H1 had a 1 h threshold);
# * level: |log(weekly mean / mean of the same 2016 weeks +-2)|; schedule: |weekend/weekday ratio minus the 2016 ratio|;
#   error: own weekly nMAE / own 2017 H1 nMAE. A building needs >= {MIN_CAL_WEEKS} valid normal weeks to be monitored.
dq_min_run_hours: {DQ_MIN_RUN_HOURS}
building_thresholds_file: reports/phase3/building_thresholds.json
{block({"building_checks_summary": {m: {k: {"median_threshold": _f(float(np.nanmedian(t["building"][k]))) if np.isfinite(t["building"][k]).any() else None, "buildings_monitored": int(np.isfinite(t["building"][k]).sum()), "buildings": len(t["building"][k])} for k in [*DQ_CHECKS, *BUILDING_CHECKS]} for m, t in thr.items()}})}

# Dead meter (fixed rule, not calibrated): zero or missing in more than 90 % of a week's hours, i.e. >= this many of 168.
dead_meter_min_hours: {DEAD_MIN_HOURS}

# Site weather drift: KS per site and weather feature (the site's hourly values vs the same 2016 weeks +-2), same rule
# and margin; a site alert applies to every meter with a building at that site. Thresholds per site and feature in
# reports/phase3/site_thresholds.json.
site_weather_features: {list(SITE_FEATURES)}
site_thresholds_file: reports/phase3/site_thresholds.json

# Recommended action on each alert (docs/DRIFT.md "Alert actions"): check_meter = data quality incl. dead meter;
# retrain_candidate = the meter's pooled error-ratio alert in {RETRAIN_WEEKS} consecutive weeks (a model problem);
# investigate_building = a per-building level/schedule/error alert in {INVESTIGATE_WEEKS} consecutive weeks (one building changed);
# monitor = everything else.
retrain_persist_weeks: {RETRAIN_WEEKS}
investigate_persist_weeks: {INVESTIGATE_WEEKS}

# Portfolio alert: more than N buildings of the meter fire the same per-building check in one week. N = the rule's
# value of the 25 normal H1 weekly counts (no margin; counts are integers).
{block({"portfolio_N": {m: t["portfolio"] for m, t in thr.items()}})}

# Same pooled calibration against the whole of 2016 as reference (comparison in docs/DRIFT.md only).
{block({"full_year": fy})}
"""
    with open(CONFIG, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)


def calibration_numbers(allvals: dict, margin: float) -> dict:
    out = {}
    for m, vals in allvals.items():
        h1 = {w: v for w, v in vals["scenarios"]["none"].items() if w < "2017-07-01"}
        te = vals["test_error"]
        out[m] = {}
        for ref in REFERENCES:
            cols = {f"ks_{f}": {w: v[ref]["features"][f]["ks_stat"] for w, v in h1.items()} for f in c.FEATURES}
            cols["prediction_psi"] = {w: v[ref]["prediction_psi"] for w, v in h1.items()}
            cols["error_ratio"] = {w: drift.error_ratio(v[ref]["error"], te) for w, v in h1.items()}
            r = {}
            for k, d in cols.items():
                ser = pd.Series(d).dropna().sort_values()
                r[k] = {"weeks": int(len(ser)), "max_normal": _f(ser.iloc[-1]) if len(ser) else None,
                        "week_of_max": ser.index[-1] if len(ser) else None,
                        "second_normal": _f(ser.iloc[-2]) if len(ser) > 1 else None,
                        "week_of_second": ser.index[-2] if len(ser) > 1 else None,
                        "median_normal": _f(ser.median()) if len(ser) else None,
                        "threshold_A": _f(rule_value(ser.values, "A", margin)), "threshold_B": _f(rule_value(ser.values, "B", margin))}
            out[m][ref] = r
    return out


year_weeks = c.year_weeks   # moved to compute.py (shared with Model 1's dead-meter exclusion)


def dead_meter_census(cfg: dict) -> tuple[pd.DataFrame, dict]:
    """Dead-meter rule on the REAL data, every meter, 2016 and 2017: one row per building-meter-year with at least one
    dead week, and counts per meter and year."""
    rows, summ = [], {}
    for m in cfg["meters"]:
        idx, blds, y = c.load_readings(m, cfg)
        summ[m] = {}
        for year in (2016, 2017):
            wks = year_weeks(year)
            t = [int((w - idx[0]) / pd.Timedelta(hours=1)) for w in wks]
            dh = np.stack([drift.dead_hours(y[a:a + 168]) for a in t])                 # W x B
            zh = np.stack([(y[a:a + 168] == 0).sum(0) for a in t])
            dead = drift.is_dead(dh, 168)
            yr = y[t[0]:t[-1] + 168]
            no_data = ~np.isfinite(yr).any(0)
            for j in np.nonzero(dead.any(0))[0]:
                dw = np.nonzero(dead[:, j])[0]
                rows.append({"meter": m, "building_id": blds[j], "year": year, "weeks": len(wks), "dead_weeks": int(dw.size),
                             "dead_weeks_mostly_zero": int((zh[dw, j] * 2 > dh[dw, j]).sum()),
                             "first_dead_week": str(wks[dw[0]].date()), "last_dead_week": str(wks[dw[-1]].date()),
                             "dead_all_year": bool(dw.size == len(wks)), "no_reading_all_year": bool(no_data[j])})
            summ[m][str(year)] = {"building_meters": len(blds), "weeks": len(wks),
                                  "with_a_dead_week": int(dead.any(0).sum()), "dead_all_year": int(dead.all(0).sum()),
                                  "of_which_no_reading_all_year": int((dead.all(0) & no_data).sum()),
                                  "dead_building_weeks": int(dead.sum()), "building_weeks": int(dead.size),
                                  "dead_share_of_building_weeks": _f(float(dead.mean()))}
        del y
        gc.collect()
    return pd.DataFrame(rows), summ


def site_report(sv: dict, site_thr: dict) -> dict:
    """Site weather alerts on the real 2017 H2 weeks (false alarms) and in the heatwave, per rule."""
    out = {}
    for r, thr in site_thr.items():
        def fires(vals: dict) -> dict:
            return {x: [f for f, kt in thr[x].items() if kt is not None and np.isfinite(vals[x][f]) and vals[x][f] > kt]
                    for x in vals}
        h2 = {w: fires(v) for w, v in sv["scenarios"]["none"].items() if w >= "2017-07-01"}
        hw = {w: fires(v) for w, v in sv["scenarios"]["heatwave"].items()}
        n = len(sv["sites"]) * len(h2)
        out[r] = {"site_weeks": n, "h2_false_alarm_site_weeks": sum(bool(f) for v in h2.values() for f in v.values()),
                  "h2_false_alarm_weeks_any_site": sum(any(v.values()) for v in h2.values()),
                  "h2_false_alarm_by_feature": {f: sum(f in fs for v in h2.values() for fs in v.values()) for f in SITE_FEATURES},
                  # sites with a site-weather alert in the heatwave copy that the real data does not have that week
                  "heatwave_attributable_sites_by_week": {w: sorted(x for x, fs in v.items() if set(fs) - set(h2[w][x]))
                                                          for w, v in hw.items() if "2017-07-10" <= w < "2017-08-21"}}
        out[r]["h2_false_alarm_rate"] = _f(out[r]["h2_false_alarm_site_weeks"] / n)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rule", choices=list(RULES), default="A")
    ap.add_argument("--margin", type=float, default=0.05)
    a = ap.parse_args(argv)
    cfg = load_config()
    import os
    import pickle
    cache = os.environ.get("GBA_DRIFT_VALUES_CACHE")   # optional local pickle of the computed values (not a DVC output)
    if cache and os.path.exists(cache):
        with open(cache, "rb") as fh:
            allvals = pickle.load(fh)
        print(f"values loaded from {cache}", flush=True)
    else:
        allvals = {}
        for m in cfg["meters"]:
            t0 = time.time()
            allvals[m] = meter_values(m, cfg)
            print(f"values {m} in {time.time() - t0:.0f}s", flush=True)
        if cache:
            with open(cache, "wb") as fh:
                pickle.dump(allvals, fh)
    add_building_means(allvals, cfg)
    if cache:   # keep the cache complete
        with open(cache, "wb") as fh:
            pickle.dump(allvals, fh)
    meta = pd.read_parquet(c.path("unified", cfg) / "buildings.parquet", columns=["building_id", "site_id"]).set_index("building_id")
    for v in allvals.values():   # values cached before sites were stored
        v.setdefault("sites", meta.loc[v["buildings"], "site_id"].astype(str).tolist())
    thr = {r: {m: calibrate(v, r, a.margin) for m, v in allvals.items()} for r in RULES}
    t0 = time.time()
    sv = site_values(cfg)
    site_thr = {r: calibrate_sites(sv, r, a.margin) for r in RULES}
    attach_sites(allvals, sv, thr, site_thr)
    print(f"site weather in {time.time() - t0:.0f}s", flush=True)
    alerts = {r: evaluate(allvals, thr[r]) for r in RULES}
    full_alerts = evaluate(allvals, thr[a.rule], "full_year")
    comparison = {r: outcome(alerts[r], allvals) for r in RULES}
    act = alerts[a.rule]
    report = {"rule": a.rule, "rules": RULES, "margin": a.margin,
              "rule_comparison": comparison,
              "building_catches": {r: building_catches(alerts[r], allvals) for r in RULES},
              "full_year_reference": outcome(full_alerts, allvals),
              "affected_series_error": affected_error(cfg),
              "sensor_fault_buildings": {f"{m}:{b}": [{"week": w, "check": x["check"], "hours": x["value"], "threshold": x["threshold"],
                                                      "also_in_none": x["also_in_none"]}
                                                     for w, al in act[m]["sensor_fault"].items() for x in al
                                                     if x["type"] == "data_quality" and x.get("building_id") == b]
                                         for m, bs in manifest("sensor_fault")["affected"].items() for b in bs}}
    report["site_weather"] = site_report(sv, site_thr)
    t0 = time.time()
    census, report["dead_meters"] = dead_meter_census(cfg)
    census.to_csv(REPORTS / "dead_meters.csv", index=False, lineterminator="\n")
    print(f"dead-meter census in {time.time() - t0:.0f}s", flush=True)
    report["sensor_fault_dead_meter"] = {
        f"{m}:{b}": {"real_2017_weeks_dead": sum(any(x.get("check") == "dead_meter" and x.get("building_id") == b for x in al)
                                               for al in act[m]["none"].values()),
                     "real_2017_weeks": len(act[m]["none"]),
                     "fault_weeks_flagged_dead": [w for w, al in act[m]["sensor_fault"].items() if "2017-08-14" <= w < "2017-09-04"
                                                  and any(x.get("check") == "dead_meter" and x.get("building_id") == b for x in al)],
                     "attributable_to_the_fault": [w for w, al in act[m]["sensor_fault"].items() if any(
                         x.get("check") == "dead_meter" and x.get("building_id") == b and not x["also_in_none"] for x in al)]}
        for m, bs in manifest("sensor_fault")["affected"].items() for b in bs}
    _json(REPORTS / "drift_summary.json", report, indent=1)
    _json(REPORTS / "site_thresholds.json", site_thr, indent=1)
    _json(REPORTS / "live_reference.json",   # per-building denominators for POST /api/v1/monitoring/check
          {m: {"h1_nmae": {b: _f(x, 6) for b, x in zip(v["buildings"], v.get("h1_nmae", [])) if np.isfinite(x)},
               "test_error": _f(v["test_error"], 6)} for m, v in allvals.items()}, indent=0)
    _json(REPORTS / "calibration.json", calibration_numbers(allvals, a.margin), indent=1)
    _json(REPORTS / "building_thresholds.json",
          {r: {m: {k: {b: _f(float(x)) for b, x in zip(allvals[m]["buildings"], t["building"][k]) if np.isfinite(x)}
                   for k in t["building"]} for m, t in thr[r].items()} for r in RULES}, indent=0)
    write_config(a.rule, a.margin, thr[a.rule], allvals)
    served = {"generated": datetime.now(timezone.utc).isoformat(timespec="seconds"), "contract": "docs/DRIFT.md#contract",
              "thresholds_config": "configs/monitoring.yaml", "rule": a.rule, "scenarios": {}}
    for s in ["none", *SCENARIOS]:
        served["scenarios"][s] = {"reference": REFERENCES["seasonal"], "scenario": s,
                                  "drift_start": None if s == "none" else manifest(s)["start"],
                                  "windows": [w for m in allvals for w in windows_json(m, s, allvals, act, thr[a.rule])],
                                  "by_meter": {m: {"summary": summary(m, s, act[m][s], allvals),
                                                   "thresholds": meter_thresholds_json(thr[a.rule][m])} for m in allvals}}
    _json(RESULTS, served)
    print("written", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
