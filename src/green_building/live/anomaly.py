"""Model 3 (anomaly detection) on the live replay: the stored per-building detector scores the drifted copy hour by hour
(serving.inference.score_anomaly with the replay's own Model 2 forecasts, so it sees exactly what the Prediction tab
shows), and each episode is explained in plain words. Quick retrain refits the building's detector on its recent data.
"""
from __future__ import annotations

import json
from functools import lru_cache
from typing import Any, Optional

import numpy as np
import pandas as pd

from src.green_building.config import load_config
from src.green_building.runtime_files import repo_path
from src.green_building.serving import inference as inf

EPISODE_TEXT = {   # what it looks like, what to check (plain words; mapped from the pipeline's episode types)
    "spike": ("a short burst of use", "check for equipment switching on briefly or a meter glitch"),
    "drop": ("less use than expected", "check whether equipment failed, the building closed, or the meter lost readings"),
    "level_shift": ("use stuck at a different level for a day or more", "check for new or failed equipment, or a changed setting"),
    "elevated_baseload": ("equipment left running at night", "check the HVAC and lighting night schedule"),
    "weekend_operation": ("weekend use like a working day", "check the weekend schedule"),
    "abnormal_operation": ("use unlike this building's normal pattern", "compare with the operating schedule and recent changes"),
}
CHECK_SPAN_H = 168 + 72      # the 7-day flag rate at the four checkpoints (now, -24, -48, -72 h)
SEVERITY_TEXT = {"high": "strong", "medium": "clear", "low": "weak"}


@lru_cache(maxsize=1)
def skill() -> dict:
    """How often the detector is right, from the committed injection test (planted anomalies in real 2017 H2 readings)."""
    out = {}
    try:
        e = json.loads(repo_path("reports/phase1/anomaly/metrics.json").read_text(encoding="utf-8"))
        out["electricity"] = e["injection"]
    except (OSError, KeyError, ValueError):
        pass
    try:
        m = json.loads(repo_path("reports/phase1/anomaly_meters/metrics.json").read_text(encoding="utf-8"))["meters"]
        for k, v in m.items():
            if isinstance(v, dict) and "injection" in v:
                out[k] = v["injection"]
    except (OSError, KeyError, ValueError):
        pass
    return out


def skill_words(meter: str) -> Optional[dict]:
    s = skill().get(meter)
    if not s:
        return None
    hl = s["hour_level"]
    m = next((v for k, v in hl.items() if "Model 3" in k), None)
    tow = next((v for k, v in hl.items() if "time_of_week" in k), None)
    win = next((v for k, v in s.get("window_detection_rate", {}).items() if "Model 3" in k), {})
    if not m:
        return None
    caught = {k: v for k, v in win.items()}
    best = max(caught, key=caught.get) if caught else None
    text = (f"In a test with anomalies planted into real readings, about {round(100 * m['precision'])} in 100 hours it flags "
            f"are real anomalies, and it catches {round(100 * m['recall'])} in 100 anomalous hours; on normal hours it raises "
            f"a false alarm {100 * m['flag_rate_clean_hours']:.1f}% of the time.")
    if best:
        text += f" It catches {round(100 * caught[best])}% of planted {best.replace('_', ' ')} events."
    if tow and tow.get("f1") is not None and m.get("f1") is not None and tow["f1"] > m["f1"]:
        text += " For this meter a simple time-of-week rule does better overall (a known exception)."
    return {"text": text, "precision": m["precision"], "recall": m["recall"], "false_alarm_rate": m["flag_rate_clean_hours"],
            "window_detection_rate": caught}


def score(building_id: str, meter: str, idx: pd.DatetimeIndex, y: np.ndarray, w: pd.DataFrame, fc: np.ndarray,
          start: pd.Timestamp, end: pd.Timestamp, det=None) -> dict[str, Any]:
    """Score [start, end] with the building's stored detector (or `det`), from readings + the replay's forecasts."""
    from src.green_building.models.anomaly import detector as m3
    from src.green_building.serving import registry
    if det is None:
        r = inf.score_anomaly(building_id, start, end, pd.Series(y, index=idx), w, pd.Series(fc, index=idx), None, None, meter)
        return r
    cfg = load_config()
    lo = start - pd.Timedelta(hours=inf.ANOMALY_WARMUP_H)
    sel = (idx >= lo) & (idx <= end) & np.isfinite(y) & np.isfinite(fc)
    frame = pd.DataFrame({"building_id": building_id, "timestamp": idx[sel], "actual": y[sel].astype("float32"),
                          "xgboost": fc[sel].astype("float32")})
    gap = int(cfg["anomaly"]["episode_gap_hours"])
    s = m3.postprocess(m3.score(det, frame, cfg), registry.anomaly_transitions(meter), gap)
    s = s[(s["timestamp"] >= start) & (s["timestamp"] <= end)].reset_index(drop=True)
    return {"hours": [{"timestamp": t, "is_anomaly": bool(a), "severity": str(v), "anomaly_score": float(sc), "actual_kwh": float(x),
                       "forecast_kwh": float(f)} for t, a, v, sc, x, f in
                      zip(s["timestamp"], s["is_anomaly"], s["severity"], s["anomaly_score"], s["actual"], s["forecast"])],
            "flagged_hours": int(s["is_anomaly"].sum()), "hours_scored": len(s)}


def explain(e: dict, unit: str) -> str:
    look, check = EPISODE_TEXT.get(e["type"], ("unusual use", "check the building"))
    s, t = pd.Timestamp(e["start"]), pd.Timestamp(e["end"]) + pd.Timedelta(hours=1)
    when = f"between {s:%H}:00 and {t:%H}:00 on {s:%a %d %b}" if (t - s) <= pd.Timedelta(hours=24) else f"from {s:%a %d %b %H}:00 to {t:%a %d %b %H}:00"
    exp, act = e.get("expected_kwh"), e.get("actual_kwh")
    if exp and exp > 0 and act is not None and abs(act / exp - 1) < 0.05:
        amount = (f"about what the forecast expected in total ({act:,.0f} vs {exp:,.0f} {unit}), but hour by hour "
                  "the pattern did not match")
    elif exp and exp > 0 and act is not None:
        diff = 100 * (act / exp - 1)
        amount = f"{abs(diff):.0f}% {'more' if diff >= 0 else 'less'} than expected ({act:,.0f} vs {exp:,.0f} {unit})"
    else:
        amount = f"{abs(e.get('excess_kwh') or 0):,.0f} {unit} {'more' if (e.get('excess_kwh') or 0) >= 0 else 'less'} than expected"
    return (f"{when[0].upper()}{when[1:]} this building used {amount}; this looks like {look} "
            f"({SEVERITY_TEXT.get(e['severity'], e['severity'])} signal). Suggested check: {check}.")


def block(building_id: str, meter: str, unit: str, idx: pd.DatetimeIndex, y: np.ndarray, w: pd.DataFrame, fc: np.ndarray,
          t0: pd.Timestamp, latest: pd.Timestamp, base: Optional[dict] = None) -> dict[str, Any]:
    """Flags per animated hour, episodes ending in the batch (with explanations), recent flag rate and the detector's skill."""
    from src.green_building.serving import registry
    if not registry.has_detector(building_id, meter):
        return {"available": False, "reason": f"no Model 3 detector for {building_id} ({meter}): it needs enough 2016 data, "
                                              "and some meters have no detectors at all"}
    week0 = latest - pd.Timedelta(hours=167)
    try:
        r = score(building_id, meter, idx, y, w, fc, min(t0, latest - pd.Timedelta(hours=CHECK_SPAN_H - 1)), latest)
    except inf.InferenceError as exc:
        return {"available": False, "reason": str(exc)}
    hours = r["hours"]
    shown = [h for h in hours if pd.Timestamp(h["timestamp"]) >= t0]
    flags = {pd.Timestamp(h["timestamp"]).strftime("%Y-%m-%dT%H:00"): {"flag": h["is_anomaly"], "severity": h["severity"],
                                                                        "score": round(h["anomaly_score"], 4)} for h in shown}
    wk = [h for h in hours if pd.Timestamp(h["timestamp"]) >= week0]
    rate = sum(h["is_anomaly"] for h in wk) / len(wk) if wk else None
    eps = []
    for e in r.get("episodes", []) or _episodes(hours):
        e = dict(e)
        s, t = pd.Timestamp(e["start"]), pd.Timestamp(e["end"])
        if t < week0:
            continue
        hh = [h for h in hours if s <= pd.Timestamp(h["timestamp"]) <= t]
        e["actual_kwh"] = float(sum(h["actual_kwh"] for h in hh))
        e["expected_kwh"] = float(sum(h["forecast_kwh"] for h in hh))
        e["start"], e["end"] = f"{s:%Y-%m-%dT%H:00}", f"{t:%Y-%m-%dT%H:00}"
        e["text"] = explain(e, unit)
        eps.append(e)
    sk = skill_words(meter)
    normal = sk["false_alarm_rate"] if sk else None
    from src.green_building.live.models import m3_verdict
    verdict = m3_verdict(base or {}, building_id, meter, hours, latest, normal)
    own = verdict.get("normal_flag_rate")
    typ = f"; in this building's typical 2017 H1 week it flags {100 * own:.1f}%" if own is not None else (
        f"; on normal data it flags about {100 * normal:.1f}% (portfolio)" if normal else "")
    return {"available": True, "flags": flags, "episodes": eps[-12:], "flag_rate_7d": rate, "normal_flag_rate": own if own is not None else normal,
            "rate_text": None if rate is None else f"It flagged {100 * rate:.1f}% of the last 7 days' hours{typ}.",
            "skill": sk, "model": registry.public_info(registry.component("anomaly", meter)), "verdict": verdict}


def _episodes(hours: list[dict]) -> list[dict]:
    from src.green_building.models.anomaly import detector as m3
    if not hours:
        return []
    s = pd.DataFrame([{"building_id": "b", "timestamp": pd.Timestamp(h["timestamp"]), "is_anomaly": h["is_anomaly"],
                       "severity": h["severity"], "anomaly_score": h["anomaly_score"], "actual": h["actual_kwh"],
                       "forecast": h["forecast_kwh"], "residual_norm": h["actual_kwh"] - h["forecast_kwh"]} for h in hours])
    e = m3.episodes(s, int(load_config()["anomaly"]["episode_gap_hours"]))
    return [] if e.empty else e.to_dict("records")


# ------------------------------------------------------------------ quick retrain (Model 3 only)
RETRAIN_DAYS = 28        # refit window: the building's last 4 weeks (production was fitted on 2016)
HOLDOUT_H = 48
MIN_FIT_H = 400
SPIKE = 0.6              # planted test spike: +60% of the building's average use for 3 hours


def _fit(building_id: str, frame: pd.DataFrame, cfg: dict):
    """Same recipe as models/anomaly/detector.fit_building (scaler + IsolationForest + quantile severities) on a short
    recent window; fit_building itself needs 2000 hours, so only that minimum differs."""
    from sklearn.ensemble import IsolationForest
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    from src.green_building.models.anomaly import detector as m3
    ac = cfg["anomaly"]
    scale = float(frame["actual"].mean())
    t = frame.assign(how=frame["timestamp"].dt.dayofweek * 24 + frame["timestamp"].dt.hour)
    tow = t.groupby("how")["actual"].median().reindex(range(168)).fillna(t["actual"].median()).to_numpy()
    f = m3.make_features(frame, scale, tow)
    if len(f) < MIN_FIT_H or scale <= 0:
        return None, len(f)
    pipe = make_pipeline(StandardScaler(), IsolationForest(n_estimators=ac["n_estimators"], contamination=ac["contamination"],
                                                           max_samples="auto", random_state=ac["seed"], n_jobs=1))
    X = f[m3.FEATURES].to_numpy()
    pipe.fit(X)
    sc = -pipe.decision_function(X)
    return m3.BuildingDetector(building_id, scale, tow, float(f["r_norm"].mean()), float(f["r_norm"].std()) or 1e-6, pipe,
                               float(np.quantile(sc, 0.995)), float(np.quantile(sc, 0.999))), len(f)


def quick_retrain(building_id: str, meter: str, latest: str, drift: Optional[dict] = None) -> dict[str, Any]:
    """Refit this building's detector on its last 28 days (the drifted copy if drift is on) and compare it with the
    production detector on the last 48 hours neither was fitted on: share of hours flagged, and whether each still
    catches a planted 3-hour spike. The result is a candidate in temporary storage only."""
    import hashlib
    import pickle
    import time

    from src.green_building.live import data as D
    from src.green_building.live import factors as F
    from src.green_building.live import step as S
    from src.green_building.serving import registry
    t_start = time.perf_counter()
    try:
        tl = pd.Timestamp(latest).floor("h")
    except (ValueError, TypeError) as exc:
        raise S.StepError(422, "latest must be a date and hour") from exc
    if meter not in D.meters():
        raise S.StepError(422, f"unknown meter {meter!r}")
    if not registry.has_detector(building_id, meter):
        raise S.StepError(404, f"no Model 3 detector for {building_id} ({meter})")
    site = S.meta(building_id)["site_id"]
    hold_from = tl - pd.Timedelta(hours=HOLDOUT_H - 1)
    fit_from = hold_from - pd.Timedelta(days=RETRAIN_DAYS)
    lo = fit_from - pd.Timedelta(hours=inf.ANOMALY_WARMUP_H)
    if lo - pd.Timedelta(hours=S.HIST_H) < D.FIRST:
        raise S.StepError(422, "not enough history before this hour to retrain")
    try:
        dr = S.parse_drift(drift, fit_from)
    except F.DriftError as exc:
        raise S.StepError(422, str(exc)) from exc
    full = D.building_hourly(building_id, site)
    onset = min((f.onset for f in dr.factors), default=fit_from)
    pidx = full.loc[onset - pd.Timedelta(days=F.PROFILE_DAYS):onset - pd.Timedelta(hours=1)].index
    try:
        prof = F.profile(pidx, full.loc[pidx, meter].to_numpy(dtype=float))
    except F.DriftError as exc:
        raise S.StepError(422, str(exc)) from exc
    rows, w0 = D.window(building_id, site, lo - pd.Timedelta(hours=S.HIST_H), tl)
    idx = rows.index
    y0 = rows[meter].to_numpy(dtype=float)
    res = F.apply(dr, idx, y0, w0, prof, S.m4_card(building_id, meter)) if dr.factors else F.Result(y0, w0, {}, [])
    y1 = res.readings
    others = {o: rows[o] for o in D.meters() if o != meter}
    try:
        _, ti, p = S.forecasts(building_id, meter, pd.Series(y1, index=idx), res.weather, others, tl, lo)
        prod = registry.anomaly_detector(building_id, meter)
    except inf.InferenceError as exc:
        raise S.StepError(exc.status, str(exc)) from exc
    fc = np.full(len(idx), np.nan)
    fc[ti] = p
    cfg = load_config()
    sel = (idx >= lo) & (idx < hold_from) & np.isfinite(y1) & np.isfinite(fc)
    frame = pd.DataFrame({"building_id": building_id, "timestamp": idx[sel], "actual": y1[sel], "xgboost": fc[sel]})
    cand, n_fit = _fit(building_id, frame, cfg)
    if cand is None:
        raise S.StepError(422, f"not enough usable hours to refit the detector ({n_fit}; needs {MIN_FIT_H})")

    def hours_of(det, y):
        return score(building_id, meter, idx, y, res.weather, fc, hold_from, tl, det=det)["hours"]

    h_prod, h_cand = hours_of(prod, y1), hours_of(cand, y1)
    # a planted spike inside the held-out hours: does each detector still catch a real problem?
    ok = np.flatnonzero((idx >= hold_from) & np.isfinite(y1) & np.isfinite(fc))
    starts = [ok[int(q * (len(ok) - 4))] for q in (0.15, 0.4, 0.65, 0.9)] if len(ok) >= 12 else []

    def caught(det) -> int:
        n = 0
        for i0 in starts:          # one 3-hour spike at a time, at four places (night and day hours)
            ys = y1.copy()
            ys[i0:i0 + 3] = y1[i0:i0 + 3] + SPIKE * float(frame["actual"].mean())
            ts = set(idx[i0:i0 + 3])
            n += any(h["is_anomaly"] and pd.Timestamp(h["timestamp"]) in ts for h in hours_of(det, ys))
        return n

    sp_prod, sp_cand = caught(prod), caught(cand)
    n_sp = len(starts)

    def rate(hs):
        return sum(h["is_anomaly"] for h in hs) / len(hs) if hs else None

    rp, rc = rate(h_prod), rate(h_cand)
    sk = skill_words(meter)
    from src.green_building.live.models import _m3_baseline
    own = _m3_baseline().get(meter, {}).get(building_id)
    normal = own[0] if own else (sk["false_alarm_rate"] if sk else float(cfg["anomaly"]["contamination"]))
    fewer = rp is not None and rc is not None and rc < rp
    words = (f"On the last {len(h_prod)} hours, which neither detector was fitted on, production flags {100 * (rp or 0):.0f}% "
             f"of hours and the refitted detector {100 * (rc or 0):.0f}% (in a typical week about {100 * normal:.1f}%). "
             f"Of {n_sp} planted 3-hour spikes (+{round(100 * SPIKE)}% of average use, one at a time) production catches "
             f"{sp_prod} and the refitted detector {sp_cand}. ")
    if fewer and sp_cand >= sp_prod:
        words += "The refit has learned the new normal and still catches a real problem."
    elif fewer:
        words += "The refit raises fewer alarms but catches fewer planted spikes: it may have learned a real problem as normal."
    else:
        words += "The refit does not reduce the alarms here, so there is no reason to use it."
    if dr.factors:
        words += (" Refitting on drifted data teaches the detector that the drift is normal: right for a real, lasting "
                  "change such as new equipment, wrong for a fault that should be fixed.")
    key = f"m3|{building_id}|{meter}|{tl:%Y-%m-%dT%H}|{json.dumps(drift or {}, sort_keys=True)}"
    cid = "live-m3-" + hashlib.sha1(key.encode()).hexdigest()[:12]
    from src.green_building.live import retrain as R
    R.prune_store(R.KEEP_CANDIDATES - 1)
    folder = R.STORE / cid
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / "detector.pkl", "wb") as fh:
        pickle.dump(cand, fh)
    meta = {"candidate_id": cid, "status": "candidate", "model": f"gba-anomaly{'' if meter == 'electricity' else '-' + meter}",
            "building_id": building_id, "meter": meter,
            "trained_on": {"from": f"{fit_from:%Y-%m-%dT%H:00}", "to": f"{hold_from - pd.Timedelta(hours=1):%Y-%m-%dT%H:00}",
                           "hours": int(n_fit), "simulated_drift": bool(dr.factors)},
            "held_out": {"from": f"{hold_from:%Y-%m-%dT%H:00}", "to": f"{tl:%Y-%m-%dT%H:00}", "hours": len(h_prod)},
            "method": (f"same recipe as production (scaler + IsolationForest, {cfg['anomaly']['n_estimators']} trees, "
                       f"contamination {cfg['anomaly']['contamination']}) refitted on this building's last {RETRAIN_DAYS} days"),
            "flag_rate": {"production": rp, "candidate": rc, "normal": normal},
            "planted_spikes": {"planted": n_sp, "caught_by_production": sp_prod, "caught_by_candidate": sp_cand},
            "better_than_production": bool(fewer and sp_cand >= sp_prod), "summary": words,
            "promotion": ("Not promoted, and it cannot be from here: a detector refitted on simulated drift is never promoted."
                          if dr.factors else "Not promoted: promotion needs the quality gates and an approval record."),
            "stored": "temporary server storage (not the model registry)", "seconds": round(time.perf_counter() - t_start, 2)}
    (folder / "candidate.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    meta["series"] = [{"t": f"{pd.Timestamp(a['timestamp']):%Y-%m-%dT%H:00}", "actual": round(a["actual_kwh"], 3),
                       "production_flag": a["is_anomaly"], "candidate_flag": b["is_anomaly"]} for a, b in zip(h_prod, h_cand)]
    return meta
