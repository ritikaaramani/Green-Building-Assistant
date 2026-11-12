"""Model 3 - Energy anomaly detection (Isolation Forest on Model 2 residuals).

Extends the 5-building prototype (src/models/train_anomaly_detector_v3.py, configs/anomaly_detection.yaml):
same per-building StandardScaler -> IsolationForest(200 trees, contamination 0.02) OR z-score > 3.5
design, now
* for every electricity building with enough cross-fitted 2016 residuals (not 5 Robin buildings);
* on features that remove expected behaviour first: the Model 2 one-hour-ahead residual
  (actual - forecast), its short rolling means, and the deviation from the building's
  time-of-week median (learned on 2016), all scaled by the building's 2016 mean;
* with severity, episodes (consecutive flagged hours) and an episode type
  (spike, drop, level_shift, elevated_baseload, weekend_operation, abnormal_operation).

All parameters (scaler, forest, z-score mean/std, time-of-week medians, severity cut-offs) are
fitted on 2016 only; the forest's training residuals come from cross-fitted Model 2 predictions.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = ["r_norm", "r_roll6", "r_roll24", "x_norm", "tow_dev", "hour_sin", "hour_cos", "is_weekend"]
NIGHT = set(range(0, 6))


@dataclass
class BuildingDetector:
    building_id: str
    scale: float
    tow_median: np.ndarray            # 168 values (dayofweek*24 + hour)
    r_mean: float
    r_std: float
    pipeline: object = field(repr=False)
    score_p995: float = 0.0
    score_p999: float = 0.0


def make_features(g: pd.DataFrame, scale: float, tow_median: np.ndarray) -> pd.DataFrame:
    """g: one building, columns timestamp, actual, xgboost (forecast). Rolling windows are past+current only."""
    g = g.sort_values("timestamp").set_index("timestamp")
    full = g.reindex(pd.date_range(g.index.min(), g.index.max(), freq="h"))
    r = (full["actual"] - full["xgboost"]) / scale
    how = (full.index.dayofweek * 24 + full.index.hour).to_numpy()
    f = pd.DataFrame({
        "r_norm": r,
        "r_roll6": r.rolling(6, min_periods=3).mean(),
        "r_roll24": r.rolling(24, min_periods=12).mean(),
        "x_norm": full["actual"] / scale,
        "tow_dev": (full["actual"].to_numpy() - tow_median[how]) / scale,
        "hour_sin": np.sin(2 * np.pi * full.index.hour / 24), "hour_cos": np.cos(2 * np.pi * full.index.hour / 24),
        "is_weekend": (full.index.dayofweek >= 5).astype(float),
        "actual": full["actual"], "forecast": full["xgboost"],
    }, index=full.index)
    return f.loc[g.index].dropna(subset=FEATURES)


def fit_building(bid: str, train: pd.DataFrame, cfg: dict) -> BuildingDetector | None:
    ac = cfg["anomaly"]
    if len(train) < 2000 or train["actual"].mean() <= 0:
        return None
    scale = float(train["actual"].mean())
    t = train.assign(how=train["timestamp"].dt.dayofweek * 24 + train["timestamp"].dt.hour)
    tow = t.groupby("how")["actual"].median().reindex(range(168))
    tow = tow.fillna(t["actual"].median()).to_numpy()
    f = make_features(train, scale, tow)
    if len(f) < 1500:
        return None
    pipe = make_pipeline(StandardScaler(), IsolationForest(n_estimators=ac["n_estimators"], contamination=ac["contamination"],
                                                           max_samples="auto", random_state=ac["seed"], n_jobs=1))
    pipe.fit(f[FEATURES].to_numpy())
    scores = -pipe.decision_function(f[FEATURES].to_numpy())
    return BuildingDetector(bid, scale, tow, float(f["r_norm"].mean()), float(f["r_norm"].std()) or 1e-6, pipe,
                            float(np.quantile(scores, 0.995)), float(np.quantile(scores, 0.999)))


def score(det: BuildingDetector, rows: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    f = make_features(rows, det.scale, det.tow_median)
    if f.empty:
        return f
    X = f[FEATURES].to_numpy()
    s = -det.pipeline.decision_function(X)
    z = (f["r_norm"] - det.r_mean) / det.r_std
    out = pd.DataFrame({"building_id": det.building_id, "timestamp": f.index, "actual": f["actual"].to_numpy(),
                        "forecast": f["forecast"].to_numpy(), "residual_norm": f["r_norm"].to_numpy(),
                        "anomaly_score": s, "zscore": z.to_numpy()})
    out["flag_iforest"] = s > 0  # decision_function < 0  <=> outside the contamination threshold
    out["flag_zscore"] = np.abs(out["zscore"]) > cfg["anomaly"]["zscore_threshold"]
    out["is_anomaly"] = out["flag_iforest"] | out["flag_zscore"]
    sev = np.where((out["anomaly_score"] >= det.score_p999) | (out["zscore"].abs() > 6), "high",
                   np.where((out["anomaly_score"] >= det.score_p995) | (out["zscore"].abs() > 4.5), "medium", "low"))
    # hours flagged only by the z-score rule (Isolation Forest score <= 0, inside the fitted boundary) are capped at
    # "low": an episode made only of such hours is never medium/high (quality fix, option A)
    sev = np.where(out["flag_iforest"], sev, "low")
    out["severity"] = np.where(out["is_anomaly"], sev, "none")
    return out


def transition_hours(train: pd.DataFrame, n: int = 2) -> list[int]:
    """A building's usual schedule-transition hours, learned on 2016: the n hours of the day with the largest absolute
    change of the weekday median profile (hour h vs h-1), each with the following hour (Model 2 lags by one hour, so a
    start/stop shows up as a one-hour residual at h or h+1)."""
    t = train[train["timestamp"].dt.dayofweek < 5]
    prof = t.groupby(t["timestamp"].dt.hour)["actual"].median().reindex(range(24))
    if prof.notna().sum() < 20:
        return []
    prof = prof.interpolate(limit_direction="both")
    d = (prof - prof.shift(1, fill_value=prof.iloc[-1])).abs()
    top = d.sort_values(ascending=False).index[:n]
    return sorted({int(h) for h0 in top for h in (h0, (h0 + 1) % 24)})


def postprocess(scored: pd.DataFrame, transitions: dict | None, gap_hours: int = 1) -> pd.DataFrame:
    """The published post-processing after score(): when transition_hours.json says "applied", isolated flagged hours at
    a building's transition hours are unflagged (severity "none"). Used by the pipeline, the inference service, the demo
    and the tests, so all of them give the same flags."""
    out = scored.copy()
    sup = (suppress_transitions(out, transitions.get("hours", {}), gap_hours) if transitions and transitions.get("applied")
           else pd.Series(False, index=out.index))
    out["suppressed_transition"] = sup.to_numpy()
    if sup.any():
        out.loc[sup.to_numpy(), "is_anomaly"] = False
        out.loc[sup.to_numpy(), "severity"] = "none"
    return out


def suppress_transitions(scored: pd.DataFrame, hours: dict[str, list[int]], gap_hours: int = 1) -> pd.Series:
    """Boolean mask of flagged hours to suppress: isolated (no other flagged hour within gap_hours + 1 h, so they would
    form a one-hour episode) and at one of the building's transition hours."""
    sup = pd.Series(False, index=scored.index)
    for bid, g in scored[scored["is_anomaly"]].groupby("building_id", observed=True):
        hrs = set(hours.get(str(bid), []))
        if not hrs:
            continue
        ts = g["timestamp"].sort_values()
        lim = pd.Timedelta(hours=gap_hours + 1)
        prev_gap = ts.diff().fillna(pd.Timedelta(days=999))
        next_gap = (-ts.diff(-1)).fillna(pd.Timedelta(days=999))
        isolated = (prev_gap > lim) & (next_gap > lim)
        at = ts.dt.hour.isin(hrs)
        sup.loc[ts.index[isolated & at]] = True
    return sup


SEV_RANK = {"none": 0, "low": 1, "medium": 2, "high": 3}


def episodes(scored: pd.DataFrame, gap_hours: int = 1) -> pd.DataFrame:
    """Group flagged hours (gaps <= gap_hours merged) into typed episodes."""
    rows = []
    for bid, g in scored[scored["is_anomaly"]].groupby("building_id", observed=True):
        g = g.sort_values("timestamp")
        new = g["timestamp"].diff().gt(pd.Timedelta(hours=gap_hours + 1)).cumsum()
        for k, e in g.groupby(new):
            dur = int((e["timestamp"].iloc[-1] - e["timestamp"].iloc[0]) / pd.Timedelta(hours=1)) + 1
            hrs = e["timestamp"].dt.hour
            night = float(hrs.isin(NIGHT).mean())
            weekend = float((e["timestamp"].dt.dayofweek >= 5).mean())
            mean_r = float(e["residual_norm"].mean())
            peak = e.loc[e["anomaly_score"].idxmax()]
            if mean_r < 0:
                etype = "drop"
            elif dur <= 3:
                etype = "spike"
            elif dur >= 24:
                etype = "level_shift"
            elif night >= 0.6:
                etype = "elevated_baseload"
            elif weekend >= 0.6:
                etype = "weekend_operation"
            else:
                etype = "abnormal_operation"
            rows.append({"building_id": bid, "episode_id": f"{bid}:{e['timestamp'].iloc[0]:%Y%m%d%H}",
                         "start": e["timestamp"].iloc[0], "end": e["timestamp"].iloc[-1], "duration_h": dur,
                         "flagged_hours": len(e), "type": etype,
                         "severity": max(e["severity"], key=SEV_RANK.get), "peak_score": float(peak["anomaly_score"]),
                         "mean_residual_norm": mean_r, "excess_kwh": float((e["actual"] - e["forecast"]).sum()),
                         "night_share": night, "weekend_share": weekend})
    return pd.DataFrame(rows)
