"""Quick retrain for the Prediction tab: refit Model 2 for one building and meter on its recent (drifted) data.

The candidate continues boosting from the production model (XGBoost `xgb_model=`): the production trees are kept and
up to EXTRA_TREES trees are added, fitted on this building's last TRAIN_DAYS days up to 48 hours before the latest hour.
Both models are then scored on those last 48 hours, which the candidate never saw, against the simple guess of
repeating the last hour. The candidate is written to temporary server storage only (never the W&B Registry, never the
`production` alias): promotion needs the quality gates, the champion-vs-challenger rule on the full test set and an
approval record (docs/MODEL_VERSIONING.md), and a model trained on simulated drift is never promoted.
"""
from __future__ import annotations

import hashlib
import json
import tempfile
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

from src.green_building.live import data as D
from src.green_building.live import factors as F
from src.green_building.live import step as S
from src.green_building.models.prediction import train as m2
from src.green_building.serving import inference as inf

TRAIN_DAYS = 21
HOLDOUT_H = 48
EXTRA_TREES = 80
PARAMS = {"learning_rate": 0.1, "max_depth": 6, "subsample": 0.9, "colsample_bytree": 0.9, "min_child_weight": 3}
SEED = 42
STORE = Path(tempfile.gettempdir()) / "gba_live_candidates"


def _mae(a: np.ndarray, b: np.ndarray) -> Optional[float]:
    ok = np.isfinite(a) & np.isfinite(b)
    return float(np.mean(np.abs(a[ok] - b[ok]))) if ok.any() else None


def quick_retrain(building_id: str, meter: str, latest: str, drift: Optional[dict] = None) -> dict[str, Any]:
    from xgboost import XGBRegressor
    t_start = time.perf_counter()
    try:
        tl = pd.Timestamp(latest).floor("h")
    except (ValueError, TypeError) as exc:
        raise S.StepError(422, "latest must be a date and hour") from exc
    if meter not in D.meters():
        raise S.StepError(422, f"unknown meter {meter!r}")
    mt = S.meta(building_id)
    site = mt["site_id"]
    hold_from = tl - pd.Timedelta(hours=HOLDOUT_H - 1)
    train_from = hold_from - pd.Timedelta(days=TRAIN_DAYS)
    if train_from - pd.Timedelta(hours=S.HIST_H) < D.FIRST:
        raise S.StepError(422, "not enough history before this hour to retrain")
    try:
        dr = S.parse_drift(drift, train_from)
    except F.DriftError as exc:
        raise S.StepError(422, str(exc)) from exc
    full = D.building_hourly(building_id, site)
    onset = min((f.onset for f in dr.factors), default=train_from)
    pidx = full.loc[onset - pd.Timedelta(days=F.PROFILE_DAYS):onset - pd.Timedelta(hours=1)].index
    try:
        prof = F.profile(pidx, full.loc[pidx, meter].to_numpy(dtype=float))
    except F.DriftError as exc:
        raise S.StepError(422, str(exc)) from exc
    rows, w0 = D.window(building_id, site, train_from - pd.Timedelta(hours=S.HIST_H), tl)
    idx = rows.index
    y0 = rows[meter].to_numpy(dtype=float)
    res = F.apply(dr, idx, y0, w0, prof, S.m4_card(building_id, meter)) if dr.factors else F.Result(y0, w0, {}, [])
    others = {o: rows[o] for o in D.meters() if o != meter}
    try:
        d = inf.design(building_id, 1, pd.Series(res.readings, index=idx), res.weather, tl, meter, others)
        prod = inf._xgb(1, meter)
    except inf.InferenceError as exc:
        raise S.StepError(exc.status, str(exc)) from exc
    ok = m2.eligible(d, np.ones(len(d.index), dtype=bool))[:, 0]
    tr = np.flatnonzero(ok & (d.index >= train_from) & (d.index < hold_from))
    ho = np.flatnonzero(ok & (d.index >= hold_from))
    if len(tr) < 24 * 7 or len(ho) < 24:
        raise S.StepError(422, f"not enough usable hours to retrain (training {len(tr)}, held out {len(ho)}; need 168 and 24)")
    b0 = np.zeros(len(tr), dtype=int)
    X, yt = d.rows(tr, b0), d.target(tr, b0)
    cap = float(getattr(prod, "target_clip_", np.nanquantile(yt, 0.999)))
    cand = XGBRegressor(objective="reg:squarederror", n_estimators=EXTRA_TREES, random_state=SEED, n_jobs=2, **PARAMS)
    best = getattr(prod, "best_iteration", None)
    base = prod.get_booster()[: best + 1] if best is not None else prod.get_booster()   # the trees production predicts with
    base.set_attr(best_iteration=None, best_score=None)
    cand.fit(X, np.clip(yt, 0, cap), xgb_model=base)
    rounds = cand.get_booster().num_boosted_rounds()
    bh = np.zeros(len(ho), dtype=int)
    actual = d.y[ho, 0].astype(float)
    p_prod = m2.predict_kwh(prod, d, ho, bh)
    p_cand = np.clip(cand.predict(d.rows(ho, bh), iteration_range=(0, rounds)), 0, None) * d.scale[ho, 0]
    persist = d.y[ho - 1, 0].astype(float)
    mae_p, mae_c, mae_n = _mae(actual, p_prod), _mae(actual, p_cand), _mae(actual, persist)
    mean_use = float(np.nanmean(actual))
    pct = lambda v: None if v is None or mean_use <= 0 else round(100 * v / mean_use, 1)  # noqa: E731
    better = mae_c is not None and mae_p is not None and mae_c < mae_p
    words = (f"On the last {len(ho)} hours, which the retrained model never saw, it misses by {pct(mae_c)}% of average use; "
             f"the production model misses by {pct(mae_p)}% and simply repeating the last hour by {pct(mae_n)}%. ")
    words += ("The retrained candidate is better here." if better else
              "The retrained candidate is not better here, so there would be no reason to promote it.")
    key = json.dumps({"b": building_id, "m": meter, "t": f"{tl:%Y-%m-%dT%H}", "d": drift or {}}, sort_keys=True)
    cid = "live-" + hashlib.sha1(key.encode()).hexdigest()[:12]
    folder = STORE / cid
    folder.mkdir(parents=True, exist_ok=True)
    cand.save_model(folder / "xgb_h1.json")
    meta = {"candidate_id": cid, "status": "candidate", "model": f"gba-prediction{'' if meter == 'electricity' else '-' + meter}",
            "building_id": building_id, "meter": meter, "trained_on": {"from": f"{train_from:%Y-%m-%dT%H:00}", "to": f"{hold_from - pd.Timedelta(hours=1):%Y-%m-%dT%H:00}",
                                                                      "hours": int(len(tr)), "simulated_drift": bool(dr.factors)},
            "held_out": {"from": f"{hold_from:%Y-%m-%dT%H:00}", "to": f"{tl:%Y-%m-%dT%H:00}", "hours": int(len(ho))},
            "method": f"production model + {EXTRA_TREES} extra trees fitted on this building only (XGBoost continued training)",
            "mae": {"candidate": mae_c, "production": mae_p, "repeat_last_hour": mae_n},
            "error_pct_of_use": {"candidate": pct(mae_c), "production": pct(mae_p), "repeat_last_hour": pct(mae_n)},
            "better_than_production": better, "summary": words,
            "promotion": ("Not promoted, and it cannot be from here: promotion needs the quality gates, the "
                          "champion-vs-challenger rule on the full test set and an approval record. A model trained on "
                          "simulated drift is never promoted." if dr.factors else
                          "Not promoted: promotion needs the quality gates, champion-vs-challenger and an approval record."),
            "stored": "temporary server storage (not the model registry)", "seconds": round(time.perf_counter() - t_start, 2)}
    (folder / "candidate.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    meta["series"] = [{"t": f"{d.index[i]:%Y-%m-%dT%H:00}", "actual": S._f(a, 3), "production": S._f(p, 3), "candidate": S._f(c, 3)}
                      for i, a, p, c in zip(ho, actual, p_prod, p_cand)]
    return meta
