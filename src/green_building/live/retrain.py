"""Quick retrain for the Prediction tab: refit Model 2 for one building and meter on its recent (drifted) data.

Run as a script (scripts/quick_retrain.py, which the API starts as a separate process so its progress shows in the
server terminal and on the page) or in-process. Steps, each logged:
1. the building's last TRAIN_DAYS days up to 48 hours before the latest hour (with the simulated drift, if any);
2. settings chosen on the last VAL_H hours of that window (time-ordered; GRID of learning rate x tree depth, early
   stopping on validation MAE), never on the held-out hours;
3. the candidate continues boosting from the production model (XGBoost `xgb_model=`): the production trees are kept
   and the chosen number of trees is added, fitted on the whole training window;
4. production and candidate are scored on the last 48 hours, which the candidate never saw, against the simple guess
   of repeating the last hour. The candidate is written to temporary server storage only (never the W&B Registry, never the
`production` alias): promotion needs the quality gates, the champion-vs-challenger rule on the full test set and an
approval record (docs/MODEL_VERSIONING.md), and a model trained on simulated drift is never promoted.
"""
from __future__ import annotations

import hashlib
import json
import re
import tempfile
import time
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
import pandas as pd

from src.green_building.live import data as D
from src.green_building.live import factors as F
from src.green_building.live import step as S
from src.green_building.models.prediction import train as m2
from src.green_building.serving import inference as inf

TRAIN_DAYS = 21
HOLDOUT_H = 48
VAL_H = 72                     # settings are chosen on the last 72 training hours
MAX_EXTRA = 300                # at most this many trees added (early stopping decides)
EARLY_STOP = 30
GRID = [(0.03, 4), (0.03, 6), (0.1, 4), (0.1, 6), (0.2, 4), (0.2, 6)]   # (learning rate, tree depth)
PARAMS = {"subsample": 0.9, "colsample_bytree": 0.9, "min_child_weight": 3}
SEED = 42
STORE = Path(tempfile.gettempdir()) / "gba_live_candidates"
KEEP_CANDIDATES = 6     # on Vercel /tmp is small (dependencies + runtime files leave little room); older ones are removed


def prune_store(keep: int = KEEP_CANDIDATES) -> None:
    """Remove all but the newest `keep` candidate folders (a removed candidate is simply 'not found' afterwards)."""
    import shutil
    try:
        folders = sorted((d for d in STORE.iterdir() if d.is_dir()), key=lambda d: d.stat().st_mtime, reverse=True)
    except OSError:
        return
    for d in folders[keep:]:
        shutil.rmtree(d, ignore_errors=True)
Log = Callable[[str], None]


def _quiet(_: str) -> None:
    return None


class _Progress:
    """XGBoost callback: one log line every `every` added trees (the round number counts only the new trees)."""

    def __new__(cls, log: Log, every: int, total: int, label: str):
        import xgboost as xgb

        class P(xgb.callback.TrainingCallback):
            n = 0

            def after_iteration(self, model, epoch, evals_log):
                self.n += 1                     # new trees only (XGBoost's epoch numbering differs when continuing)
                r = self.n
                if r % every == 0 or r == total:
                    vals = [v[-1] for d in evals_log.values() for v in d.values()]
                    log(f"    tree {r:>3}/{total}  {label} {vals[0]:.4f}" if vals else f"    tree {r:>3}/{total}")
                return False
        return P()


@lru_cache(maxsize=16)
def load_candidate(candidate_id: str, building_id: str, meter: str):
    """A candidate written by quick_retrain (temporary server storage), for the replay's forecasts after the retrain."""
    from xgboost import XGBRegressor
    if not re.fullmatch(r"live-[0-9a-f]{12}", candidate_id or ""):
        raise S.StepError(422, "candidate must be an id returned by quick retrain")
    folder = STORE / candidate_id
    if not (folder / "xgb_h1.json").exists():
        raise S.StepError(409, "the retrained model is no longer on this server (temporary storage); press Quick retrain again")
    meta = json.loads((folder / "candidate.json").read_text(encoding="utf-8"))
    if meta.get("building_id") != building_id or meta.get("meter") != meter:
        raise S.StepError(422, "this retrained model belongs to another building or meter")
    m = XGBRegressor()
    m.load_model(folder / "xgb_h1.json")
    return m


def _mae(a: np.ndarray, b: np.ndarray) -> Optional[float]:
    ok = np.isfinite(a) & np.isfinite(b)
    return float(np.mean(np.abs(a[ok] - b[ok]))) if ok.any() else None


def quick_retrain(building_id: str, meter: str, latest: str, drift: Optional[dict] = None, log: Log = _quiet) -> dict[str, Any]:
    from xgboost import XGBRegressor
    t_start = time.perf_counter()
    log(f"Model 2 (XGBoost, next hour) for {building_id} / {meter}, retrain up to {latest}")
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
    log(f"loading hourly readings and weather {train_from - pd.Timedelta(hours=S.HIST_H):%Y-%m-%d} .. {tl:%Y-%m-%d %H:00} (site {site})")
    full = D.building_hourly(building_id, site)
    onset = min((f.onset for f in dr.factors), default=train_from)
    if dr.factors:
        log("applying the simulated drift: " + "; ".join(f"{F.CATALOG[f.key]['label']} from {f.onset:%Y-%m-%d %H:00}" for f in dr.factors))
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
    log("building the model's features (lags, calendar, weather, other meters)")
    try:
        d = inf.design(building_id, 1, pd.Series(res.readings, index=idx), res.weather, tl, meter, others)
        log("loading the production model")
        prod = inf._xgb(1, meter)
    except inf.InferenceError as exc:
        raise S.StepError(exc.status, str(exc)) from exc
    ok = m2.eligible(d, np.ones(len(d.index), dtype=bool))[:, 0]
    tr = np.flatnonzero(ok & (d.index >= train_from) & (d.index < hold_from))
    ho = np.flatnonzero(ok & (d.index >= hold_from))
    if len(tr) < 24 * 7 or len(ho) < 24:
        raise S.StepError(422, f"not enough usable hours to retrain (training {len(tr)}, held out {len(ho)}; need 168 and 24)")
    log(f"{len(tr)} training hours ({train_from:%Y-%m-%d %H:00} .. {hold_from - pd.Timedelta(hours=1):%Y-%m-%d %H:00}), "
        f"{len(ho)} held-out hours after them (never used for training or for choosing settings)")
    b0 = np.zeros(len(tr), dtype=int)
    X, yt = d.rows(tr, b0), d.target(tr, b0)
    cap = float(getattr(prod, "target_clip_", np.nanquantile(yt, 0.999)))
    yc = np.clip(yt, 0, cap)
    best = getattr(prod, "best_iteration", None)

    def base_booster():
        b = prod.get_booster()[: best + 1] if best is not None else prod.get_booster().copy()   # the trees production predicts with
        b.set_attr(best_iteration=None, best_score=None)
        return b
    base_rounds = base_booster().num_boosted_rounds()
    log(f"production model: {base_rounds} trees")

    # 2. settings, chosen on the last VAL_H training hours (time-ordered)
    va = d.index[tr] >= hold_from - pd.Timedelta(hours=VAL_H)
    if va.sum() < 24 or (~va).sum() < 24 * 5:
        raise S.StepError(422, "not enough usable hours to choose settings")
    log(f"choosing settings: {len(GRID)} combinations, fitted on {int((~va).sum())} hours, checked on the last {int(va.sum())} training hours")
    results = []
    for k, (lr, depth) in enumerate(GRID, 1):
        m = XGBRegressor(objective="reg:squarederror", n_estimators=MAX_EXTRA, learning_rate=lr, max_depth=depth,
                         random_state=SEED, n_jobs=2, eval_metric="mae", early_stopping_rounds=EARLY_STOP, **PARAMS)
        m.fit(X[~va], yc[~va], eval_set=[(X[va], yc[va])], xgb_model=base_booster(), verbose=False)
        it = int(m.best_iteration)
        pv = np.clip(m.predict(X[va], iteration_range=(0, it + 1)), 0, None) * d.scale[tr[va], 0]
        mae_v = _mae(d.y[tr[va], 0].astype(float), pv)
        mae_v = float("inf") if mae_v is None else mae_v
        extra = max(1, it + 1 - base_rounds)
        results.append((mae_v, lr, depth, extra))
        log(f"  {k}/{len(GRID)}  learning rate {lr:<4}  depth {depth}  ->  best after {extra:>3} new trees, "
            f"validation error {mae_v:.2f} {inf.unit(building_id, meter)}/h")
    mae_v, lr, depth, extra = min(results)
    log(f"chosen: learning rate {lr}, depth {depth}, {extra} new trees (validation error {mae_v:.2f})")

    # 3. the candidate: production + the chosen trees, fitted on the whole training window
    log(f"training the candidate on all {len(tr)} training hours")
    cand = XGBRegressor(objective="reg:squarederror", n_estimators=extra, learning_rate=lr, max_depth=depth,
                        random_state=SEED, n_jobs=2, eval_metric="mae",
                        callbacks=[_Progress(log, max(1, extra // 10), extra, "training error (scaled)")], **PARAMS)
    cand.fit(X, yc, eval_set=[(X, yc)], xgb_model=base_booster(), verbose=False)
    rounds = cand.get_booster().num_boosted_rounds()
    log(f"scoring production and candidate on the {len(ho)} held-out hours")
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
    prune_store(KEEP_CANDIDATES - 1)
    folder = STORE / cid
    folder.mkdir(parents=True, exist_ok=True)
    cand.save_model(folder / "xgb_h1.json")
    meta = {"candidate_id": cid, "status": "candidate", "model": f"gba-prediction{'' if meter == 'electricity' else '-' + meter}",
            "building_id": building_id, "meter": meter, "trained_on": {"from": f"{train_from:%Y-%m-%dT%H:00}", "to": f"{hold_from - pd.Timedelta(hours=1):%Y-%m-%dT%H:00}",
                                                                      "hours": int(len(tr)), "simulated_drift": bool(dr.factors)},
            "held_out": {"from": f"{hold_from:%Y-%m-%dT%H:00}", "to": f"{tl:%Y-%m-%dT%H:00}", "hours": int(len(ho))},
            "method": (f"production model + {extra} trees fitted on this building only (XGBoost continued training; learning rate "
                       f"{lr}, depth {depth}, chosen among {len(GRID)} settings on the last {VAL_H} training hours)"),
            "settings_tried": [{"learning_rate": a, "max_depth": b, "new_trees": int(c), "validation_error": S._f(v, 3)} for v, a, b, c in results],
            "mae": {"candidate": mae_c, "production": mae_p, "repeat_last_hour": mae_n},
            "error_pct_of_use": {"candidate": pct(mae_c), "production": pct(mae_p), "repeat_last_hour": pct(mae_n)},
            "better_than_production": better, "summary": words,
            "promotion": ("Not promoted, and it cannot be from here: promotion needs the quality gates, the "
                          "champion-vs-challenger rule on the full test set and an approval record. A model trained on "
                          "simulated drift is never promoted." if dr.factors else
                          "Not promoted: promotion needs the quality gates, champion-vs-challenger and an approval record."),
            "stored": "temporary server storage (not the model registry)", "seconds": round(time.perf_counter() - t_start, 2)}
    (folder / "candidate.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    load_candidate.cache_clear()
    log(f"held-out error: candidate {pct(mae_c)}% of use, production {pct(mae_p)}%, repeat-last-hour {pct(mae_n)}%")
    log(f"saved candidate {cid} to {folder} (temporary storage; not the registry, production unchanged)")
    log(f"done in {meta['seconds']} s")
    meta["series"] = [{"t": f"{d.index[i]:%Y-%m-%dT%H:00}", "actual": S._f(a, 3), "production": S._f(p, 3), "candidate": S._f(c, 3)}
                      for i, a, p, c in zip(ho, actual, p_prod, p_cand)]
    return meta
