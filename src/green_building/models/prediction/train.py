"""Model 2 - Energy consumption prediction (XGBoost), horizons t+1h and t+24h.

Changes vs the original Model 2 (src/green_building/models/energy_prediction/):
* input = the unified panel (data/processed/unified), not the stand-alone feature parquet;
* training rows are a stratified random sample of up to N rows per building from 2016,
  replacing the first-1,000,000-rows sample that covered only 156 of 1,578 buildings;
* the target is scale-normalised by the building's own past-168-hour mean (known at forecast
  time), so one model serves buildings whose consumption differs by orders of magnitude;
* baselines: DummyRegressor (train mean), persistence (value h hours earlier) and seasonal
  naive (value 168 hours earlier), all scored on exactly the same rows as XGBoost;
* the test split (2017-07..12) is scored once; early stopping uses validation only;
* 2016 residuals for Model 3 are cross-fitted (train on one half-year, predict the other),
  so anomaly training never sees in-sample predictions.

Usage: python -m src.green_building.models.prediction.train [--horizon 1] [--horizon 24]
(one horizon per process keeps peak memory lower; metrics of the other horizon are kept)
"""
from __future__ import annotations

import gc
import json
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from xgboost import XGBRegressor

from src.green_building.config import load_config, path, splits
from src.green_building.features import timeseries as fts

WEATHER = ["airTemperature", "dewTemperature", "cloudCoverage", "windSpeed", "seaLvlPressure"]
STATIC = ["log_sqm", "usage_code", "site_code", "yearbuilt", "numberoffloors", "lat"]
CALENDAR = ["hour", "day_of_week", "month", "is_weekend", "hour_sin", "hour_cos", "dow_sin", "dow_cos", "doy_sin", "doy_cos"]
EPS_SCALE = 1e-3


def lag_set(h: int) -> list[int]:
    return [1, 2, 3, 24, 168] if h == 1 else [24, 25, 48, 168]


@dataclass
class Design:
    """Wide (T x B) feature arrays for one horizon; rows are extracted by (time, building) index."""
    h: int
    index: pd.DatetimeIndex
    buildings: list[str]
    y: np.ndarray
    scale: np.ndarray
    wide: dict[str, np.ndarray]
    cal: pd.DataFrame
    static: pd.DataFrame

    @property
    def feature_names(self) -> list[str]:
        return list(self.wide) + ["log_scale"] + CALENDAR + STATIC

    def rows(self, ti: np.ndarray, bi: np.ndarray) -> np.ndarray:
        cols = [self.wide[k][ti, bi] for k in self.wide]
        cols.append(np.log10(self.scale[ti, bi]))
        cols += [self.cal[c].to_numpy()[ti] for c in CALENDAR]
        cols += [self.static[c].to_numpy()[bi] for c in STATIC]
        return np.column_stack(cols).astype("float32")

    def target(self, ti, bi) -> np.ndarray:
        return self.y[ti, bi] / self.scale[ti, bi]


def _shift32(a: np.ndarray, k: int) -> np.ndarray:
    """a shifted down by k rows (row t holds a[t-k]); float32, NaN-padded. Same as DataFrame.shift(k)."""
    out = np.full_like(a, np.nan)
    out[k:] = a[:-k]
    return out


def build_design(h: int, y_wide: pd.DataFrame, weather: dict[str, pd.DataFrame], static: pd.DataFrame) -> Design:
    """Every array is float32 as soon as it is created (peak memory ~half of a float64 build)."""
    scale = fts.past_rolling(y_wide, 168, end_shift=h, stat="mean").to_numpy(dtype="float32")
    scale[~(scale > EPS_SCALE)] = np.nan
    y = y_wide.to_numpy(dtype="float32")
    wide: dict[str, np.ndarray] = {}
    for k in lag_set(h):
        if k < 1:
            raise ValueError("lags must be >= 1 hour")
        a = _shift32(y, k)
        np.divide(a, scale, out=a)
        wide[f"lag_{k}h"] = a
    for stat in ("mean", "std", "max"):
        a = fts.past_rolling(y_wide, 24, end_shift=h, stat=stat).to_numpy(dtype="float32")
        np.divide(a, scale, out=a)
        wide[f"roll_{stat}_24h"] = a
    for v in WEATHER:
        wide[v] = weather[v].to_numpy(dtype="float32")
    wide["temp_roll_mean_24h"] = weather["airTemperature"].rolling(24, min_periods=12).mean().to_numpy(dtype="float32")
    return Design(h, y_wide.index, list(y_wide.columns), y, scale, wide, fts.calendar(y_wide.index), static)


def eligible(d: Design, mask_t: np.ndarray, seasonal_lag: int = 168) -> np.ndarray:
    """Rows usable for scoring: observed target, persistence + seasonal baselines defined, valid scale."""
    obs = ~np.isnan(d.y)
    ok = obs & ~np.isnan(d.scale) & mask_t[:, None]
    ok[d.h:] &= obs[:-d.h]                      # persistence baseline defined
    ok[:d.h] = False
    ok[seasonal_lag:] &= obs[:-seasonal_lag]    # seasonal-naive baseline defined
    ok[:seasonal_lag] = False
    return ok


def stratified_sample(ok: np.ndarray, n_per_building: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    tis, bis = [], []
    for b in range(ok.shape[1]):
        t = np.flatnonzero(ok[:, b])
        if len(t) == 0:
            continue
        if len(t) > n_per_building:
            t = rng.choice(t, n_per_building, replace=False)
        tis.append(t)
        bis.append(np.full(len(t), b))
    return np.concatenate(tis), np.concatenate(bis)


def fit_xgb(d: Design, tr: tuple, va: tuple, params: dict, seed: int) -> XGBRegressor:
    Xtr, ytr = d.rows(*tr), d.target(*tr)
    cap = float(np.nanquantile(ytr, 0.999))  # training-only clip of extreme ratio spikes (documented)
    ytr = np.clip(ytr, 0, cap)
    Xva, yva = d.rows(*va), np.clip(d.target(*va), 0, cap)
    p = dict(params)
    esr = p.pop("early_stopping_rounds")
    model = XGBRegressor(objective="reg:squarederror", random_state=seed, n_jobs=-1, early_stopping_rounds=esr, **p)
    model.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
    model.set_params(early_stopping_rounds=None)
    model.target_clip_ = cap
    return model


def predict_kwh(model: XGBRegressor, d: Design, ti, bi, chunk: int = 2_000_000) -> np.ndarray:
    out = np.empty(len(ti), dtype="float64")
    for s in range(0, len(ti), chunk):
        sl = slice(s, s + chunk)
        out[sl] = np.clip(model.predict(d.rows(ti[sl], bi[sl])), 0, None) * d.scale[ti[sl], bi[sl]]
    return out


def nmbe_pct(y: np.ndarray, yhat: np.ndarray) -> float | None:
    """Forecast bias in percent: positive = underprediction; negative = overprediction.

    Use matched finite pairs; return None if no pairs or total actual is nonpositive.
    This forecasting metric uses n, not a fitted-parameter degrees-of-freedom correction.
    """
    y, yhat = np.asarray(y, dtype="float64"), np.asarray(yhat, dtype="float64")
    if y.shape != yhat.shape:
        raise ValueError("actual and forecast must have the same shape")
    valid = np.isfinite(y) & np.isfinite(yhat)
    actual, forecast = y[valid], yhat[valid]
    total = float(actual.sum())
    if not np.isfinite(total) or total <= 0:
        return None
    bias = float((actual - forecast).sum() / total * 100)
    return bias if np.isfinite(bias) else None


def median_nmbe_pct(values: pd.Series) -> float | None:
    valid = values.dropna()
    return float(valid.median()) if len(valid) else None


def metrics(y: np.ndarray, yhat: np.ndarray) -> dict[str, float | None]:
    y, yhat = np.asarray(y, dtype="float64"), np.asarray(yhat, dtype="float64")
    err = yhat - y
    ss_res, ss_tot = float(np.sum(err ** 2)), float(np.sum((y - y.mean()) ** 2))
    return {"rows": int(len(y)), "mae": float(np.mean(np.abs(err))), "rmse": float(np.sqrt(np.mean(err ** 2))),
            "r2": 1 - ss_res / ss_tot if ss_tot > 0 else float("nan"),
            "nmbe_pct": nmbe_pct(y, yhat)}


def write_sorted(frame: pd.DataFrame, target: Path, row_group_size: int = 100_000) -> None:
    """Sort by building/time so readers can filter one building via row-group statistics."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    frame = frame.sort_values(["building_id", "timestamp"], kind="stable").reset_index(drop=True)
    pq.write_table(pa.Table.from_pandas(frame, preserve_index=False), target, row_group_size=row_group_size, compression="zstd")


def per_building(frame: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    rows = []
    for b, g in frame.groupby("building_id", sort=False, observed=True):  # only buildings present in this split
        mean = g["actual"].mean()
        r = {"building_id": b, "rows": len(g), "mean_actual": mean}
        for c in cols:
            e = g[c].astype("float64") - g["actual"].astype("float64")
            rmse = float(np.sqrt(np.mean(e ** 2)))
            r[f"{c}_mae"], r[f"{c}_rmse"] = float(e.abs().mean()), rmse
            r[f"{c}_cvrmse"] = rmse / mean if mean > 0 else np.nan
            r[f"{c}_nmae"] = float(e.abs().mean()) / mean if mean > 0 else np.nan
            r[f"{c}_nmbe_pct"] = nmbe_pct(g["actual"].to_numpy(), g[c].to_numpy())
        rows.append(r)
    return pd.DataFrame(rows)


def _frame(d: Design, model, ti: np.ndarray, bi: np.ndarray, split: str, dummy_value: float) -> pd.DataFrame:
    """Prediction rows with compact dtypes: categorical ids, float32 values (memory ~1/4 of object/float64)."""
    h = d.h
    return pd.DataFrame({
        "building_id": pd.Categorical.from_codes(bi.astype("int32"), categories=d.buildings),
        "timestamp": d.index[ti],
        "split": pd.Categorical.from_codes(np.zeros(len(ti), dtype="int8"), categories=[split]),
        "actual": d.y[ti, bi], "xgboost": predict_kwh(model, d, ti, bi).astype("float32"),
        "persistence": d.y[ti - h, bi], "seasonal_naive": d.y[ti - 168, bi],
        "dummy": np.full(len(ti), dummy_value, dtype="float32")})


def _load_inputs(unified: Path):
    y_wide = fts.load_meter_wide(unified, "electricity")
    buildings = pd.read_parquet(unified / "buildings.parquet")
    sites = buildings.set_index("building_id").loc[y_wide.columns, "site_id"]
    weather = {v: fts.site_weather_wide(unified, v, sites, y_wide.index) for v in WEATHER}
    return y_wide, weather, fts.building_static(buildings, list(y_wide.columns))


def run(cfg: dict | None = None, horizons: list[int] | None = None) -> dict:
    """Train/evaluate the given horizons (default: all in config). Metrics of other horizons already in
    metrics.json are kept, so horizons can be run in separate processes to bound memory."""
    cfg = cfg or load_config()
    pc = cfg["prediction"]
    horizons = horizons or pc["horizons"]
    unified = path("unified", cfg)
    out_dir, model_dir, rep_dir = path("outputs", cfg) / "prediction", path("models", cfg) / "prediction", path("reports", cfg) / "prediction"
    for p in (out_dir, model_dir, rep_dir):
        p.mkdir(parents=True, exist_ok=True)
    sp = splits(cfg)
    metrics_path = rep_dir / "metrics.json"
    prev = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
    results: dict = {"generated": datetime.now(timezone.utc).isoformat(), "params": pc["xgb"],
                     "rows_per_building": pc["rows_per_building"],
                     "horizons": {k: v for k, v in prev.get("horizons", {}).items() if int(k) in pc["horizons"]}}
    for h in horizons:
        th = time.time()
        rng = np.random.default_rng(pc["seed"] + h)   # per-horizon stream: results do not depend on run order
        y_wide, weather, static = _load_inputs(unified)
        results["buildings_with_electricity"] = int(y_wide.shape[1])
        d = build_design(h, y_wide, weather, static)
        del y_wide, weather
        gc.collect()
        ts = d.index
        m_train, m_val, m_test = (sp[s].mask(pd.Series(ts)).to_numpy() for s in ("train", "validation", "test"))
        ok_tr, ok_va, ok_te = eligible(d, m_train), eligible(d, m_val), eligible(d, m_test)
        tr = stratified_sample(ok_tr, pc["rows_per_building"], rng)
        va = stratified_sample(ok_va, max(200, pc["rows_per_building"] // 5), rng)
        model = fit_xgb(d, tr, va, pc["xgb"], pc["seed"])
        dummy_value = float(DummyRegressor(strategy="mean").fit(np.zeros((len(tr[0]), 1)), d.y[tr]).constant_.ravel()[0])
        model.save_model(model_dir / f"xgb_h{h}.json")
        print(f"h={h}: model fitted ({time.time() - th:.0f}s)", flush=True)
        hres = {"train_sample_rows": int(len(tr[0])), "train_buildings": int(len(np.unique(tr[1]))),
                "best_iteration": int(model.best_iteration), "target_clip_ratio": model.target_clip_,
                "feature_names": d.feature_names, "splits": {}}
        del ok_tr
        frames = []
        for name, ok, m_split in (("validation", ok_va, m_val), ("test", ok_te, m_test)):
            ti, bi = np.nonzero(ok)
            f = _frame(d, model, ti, bi, name, dummy_value)
            hres["splits"][name] = {m: metrics(f["actual"].to_numpy(), f[m].to_numpy()) for m in ["xgboost", "persistence", "seasonal_naive", "dummy"]}
            hres["splits"][name]["buildings"] = int(f["building_id"].nunique())
            hres["splits"][name]["eligible_share_of_observed_targets"] = float(ok.sum() / (~np.isnan(d.y[m_split])).sum())
            pb = per_building(f, ["xgboost", "persistence", "seasonal_naive"])
            pb.to_csv(rep_dir / f"per_building_h{h}_{name}.csv", index=False)
            hres["splits"][name]["per_building"] = {
                "median_cvrmse": {c: float(pb[f"{c}_cvrmse"].median()) for c in ["xgboost", "persistence", "seasonal_naive"]},
                "median_nmae": {c: float(pb[f"{c}_nmae"].median()) for c in ["xgboost", "persistence", "seasonal_naive"]},
                "median_nmbe_pct": {c: median_nmbe_pct(pb[f"{c}_nmbe_pct"]) for c in ["xgboost", "persistence", "seasonal_naive"]},
                "share_buildings_xgb_beats_persistence_mae": float((pb["xgboost_mae"] < pb["persistence_mae"]).mean()),
                "share_buildings_xgb_beats_seasonal_mae": float((pb["xgboost_mae"] < pb["seasonal_naive_mae"]).mean()),
            }
            frames.append(f)
        if h == 1:  # cross-fitted 2016 predictions for Model 3 (never in-sample)
            half = pd.Series(ts).lt(pd.Timestamp("2016-07-01")).to_numpy()
            for fit_mask, pred_mask, label in ((m_train & ~half, m_train & half, "H1"), (m_train & half, m_train & ~half, "H2")):
                cf = fit_xgb(d, stratified_sample(eligible(d, fit_mask), pc["rows_per_building"] // 2, rng), va, pc["xgb"], pc["seed"])
                ti, bi = np.nonzero(eligible(d, pred_mask))
                f = _frame(d, cf, ti, bi, "train_crossfit", dummy_value)
                frames.append(f)
                hres[f"crossfit_{label}"] = metrics(f["actual"].to_numpy(), f["xgboost"].to_numpy())
                del cf
                print(f"h={h}: cross-fit {label} done ({time.time() - th:.0f}s)", flush=True)
        imp = pd.Series(model.feature_importances_, index=d.feature_names).sort_values(ascending=False)
        imp.to_csv(rep_dir / f"feature_importance_h{h}.csv", header=["gain_share"])
        hres["top_features"] = imp.head(10).round(4).to_dict()
        del d, model, ok_va, ok_te
        gc.collect()
        preds = pd.concat(frames, ignore_index=True)
        del frames, f
        for c in ("building_id", "split"):   # concat of differing categoricals falls back to object -> re-encode
            preds[c] = preds[c].astype("category")
        preds["residual"] = preds["actual"] - preds["xgboost"]
        preds["horizon_h"] = np.int8(h)
        write_sorted(preds, out_dir / f"predictions_h{h}.parquet")
        del preds
        gc.collect()
        hres["seconds"] = round(time.time() - th, 1)
        results["horizons"][str(h)] = hres
        print(f"h={h}: test {hres['splits']['test']['xgboost']} | persistence {hres['splits']['test']['persistence']}", flush=True)
        metrics_path.write_text(json.dumps(results, indent=2, default=str))  # partial results survive a crash

    results["horizons"] = dict(sorted(results["horizons"].items(), key=lambda kv: int(kv[0])))
    metrics_path.write_text(json.dumps(results, indent=2, default=str))
    _plots(results, out_dir, rep_dir)
    return results


def _plots(results: dict, out_dir: Path, rep_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, h in zip(axes, results["horizons"]):
        t = results["horizons"][h]["splits"]["test"]
        names = ["dummy", "seasonal_naive", "persistence", "xgboost"]
        ax.bar(names, [t[n]["mae"] for n in names], color=["#adb5bd", "#81b29a", "#e07a5f", "#2a6f97"])
        ax.set_title(f"Test MAE (kWh), t+{h}h")
        for i, n in enumerate(names):
            ax.text(i, t[n]["mae"], f"{t[n]['mae']:.1f}", ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    fig.savefig(rep_dir / "test_mae_vs_baselines.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizon", type=int, action="append", help="run only this horizon (repeatable); default: all")
    run(horizons=ap.parse_args().horizon)
