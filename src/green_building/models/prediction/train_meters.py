"""Model 2 for every meter type: one XGBoost per meter x horizon (t+1h, t+24h), plus a feature ablation.

Electricity's published Model 2 (train.py, artifacts/models/phase1/prediction, Registry gba-prediction) is
NOT changed here. This module:

* trains the seven other meters (chilledwater, steam, hotwater, gas, water, irrigation, solar) with the
  same split, the same normalisation by the series' own past-168-hour mean, the same sampling and the
  same XGBoost settings as train.py;
* for each meter, fits two feature sets on the same rows:
    - "base": exactly train.py's features (own lags/rolling, 5 weather variables, calendar, 6 static);
    - "full": base + every other meter of the same building (value at the issue time and 24-h mean, each
      over that meter's own 168-h mean), precipDepth1HR/6HR + trace flag, wind direction as sin/cos,
      metadata with >= 10 % coverage plus missing flags, and the building's meter set (has_* flags).
      Solar adds a past-only clear-sky proxy (the highest of its own 24/48/168-h lags) and its product
      with the clear-sky fraction 1 - cloudCoverage/8. (Bobcat, the only solar site, has no lat/lng in
      BDG2, so no sun-position feature is computed.)
  The "full" model is the published one for the seven meters; "base" exists only for the ablation;
* electricity is run for the ablation only, on a fixed random sample of buildings (both feature sets on
  the same sample; nothing written to the electricity outputs);
* evaluates against persistence and seasonal naive on identical rows. Errors in kWh only for series whose
  unit is confirmed (electricity everywhere; chilledwater and hotwater at the sites listed in
  reports/phase1/data/units_check_kaggle.csv, see docs/DATA_CARD.md); everything else is reported as
  normalised errors (per-building nMAE = MAE / mean, CV(RMSE)) only;
* writes cross-fitted 2016 residuals for Model 3 (h = 1), like train.py.

Usage: python -m src.green_building.models.prediction.train_meters --meter steam [--meter gas ...]
       (one meter per process keeps memory low; metrics of other meters are kept)
"""
from __future__ import annotations

import gc
import json
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor

from src.green_building.config import load_config, path, splits
from src.green_building.features import timeseries as fts
from src.green_building.models.prediction import train as m2

EXTRA_WEATHER = ["precipDepth1HR", "precipDepth6HR", "precip_trace"]
MIN_META_COVERAGE = 0.10
ELECTRICITY_ABLATION_BUILDINGS = 500
META_CATEGORICAL = ["sub_primaryspaceusage", "industry", "heatingtype"]


# ------------------------------------------------------------------ units
def kwh_sites(meter: str, root: Path | None = None) -> set[str] | None:
    """Sites where this meter's stored values are confirmed kWh; None = all sites (electricity)."""
    if meter == "electricity":
        return None
    if meter not in ("chilledwater", "hotwater"):
        return set()
    rel = "reports/phase1/data/units_check_kaggle.csv"  # committed check, not a run output
    if root is None:
        from src.green_building.runtime_files import repo_path   # Vercel: reports are a runtime download
        p = repo_path(rel)
    else:
        p = root / rel
    u = pd.read_csv(p)
    return set(u.loc[u["meter"] == meter, "site"])  # DATA_CARD: raw/ = Kaggle x wiki factor -> kWh at these sites


# ------------------------------------------------------------------ features
def full_static(buildings: pd.DataFrame, ids: list[str], meters: list[str]) -> pd.DataFrame:
    """train.py's six static features + metadata with >= 10 % coverage + missing flags + meter set."""
    out = fts.building_static(buildings, ids)
    b = buildings.set_index("building_id").loc[ids].copy()
    for c in ["lng", "occupants", *META_CATEGORICAL, *(f"has_{m}" for m in meters)]:
        if c not in b:
            b[c] = np.nan
    out["lng"] = b["lng"].astype("float32")
    for c in META_CATEGORICAL:
        cats = sorted(buildings[c].fillna("Missing").astype(str).unique()) if c in buildings else ["Missing"]
        out[f"{c}_code"] = pd.Categorical(b[c].fillna("Missing").astype(str), categories=cats).codes.astype("float32")
    occ = pd.to_numeric(b["occupants"], errors="coerce")
    out["occupants_per_100sqm"] = (100 * occ / b["sqm"].clip(lower=1)).where(occ > 0).astype("float32")
    for c in ("yearbuilt", "numberoffloors", "occupants", "heatingtype", "lat"):
        out[f"missing_{c}"] = b[c].isna().astype("float32")
    for m in meters:
        out[f"has_{m}"] = b[f"has_{m}"].astype("float32").fillna(0)
    return out


def _wind_sin_cos(deg: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    r = np.deg2rad(deg.to_numpy(dtype="float32"))
    return np.sin(r).astype("float32"), np.cos(r).astype("float32")


@dataclass
class DesignX(m2.Design):
    """train.py's Design with a configurable static column list."""
    static_cols: list[str] = field(default_factory=lambda: list(m2.STATIC))

    @property
    def feature_names(self) -> list[str]:
        return list(self.wide) + ["log_scale"] + m2.CALENDAR + self.static_cols

    def rows(self, ti: np.ndarray, bi: np.ndarray) -> np.ndarray:
        cols = [self.wide[k][ti, bi] for k in self.wide]
        cols.append(np.log10(self.scale[ti, bi]))
        cols += [self.cal[c].to_numpy()[ti] for c in m2.CALENDAR]
        cols += [self.static[c].to_numpy()[bi] for c in self.static_cols]
        return np.column_stack(cols).astype("float32")


def build_design_x(h: int, meter: str, feature_set: str, y_wide: pd.DataFrame, weather: dict[str, pd.DataFrame],
                   static: pd.DataFrame, others: dict[str, pd.DataFrame] | None = None) -> DesignX:
    """Feature arrays for one meter. `weather` must hold m2.WEATHER (+ EXTRA_WEATHER and windDirection for
    "full"); `others` maps every other meter to a T x B frame for the same buildings (NaN where absent)."""
    base = m2.build_design(h, y_wide, {v: weather[v] for v in m2.WEATHER}, static)
    d = DesignX(**{k: getattr(base, k) for k in ("h", "index", "buildings", "y", "scale", "wide", "cal", "static")},
                static_cols=list(m2.STATIC))
    if feature_set == "base":
        return d
    for v in EXTRA_WEATHER:
        d.wide[v] = weather[v].to_numpy(dtype="float32")
    d.wide["wind_dir_sin"], d.wide["wind_dir_cos"] = _wind_sin_cos(weather["windDirection"])
    for o, ow in (others or {}).items():
        o_scale = fts.past_rolling(ow, 168, end_shift=h, stat="mean").to_numpy(dtype="float32")
        o_scale[~(o_scale > m2.EPS_SCALE)] = np.nan
        a = m2._shift32(ow.to_numpy(dtype="float32"), h)
        d.wide[f"x_{o}_lag"] = a / o_scale
        d.wide[f"x_{o}_roll24"] = fts.past_rolling(ow, 24, end_shift=h, stat="mean").to_numpy(dtype="float32") / o_scale
    if meter == "solar":
        env = np.fmax(np.fmax(d.wide.get("lag_24h", np.full_like(d.y, np.nan)), d.wide.get("lag_48h", np.full_like(d.y, np.nan))),
                      d.wide["lag_168h"])
        clear = 1 - np.clip(weather["cloudCoverage"].to_numpy(dtype="float32"), 0, 8) / 8
        d.wide["solar_envelope"] = env
        d.wide["solar_envelope_x_clear"] = env * clear
    d.static_cols = [c for c in static.columns]
    return d


def load_inputs(unified: Path, meter: str, feature_set: str, cfg: dict, buildings_subset: list[str] | None = None):
    y_wide = fts.load_meter_wide(unified, meter)
    if buildings_subset is not None:
        y_wide = y_wide[[b for b in buildings_subset if b in y_wide.columns]]
    buildings = pd.read_parquet(unified / "buildings.parquet")
    sites = buildings.set_index("building_id").loc[y_wide.columns, "site_id"]
    wvars = list(m2.WEATHER) + ([] if feature_set == "base" else EXTRA_WEATHER + ["windDirection"])
    weather = {v: fts.site_weather_wide(unified, v, sites, y_wide.index) for v in wvars}
    ids = list(y_wide.columns)
    if feature_set == "base":
        return y_wide, weather, fts.building_static(buildings, ids), None, sites
    others = {}
    for o in cfg["meters"]:
        if o == meter:
            continue
        ow = fts.load_meter_wide(unified, o)
        keep = [b for b in ids if b in ow.columns]
        if not keep:
            continue
        others[o] = ow.reindex(index=y_wide.index, columns=ids).astype("float32")
        del ow
    return y_wide, weather, full_static(buildings, ids, cfg["meters"]), others, sites


# ------------------------------------------------------------------ evaluation
def evaluate(f: pd.DataFrame, kwh: set[str] | None, sites: pd.Series) -> dict:
    """Pooled kWh errors on confirmed-kWh series only; per-building normalised errors on every series."""
    pb = m2.per_building(f, ["xgboost", "persistence", "seasonal_naive"])
    out = {"rows": int(len(f)), "buildings": int(len(pb)), "per_building": {
        "median_nmae": {c: float(pb[f"{c}_nmae"].median()) for c in ["xgboost", "persistence", "seasonal_naive"]},
        "median_nmbe_pct": {c: m2.median_nmbe_pct(pb[f"{c}_nmbe_pct"]) for c in ["xgboost", "persistence", "seasonal_naive"]},
        "median_cvrmse": {c: float(pb[f"{c}_cvrmse"].median()) for c in ["xgboost", "persistence", "seasonal_naive"]},
        "share_buildings_xgb_beats_persistence_mae": float((pb["xgboost_mae"] < pb["persistence_mae"]).mean()),
        "share_buildings_xgb_beats_seasonal_mae": float((pb["xgboost_mae"] < pb["seasonal_naive_mae"]).mean()),
    }}
    bsite = f["building_id"].astype(str).map(sites)
    conf = np.ones(len(f), bool) if kwh is None else bsite.isin(kwh).to_numpy()
    out["kwh_confirmed"] = {"series": int(f.loc[conf, "building_id"].nunique()), "rows": int(conf.sum())}
    if conf.any():
        g = f[conf]
        out["kwh_confirmed"].update({m: m2.metrics(g["actual"].to_numpy(), g[m].to_numpy()) for m in ["xgboost", "persistence", "seasonal_naive"]})
    pbm = out["per_building"]["median_nmae"]
    out["beats_persistence"] = bool(pbm["xgboost"] < pbm["persistence"])
    out["beats_seasonal_naive"] = bool(pbm["xgboost"] < pbm["seasonal_naive"])
    out["_per_building_frame"] = pb
    return out


# ------------------------------------------------------------------ run
def run_meter(meter: str, cfg: dict | None = None) -> dict:
    cfg = cfg or load_config()
    pc = cfg["prediction"]
    unified = path("unified", cfg)
    out_dir = path("outputs", cfg) / "prediction_meters" / meter
    model_dir = path("models", cfg) / "prediction_meters" / meter
    rep_dir = path("reports", cfg) / "prediction_meters"
    publish = meter != "electricity"
    for p in ([out_dir, model_dir] if publish else []) + [rep_dir]:
        p.mkdir(parents=True, exist_ok=True)
    sp = splits(cfg)
    kwh = kwh_sites(meter)
    subset = None
    if meter == "electricity":
        all_b = list(fts.load_meter_wide(unified, "electricity").columns)
        subset = sorted(np.random.default_rng(pc["seed"]).choice(all_b, min(ELECTRICITY_ABLATION_BUILDINGS, len(all_b)), replace=False).tolist())
    res: dict = {"meter": meter, "published": publish, "generated": datetime.now(timezone.utc).isoformat(),
                 "kwh_sites": "all" if kwh is None else sorted(kwh), "horizons": {}}
    if subset is not None:
        res["ablation_sample_buildings"] = len(subset)
    for h in pc["horizons"]:
        hres: dict = {}
        frames_full: list[pd.DataFrame] = []
        for fs in ("base", "full"):
            t0 = time.time()
            rng = np.random.default_rng(pc["seed"] + h)  # same stream for both sets -> identical sampled rows
            y_wide, weather, static, others, sites = load_inputs(unified, meter, fs, cfg, subset)
            d = build_design_x(h, meter, fs, y_wide, weather, static, others)
            del y_wide, weather, others
            gc.collect()
            ts = d.index
            m_train, m_val, m_test = (sp[s].mask(pd.Series(ts)).to_numpy() for s in ("train", "validation", "test"))
            ok_tr, ok_va, ok_te = m2.eligible(d, m_train), m2.eligible(d, m_val), m2.eligible(d, m_test)
            if ok_tr.sum() == 0 or ok_te.sum() == 0:
                hres[fs] = {"skipped": "no eligible train or test rows"}
                continue
            tr = m2.stratified_sample(ok_tr, pc["rows_per_building"], rng)
            va = m2.stratified_sample(ok_va, max(200, pc["rows_per_building"] // 5), rng)
            model = m2.fit_xgb(d, tr, va, pc["xgb"], pc["seed"])
            dummy_value = float(DummyRegressor(strategy="mean").fit(np.zeros((len(tr[0]), 1)), d.y[tr]).constant_.ravel()[0])
            r = {"features": d.feature_names, "n_features": len(d.feature_names), "train_sample_rows": int(len(tr[0])),
                 "best_iteration": int(model.best_iteration), "splits": {}}
            for name, ok in (("validation", ok_va), ("test", ok_te)):
                ti, bi = np.nonzero(ok)
                f = m2._frame(d, model, ti, bi, name, dummy_value)
                ev = evaluate(f, kwh, sites)
                pb = ev.pop("_per_building_frame")
                r["splits"][name] = ev
                if fs == "full" and publish:
                    pb.to_csv(rep_dir / f"per_building_{meter}_h{h}_{name}.csv", index=False, lineterminator="\n")
                    frames_full.append(f)
            if fs == "full" and publish:
                model.save_model(model_dir / f"xgb_h{h}.json")
                _write_text(model_dir / f"features_h{h}.json", json.dumps(d.feature_names))
                imp = pd.Series(model.feature_importances_, index=d.feature_names).sort_values(ascending=False)
                imp.to_csv(rep_dir / f"feature_importance_{meter}_h{h}.csv", header=["gain_share"], lineterminator="\n")
                r["top_features"] = imp.head(10).round(4).to_dict()
                if h == 1:  # cross-fitted 2016 predictions for Model 3
                    half = pd.Series(ts).lt(pd.Timestamp("2016-07-01")).to_numpy()
                    for fit_mask, pred_mask, label in ((m_train & ~half, m_train & half, "H1"), (m_train & half, m_train & ~half, "H2")):
                        s = m2.stratified_sample(m2.eligible(d, fit_mask), pc["rows_per_building"] // 2, rng)
                        if len(s[0]) == 0:
                            continue
                        cf = m2.fit_xgb(d, s, va, pc["xgb"], pc["seed"])
                        ti, bi = np.nonzero(m2.eligible(d, pred_mask))
                        frames_full.append(m2._frame(d, cf, ti, bi, "train_crossfit", dummy_value))
                        del cf
            r["seconds"] = round(time.time() - t0, 1)
            hres[fs] = r
            te = r["splits"]["test"]["per_building"]["median_nmae"]
            print(f"{meter} h={h} {fs}: test median nMAE xgb {te['xgboost']:.4f} | persistence {te['persistence']:.4f} "
                  f"| seasonal {te['seasonal_naive']:.4f} ({r['seconds']:.0f}s)", flush=True)
            del d, model, ok_tr, ok_va, ok_te
            gc.collect()
        if frames_full:
            preds = pd.concat(frames_full, ignore_index=True)
            for c in ("building_id", "split"):
                preds[c] = preds[c].astype("category")
            preds["residual"] = preds["actual"] - preds["xgboost"]
            preds["horizon_h"] = np.int8(h)
            m2.write_sorted(preds, out_dir / f"predictions_h{h}.parquet")
            del preds, frames_full
            gc.collect()
        if "base" in hres and "full" in hres and "splits" in hres["base"] and "splits" in hres["full"]:
            b, f = (hres[k]["splits"]["test"]["per_building"]["median_nmae"]["xgboost"] for k in ("base", "full"))
            hres["ablation"] = {"test_median_nmae_base": b, "test_median_nmae_full": f,
                                "relative_change": (f - b) / b if b else None}
        res["horizons"][str(h)] = hres
        _save(rep_dir, meter, res)
    return res


def _save(rep_dir: Path, meter: str, res: dict) -> None:
    p = rep_dir / "metrics.json"
    allm = json.loads(p.read_text()) if p.exists() else {"meters": {}}
    allm["meters"][meter] = res
    allm["generated"] = datetime.now(timezone.utc).isoformat()
    allm["meters"] = dict(sorted(allm["meters"].items()))
    _write_text(p, json.dumps(allm, indent=2, default=str))


def _write_text(p: Path, text: str) -> None:
    with open(p, "w", encoding="utf-8", newline="\n") as fh:  # LF on Windows too (.gitattributes)
        fh.write(text)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--meter", action="append", required=True)
    for m in ap.parse_args().meter:
        run_meter(m)
