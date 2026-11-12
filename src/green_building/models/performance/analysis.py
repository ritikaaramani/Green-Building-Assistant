"""Model 4 - Building performance analysis.

BDG2 has no supervised "performance" target, so performance is characterised directly:

A. Weather-normalised change-point models (per building x consumption meter, ASHRAE Guideline 14
   style). Daily consumption ~ baseload + heating slope * max(0, Th - T) + cooling slope *
   max(0, T - Tc) + weekend offset, with candidate forms 1P/3P-heating/3P-cooling/5P selected by
   BIC; slopes constrained >= 0; balance points searched on a 1 C grid. Fitted on 2016 only,
   evaluated out-of-period on 2017 H1 (validation) and H2 (test) with CV(RMSE), NMBE and R2
   against a 1P (mean + weekend) baseline.
B. Operating-schedule KPIs from 2016 hourly data: night-to-day ratio, weekend-to-weekday ratio,
   load factor (mean / p99), baseload (p5) and baseload ratio.
C. Indicator flags relative to peers (same meter and usage; thresholds = 75th percentile of the
   2016 peer distribution), used by the recommendation engine.
D. Random Forest driver analysis with a real target: daily electricity intensity
   (log10 kWh/m2/day) per building-day from weather, calendar and static metadata. Trained on
   2016, evaluated on validation/test against a peer-mean baseline; permutation importance on
   the validation split gives the cross-building drivers. Building identity is not a feature.

Usage: python -m src.green_building.models.performance.analysis
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance

from src.green_building.config import load_config, path, splits
from src.green_building.features import timeseries as fts

MIN_DAYS = 180


# ---------------------------------------------------------------- change-point models
def _design(T: np.ndarray, wk: np.ndarray, th: float | None, tc: float | None) -> np.ndarray:
    cols = [np.ones_like(T), wk]
    if th is not None:
        cols.append(np.maximum(0, th - T))
    if tc is not None:
        cols.append(np.maximum(0, T - tc))
    return np.column_stack(cols)


def fit_changepoint(T: np.ndarray, y: np.ndarray, wk: np.ndarray, grid: np.ndarray) -> dict:
    """Best of 1P/3PH/3PC/5P by BIC; non-negative heating/cooling slopes."""
    n = len(y)
    cands = [("1P", None, None)] + [("3PH", th, None) for th in grid] + [("3PC", None, tc) for tc in grid] + \
            [("5P", th, tc) for th in grid for tc in grid if tc > th]
    best = None
    for form, th, tc in cands:
        X = _design(T, wk, th, tc)
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        if (len(beta) > 2 and np.any(beta[2:] < 0)):
            continue
        rss = float(np.sum((y - X @ beta) ** 2))
        bic = n * np.log(max(rss, 1e-12) / n) + X.shape[1] * np.log(n) + (0 if th is None else np.log(n)) + (0 if tc is None else np.log(n))
        if best is None or bic < best["bic"]:
            best = {"form": form, "th": th, "tc": tc, "beta": beta, "bic": bic}
    b = best["beta"]
    best["baseload"] = float(b[0])
    best["weekend_offset"] = float(b[1])
    best["heating_slope"] = float(b[2]) if best["th"] is not None else 0.0
    best["cooling_slope"] = float(b[-1]) if best["tc"] is not None else 0.0
    return best


def predict_cp(fit: dict, T: np.ndarray, wk: np.ndarray) -> np.ndarray:
    return _design(T, wk, fit["th"], fit["tc"]) @ fit["beta"]


def fit_stats(y: np.ndarray, yhat: np.ndarray, n_params: int) -> dict:
    if len(y) < 10 or y.mean() <= 0:
        return {"n": int(len(y)), "cvrmse": np.nan, "nmbe": np.nan, "r2": np.nan}
    resid = y - yhat
    dof = max(len(y) - n_params, 1)
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    return {"n": int(len(y)), "cvrmse": float(np.sqrt(np.sum(resid ** 2) / dof) / y.mean()),
            "nmbe": float(resid.sum() / (dof * y.mean())), "r2": 1 - float(np.sum(resid ** 2)) / ss_tot if ss_tot > 0 else np.nan}


# ---------------------------------------------------------------- main
def run(cfg: dict | None = None, reuse_cards: bool = False) -> dict:
    """reuse_cards=True skips the change-point fits when performance.parquet already exists."""
    cfg = cfg or load_config()
    pc, dc = cfg["performance"], cfg["data"]
    unified = path("unified", cfg)
    out_dir, model_dir, rep_dir = path("outputs", cfg) / "performance", path("models", cfg) / "performance", path("reports", cfg) / "performance"
    for p in (out_dir, model_dir, rep_dir):
        p.mkdir(parents=True, exist_ok=True)
    sp = splits(cfg)
    daily = pd.read_parquet(unified / "building_daily.parquet")
    buildings = pd.read_parquet(unified / "buildings.parquet").set_index("building_id")
    daily["weekend"] = (daily["date"].dt.dayofweek >= 5).astype(float)
    grid = np.arange(pc["balance_points_c"][0], pc["balance_points_c"][1] + 1, 1.0)

    # normal-year temperature per site and day of year (mean of both years; weather is exogenous)
    w = daily.drop_duplicates(["site_id", "date"])[["site_id", "date", "temp_mean_c"]].dropna()
    w["doy"] = w["date"].dt.dayofyear.clip(upper=365)
    normal = w.groupby(["site_id", "doy"])["temp_mean_c"].mean()
    normal_days = pd.date_range("2017-01-01", periods=365)
    normal_wk = (normal_days.dayofweek >= 5).astype(float)

    cards = []
    # solar (generation) is profiled too, labelled indicative only and never flagged or used for recommendations
    meters = [] if (reuse_cards and (out_dir / "performance.parquet").exists()) else cfg["consumption_meters"] + [m for m in cfg["meters"] if m == "solar"]
    for meter in meters:
        col = f"{meter}_total"
        if col not in daily:
            continue
        sub = daily.loc[daily[col].notna() & daily["temp_mean_c"].notna(), ["building_id", "site_id", "date", "weekend", "temp_mean_c", col]]
        hourly = fts.load_meter_wide(unified, meter)
        hourly16 = hourly.loc[(hourly.index >= sp["train"].start) & (hourly.index < sp["train"].end)]
        for bid, g in sub.groupby("building_id"):
            tr = g[(g["date"] >= sp["train"].start) & (g["date"] < sp["train"].end)]
            if len(tr) < MIN_DAYS:
                continue
            y = tr[col].to_numpy()
            lo, hi = np.quantile(y, [0.01, 0.99])
            yw = np.clip(y, lo, hi)  # robust to single corrupt days
            fit = fit_changepoint(tr["temp_mean_c"].to_numpy(), yw, tr["weekend"].to_numpy(), grid)
            k = len(fit["beta"])
            base = {"beta": np.array([yw[tr["weekend"].to_numpy() == 0].mean() if (tr["weekend"] == 0).any() else yw.mean(), 0.0]), "th": None, "tc": None}
            base["beta"][1] = (yw[tr["weekend"].to_numpy() == 1].mean() - base["beta"][0]) if (tr["weekend"] == 1).any() else 0.0
            card = {"building_id": bid, "meter_type": meter, "unit": cfg["units"][meter], "site_id": tr["site_id"].iat[0],
                    "primaryspaceusage": buildings.loc[bid, "primaryspaceusage"], "sqm": buildings.loc[bid, "sqm"],
                    "indicative_only": meter == "solar", "train_days": len(tr), "model_form": fit["form"], "heating_balance_c": fit["th"], "cooling_balance_c": fit["tc"],
                    "baseload_daily": fit["baseload"], "weekend_offset_daily": fit["weekend_offset"],
                    "heating_slope_per_c_day": fit["heating_slope"], "cooling_slope_per_c_day": fit["cooling_slope"]}
            for name, (a, b) in (("train", (sp["train"].start, sp["train"].end)), ("validation", (sp["validation"].start, sp["validation"].end)),
                                 ("test", (sp["test"].start, sp["test"].end))):
                pg = g[(g["date"] >= a) & (g["date"] < b)]
                T, wk, yy = pg["temp_mean_c"].to_numpy(), pg["weekend"].to_numpy(), pg[col].to_numpy()
                s_cp = fit_stats(yy, predict_cp(fit, T, wk), k if name == "train" else 0)
                s_b = fit_stats(yy, predict_cp(base, T, wk), 2 if name == "train" else 0)
                card.update({f"{name}_cvrmse": s_cp["cvrmse"], f"{name}_nmbe": s_cp["nmbe"], f"{name}_r2": s_cp["r2"],
                             f"{name}_baseline_cvrmse": s_b["cvrmse"], f"{name}_days": s_cp["n"]})
            # weather-normalised annual consumption and weather-dependent share
            site = card["site_id"]
            Tn = np.array([normal.get((site, d), np.nan) for d in range(1, 366)])
            if np.isnan(Tn).sum() < 30:
                Tn = pd.Series(Tn).interpolate(limit_direction="both").to_numpy()
                annual = predict_cp(fit, Tn, normal_wk)
                heat = fit["heating_slope"] * np.maximum(0, (fit["th"] or 0) - Tn) if fit["th"] is not None else np.zeros(365)
                cool = fit["cooling_slope"] * np.maximum(0, Tn - (fit["tc"] or 0)) if fit["tc"] is not None else np.zeros(365)
                card["normalized_annual"] = float(annual.sum())
                card["normalized_annual_per_sqm"] = float(annual.sum() / card["sqm"]) if card["sqm"] else np.nan
                card["heating_share"] = float(heat.sum() / annual.sum()) if annual.sum() > 0 else np.nan
                card["cooling_share"] = float(cool.sum() / annual.sum()) if annual.sum() > 0 else np.nan
                card["baseload_share"] = float(fit["baseload"] * 365 / annual.sum()) if annual.sum() > 0 else np.nan
            if bid in hourly16.columns:
                card.update(fts.schedule_kpis(hourly16[bid], dc["night_hours"], dc["day_hours"]))
            cards.append(card)
        print(f"performance {meter}: {sum(c['meter_type'] == meter for c in cards)} cards", flush=True)
        del hourly, hourly16

    if not meters:
        perf = pd.read_parquet(out_dir / "performance.parquet")
    else:
        perf = _finalise_cards(pd.DataFrame(cards))
        perf.to_parquet(out_dir / "performance.parquet", index=False)
    reliable = perf["model_reliable"]

    cp_eval = {}
    for meter, g in perf.groupby("meter_type"):
        cp_eval[meter] = {"cards": int(len(g)), "forms": g["model_form"].value_counts().to_dict(),
                          **{f"median_{s}_cvrmse": float(g[f"{s}_cvrmse"].median()) for s in ["train", "validation", "test"]},
                          **{f"median_{s}_baseline_cvrmse": float(g[f"{s}_baseline_cvrmse"].median()) for s in ["validation", "test"]},
                          "share_beats_baseline_test": float((g["test_cvrmse"] < g["test_baseline_cvrmse"]).mean()),
                          "share_reliable_val_cvrmse_le_0.30": float(reliable[g.index].mean()),
                          "indicative_only": bool(meter == "solar"),
                          "flags": {f: int(g[f].sum()) for f in ["flag_high_after_hours", "flag_weekend_operation", "flag_high_baseload", "flag_weather_sensitive"]}}
    rf_eval = random_forest_drivers(daily, buildings, sp, pc, model_dir, rep_dir)
    result = {"generated": datetime.now(timezone.utc).isoformat(), "changepoint": cp_eval, "random_forest_drivers": rf_eval}
    with open((rep_dir / "metrics.json"), "w", encoding="utf-8", newline="\n") as fh:  # LF on Windows too
        fh.write(json.dumps(result, indent=2, default=str))
    return result


def _finalise_cards(perf: pd.DataFrame) -> pd.DataFrame:
    """Peer-relative flags (thresholds from the 2016 distribution within meter x usage)."""
    perf["weather_share"] = perf[["heating_share", "cooling_share"]].sum(axis=1, min_count=1)
    # peer-relative indicator thresholds (2016 distribution within meter x usage; fallback meter)
    for kpi in ["night_to_day_ratio", "weekend_to_weekday_ratio", "baseload_ratio"]:
        q = perf.groupby(["meter_type", "primaryspaceusage"])[kpi].transform(lambda s: s.quantile(0.75) if s.notna().sum() >= 10 else np.nan)
        q = q.fillna(perf.groupby("meter_type")[kpi].transform(lambda s: s.quantile(0.75)))
        perf[f"{kpi}_peer_p75"] = q
    perf["flag_high_after_hours"] = perf["night_to_day_ratio"] > perf["night_to_day_ratio_peer_p75"]
    perf["flag_weekend_operation"] = perf["weekend_to_weekday_ratio"] > perf["weekend_to_weekday_ratio_peer_p75"]
    perf["flag_high_baseload"] = perf["baseload_ratio"] > perf["baseload_ratio_peer_p75"]
    reliable = perf["validation_cvrmse"] <= 0.30
    perf["flag_weather_sensitive"] = reliable & (perf["weather_share"] >= 0.40)
    perf["model_reliable"] = reliable
    if "indicative_only" in perf:  # solar: generation profile only, no consumption flags
        ind = perf["indicative_only"].fillna(False).astype(bool)
        perf["indicative_only"] = ind
        for f in ["flag_high_after_hours", "flag_weekend_operation", "flag_high_baseload", "flag_weather_sensitive"]:
            perf.loc[ind, f] = False
    return perf


def random_forest_drivers(daily, buildings, sp, pc, model_dir, rep_dir) -> dict:
    d = daily[daily["electricity_total"].notna() & daily["temp_mean_c"].notna() & (daily["electricity_total"] > 0)].copy()
    d["target"] = np.log10(d["electricity_total"] / d["sqm"])
    d = d[np.isfinite(d["target"])]
    stat = fts.building_static(buildings.reset_index(), sorted(d["building_id"].unique()))
    d = d.join(stat, on="building_id")
    d["day_of_week"] = d["date"].dt.dayofweek
    d["month"] = d["date"].dt.month
    d["doy_sin"], d["doy_cos"] = np.sin(2 * np.pi * d["date"].dt.dayofyear / 365.25), np.cos(2 * np.pi * d["date"].dt.dayofyear / 365.25)
    feats = ["temp_mean_c", "hdd", "cdd", "dew_mean_c", "weekend", "day_of_week", "month", "doy_sin", "doy_cos",
             "log_sqm", "usage_code", "site_code", "yearbuilt", "numberoffloors", "lat"]
    parts = {n: d[(d["date"] >= s.start) & (d["date"] < s.end)] for n, s in sp.items()}
    tr = parts["train"].sample(n=min(400_000, len(parts["train"])), random_state=pc["seed"])
    rf = RandomForestRegressor(random_state=pc["seed"], n_jobs=-1, **pc["rf"]).fit(tr[feats], tr["target"])
    joblib.dump({"model": rf, "features": feats, "target": "log10 daily electricity kWh per m2"}, model_dir / "rf_drivers.joblib", compress=3)
    peer = parts["train"].groupby("usage_code")["target"].mean()
    res = {"train_rows": int(len(tr)), "features": feats}
    for n in ["validation", "test"]:
        p = parts[n]
        pred, base = rf.predict(p[feats]), p["usage_code"].map(peer).fillna(parts["train"]["target"].mean()).to_numpy()
        y = p["target"].to_numpy()
        res[n] = {"rows": int(len(p)), "buildings": int(p["building_id"].nunique()),
                  "rf": {"mae_log10": float(np.mean(np.abs(pred - y))), "r2": float(1 - np.sum((pred - y) ** 2) / np.sum((y - y.mean()) ** 2)),
                         "median_abs_pct_error": float(np.median(np.abs(10 ** (pred - y) - 1)))},
                  "peer_mean_baseline": {"mae_log10": float(np.mean(np.abs(base - y))), "r2": float(1 - np.sum((base - y) ** 2) / np.sum((y - y.mean()) ** 2)),
                                         "median_abs_pct_error": float(np.median(np.abs(10 ** (base - y) - 1)))}}
    va = parts["validation"].sample(n=min(60_000, len(parts["validation"])), random_state=pc["seed"])
    pi = permutation_importance(rf, va[feats], va["target"], n_repeats=3, random_state=pc["seed"], n_jobs=-1)
    imp = pd.DataFrame({"feature": feats, "importance_mean": pi.importances_mean, "importance_std": pi.importances_std}).sort_values("importance_mean", ascending=False)
    imp.to_csv(rep_dir / "rf_driver_importance.csv", index=False, lineterminator="\n")  # LF on Windows too
    res["drivers_permutation_importance_validation"] = imp.head(10).set_index("feature")["importance_mean"].round(4).to_dict()
    return res


if __name__ == "__main__":
    import sys
    print(json.dumps(run(reuse_cards="--reuse-cards" in sys.argv), indent=1, default=str)[:5000])
