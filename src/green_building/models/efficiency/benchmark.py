"""Model 1 - Energy efficiency assessment on BDG2 (peer-relative benchmark).

Why no classifier: BDG2 has efficiency labels for only 163 (ENERGY STAR, one site) and 184
(letter rating, five UK/IE sites) of 1,636 buildings, so a supervised Logistic Regression /
Random Forest would learn site identity, and a label derived from consumption and predicted
from consumption would be circular. Instead, each building-meter is placed in the intensity
distribution of comparable buildings learned from the TRAIN year only (2016).

Method (per consumption meter; solar excluded as it is generation):
1. intensity = month-balanced mean daily consumption x 365.25 / floor area (sqm). Daily totals are
   the coverage-gated values from building_daily; each building's days are winsorised at its own
   1st/99th percentile so single corrupt days (BDG2 chilled-water/steam spikes) cannot dominate.
   Needs >= 9 months with >= 10 valid days and train coverage >= 50%.
2. peer group: electricity (kWh, unit confirmed) -> same primary space usage across all sites;
   other meters (units unconfirmed, assumed consistent within a site's metering system) ->
   same site and usage, else same site. Groups need >= `min_peer_group` buildings.
3. efficiency percentile = share of peers with HIGHER intensity (100 = least energy-intensive).
   Bands: inefficient < 33.3 <= typical < 66.7 <= efficient.
4. confidence = share of 200 month-stratified bootstrap resamples of the building's own days that
   land in the same band (peer distribution fixed). Low confidence -> band reported as "uncertain".

Evaluation (no labels invented): (a) temporal stability - 2017 intensity scored against the 2016
peer distribution; (b) external validity - rank agreement with ENERGY STAR score (Hog) and the
A-G rating (UK/IE sites), used only as checks; (c) baseline - global intensity rank without peers.

The CBECS-based classifier (models/efficiency/model1_*) is a separate, design-based module trained
on U.S. CBECS 2018 survey data; it is NOT trained on BDG2 and cannot score BDG2 buildings.

Usage: python -m src.green_building.models.efficiency.benchmark
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src.green_building.config import load_config, path, splits
from src.green_building.monitoring.compute import dead_all_year

BANDS = ("inefficient", "typical", "efficient")
RATING_ORDER = {"A": 1, "B": 2, "C": 3, "C1": 3, "D": 4, "D1": 4, "E": 5, "F": 6, "G": 7}


def band_of(pct: np.ndarray, cuts: list[float]) -> np.ndarray:
    return np.where(pct < cuts[0], BANDS[0], np.where(pct < cuts[1], BANDS[1], BANDS[2]))


def monthly_intensity(days: pd.DataFrame, value: str, sqm: float, min_months: int = 9, min_days: int = 10) -> float:
    v = days[value]
    lo, hi = v.quantile(0.01), v.quantile(0.99)
    m = days.assign(v=v.clip(lo, hi)).groupby(days["date"].dt.month)["v"].agg(["mean", "count"])
    m = m[m["count"] >= min_days]
    if len(m) < min_months or not sqm or sqm <= 0:
        return np.nan
    return float(m["mean"].mean() * 365.25 / sqm)


def bootstrap_intensity(days: pd.DataFrame, value: str, sqm: float, n: int, rng: np.random.Generator, min_days: int = 10) -> np.ndarray:
    v = days[value]
    vals = v.clip(v.quantile(0.01), v.quantile(0.99)).to_numpy()
    months = days["date"].dt.month.to_numpy()
    means = []
    for mo in np.unique(months):
        x = vals[months == mo]
        if len(x) < min_days:
            continue
        means.append(x[rng.integers(0, len(x), size=(n, len(x)))].mean(axis=1))
    return np.mean(means, axis=0) * 365.25 / sqm


def percentile_in(peer_values: np.ndarray, x: np.ndarray | float) -> np.ndarray:
    """Share (0-100) of peers with strictly higher intensity, ties counted half."""
    pv = np.sort(peer_values)
    x = np.atleast_1d(x)
    higher = len(pv) - np.searchsorted(pv, x, side="right")
    ties = np.searchsorted(pv, x, side="right") - np.searchsorted(pv, x, side="left")
    return 100.0 * (higher + 0.5 * ties) / len(pv)


def intensities(daily: pd.DataFrame, meter: str, period: tuple, buildings: pd.DataFrame, min_cov: float) -> pd.DataFrame:
    d = daily[(daily["date"] >= period[0]) & (daily["date"] < period[1])]
    col = f"{meter}_total"
    n_days = d["date"].nunique()
    rows = []
    for bid, g in d[d[col].notna()].groupby("building_id"):
        cov = len(g) / n_days
        meta = buildings.loc[bid]
        inten = monthly_intensity(g, col, meta["sqm"]) if cov >= min_cov else np.nan
        rows.append({"building_id": bid, "coverage": cov, "intensity": inten})
    return pd.DataFrame(rows)


def solar_indicative(daily: pd.DataFrame, buildings: pd.DataFrame, train: tuple, year2: tuple, min_cov: float, cfg: dict) -> pd.DataFrame:
    """Solar generation per m2 (kWh/m2/yr) for the few solar buildings, labelled indicative only (no peer percentile)."""
    if "solar_total" not in daily:
        return pd.DataFrame()
    t16 = intensities(daily, "solar", train, buildings, min_cov).dropna(subset=["intensity"])
    if t16.empty:
        return pd.DataFrame()
    t17 = intensities(daily, "solar", year2, buildings, min_cov).set_index("building_id")["intensity"] if len(daily) else pd.Series(dtype=float)
    med = float(t16["intensity"].median())
    sites = t16["building_id"].map(buildings["site_id"])
    return pd.DataFrame({
        "building_id": t16["building_id"], "meter_type": "solar", "unit": cfg["units"]["solar"], "site_id": sites,
        "primaryspaceusage": t16["building_id"].map(buildings["primaryspaceusage"]),
        "peer_group": "solar buildings (" + sites + "), indicative only", "peer_n": len(t16),
        "train_coverage": t16["coverage"].round(4), "intensity_per_sqm_yr": t16["intensity"], "peer_median_intensity": med,
        "intensity_vs_peer_median": t16["intensity"] / med if med > 0 else np.nan,
        "efficiency_percentile": np.nan, "efficiency_band_raw": None, "confidence": np.nan, "percentile_ci_low": np.nan,
        "percentile_ci_high": np.nan, "intensity_2017": t16["building_id"].map(t17), "efficiency_percentile_2017": np.nan,
        "global_percentile_baseline": np.nan, "confidence_level": "n/a", "efficiency_band": "indicative", "band_2017": None})


def run(cfg: dict | None = None) -> dict:
    cfg = cfg or load_config()
    ec = cfg["efficiency"]
    rng = np.random.default_rng(ec["seed"])
    unified = path("unified", cfg)
    out_dir, model_dir, rep_dir = path("outputs", cfg) / "efficiency", path("models", cfg) / "efficiency", path("reports", cfg) / "efficiency"
    for p in (out_dir, model_dir, rep_dir):
        p.mkdir(parents=True, exist_ok=True)
    daily = pd.read_parquet(unified / "building_daily.parquet")
    buildings = pd.read_parquet(unified / "buildings.parquet").set_index("building_id")
    sp = splits(cfg)
    train = (sp["train"].start, sp["train"].end)
    year2 = (sp["validation"].start, sp["test"].end)  # 2017 = validation + test periods
    min_cov = cfg["data"]["min_train_coverage"]
    usage = buildings["primaryspaceusage"].fillna("Missing")

    outputs, peers_rows, evaluation = [], [], {"generated": datetime.now(timezone.utc).isoformat(), "meters": {}}
    excluded_rows, no_valid = [], {}
    for meter in cfg["consumption_meters"]:
        t16 = intensities(daily, meter, train, buildings, min_cov)
        if t16.empty:
            continue
        t16["site_id"] = t16["building_id"].map(buildings["site_id"])
        t16["usage"] = t16["building_id"].map(usage)
        elig = t16.dropna(subset=["intensity"]).copy()
        # no valid readings: dead in every week of the reference year (fixed dead-meter rule) or intensity exactly 0.
        # Such a meter would rank as the most efficient of its peers; it gets band "check_data" (reason
        # no_valid_readings) instead of a percentile and is left out of the peer groups.
        ref_year = pd.Timestamp(train[0]).year
        dead = dead_all_year(meter, ref_year, cfg)
        novalid = elig["building_id"].isin(dead) | (elig["intensity"] == 0)
        for _, r in elig[novalid].iterrows():
            excluded_rows.append({
                "building_id": r["building_id"], "meter_type": meter, "unit": cfg["units"][meter], "site_id": r["site_id"],
                "primaryspaceusage": r["usage"], "peer_group": None, "peer_n": np.nan,
                "train_coverage": round(r["coverage"], 4), "intensity_per_sqm_yr": r["intensity"],
                "peer_median_intensity": np.nan, "intensity_vs_peer_median": np.nan, "efficiency_percentile": np.nan,
                "efficiency_band_raw": None, "confidence": np.nan, "percentile_ci_low": np.nan, "percentile_ci_high": np.nan,
                "intensity_2017": np.nan, "efficiency_percentile_2017": np.nan, "global_percentile_baseline": np.nan,
                "dead_all_reference_year": r["building_id"] in dead})
        no_valid[meter] = {"dead_all_reference_year": int(elig.loc[novalid, "building_id"].isin(dead).sum()),
                           "intensity_zero": int((elig.loc[novalid, "intensity"] == 0).sum()), "excluded": int(novalid.sum())}
        elig = elig[~novalid]
        # peer group assignment (learned on 2016)
        if meter == "electricity":
            key = elig["usage"]
            fallback = pd.Series("All buildings", index=elig.index)
        else:
            key = elig["site_id"] + " / " + elig["usage"]
            fallback = elig["site_id"] + " / all usages"
        n_key = key.map(key.value_counts())
        n_fb = fallback.map(fallback.value_counts())
        elig["peer_group"] = np.where(n_key >= ec["min_peer_group"], key, np.where(n_fb >= ec["min_peer_group"], fallback, None))
        elig = elig[elig["peer_group"].notna()]
        groups = {g: grp["intensity"].to_numpy() for g, grp in elig.groupby("peer_group")}
        for g, v in groups.items():
            peers_rows.append({"meter_type": meter, "peer_group": g, "n": len(v), "median_intensity": float(np.median(v)),
                               "p33": float(np.percentile(v, 33.333)), "p67": float(np.percentile(v, 66.667))})
        # 2017 intensity scored against the 2016 peer distribution
        t17 = intensities(daily, meter, year2, buildings, min_cov).set_index("building_id")
        d16 = daily[(daily["date"] >= train[0]) & (daily["date"] < train[1])]
        for _, r in elig.iterrows():
            peer = groups[r["peer_group"]]
            pct = float(percentile_in(peer, r["intensity"])[0])
            g = d16.loc[(d16["building_id"] == r["building_id"]) & d16[f"{meter}_total"].notna(), ["date", f"{meter}_total"]]
            boot = bootstrap_intensity(g, f"{meter}_total", buildings.loc[r["building_id"], "sqm"], ec["bootstrap"], rng)
            boot_pct = percentile_in(peer, boot)
            band = band_of(np.array([pct]), ec["bands"])[0]
            conf = float(np.mean(band_of(boot_pct, ec["bands"]) == band))
            i17 = t17["intensity"].get(r["building_id"], np.nan)
            outputs.append({
                "building_id": r["building_id"], "meter_type": meter, "unit": cfg["units"][meter],
                "site_id": r["site_id"], "primaryspaceusage": r["usage"], "peer_group": r["peer_group"], "peer_n": len(peer),
                "train_coverage": round(r["coverage"], 4), "intensity_per_sqm_yr": r["intensity"],
                "peer_median_intensity": float(np.median(peer)),
                "intensity_vs_peer_median": r["intensity"] / float(np.median(peer)) if np.median(peer) > 0 else np.nan,
                "efficiency_percentile": round(pct, 2), "efficiency_band_raw": band,
                "confidence": round(conf, 3),
                "percentile_ci_low": float(np.percentile(boot_pct, 5)), "percentile_ci_high": float(np.percentile(boot_pct, 95)),
                "intensity_2017": i17,
                "efficiency_percentile_2017": float(percentile_in(peer, i17)[0]) if pd.notna(i17) else np.nan,
                "global_percentile_baseline": float(percentile_in(elig["intensity"].to_numpy(), r["intensity"])[0]),
            })
        print(f"efficiency {meter}: {len(elig)} assessed of {len(t16)} with data", flush=True)

    out = pd.DataFrame(outputs)
    out["confidence_level"] = np.select([out["confidence"] >= 0.9, out["confidence"] >= 0.7], ["high", "medium"], "low")
    out["efficiency_band"] = np.where(out["confidence_level"] == "low", "uncertain", out["efficiency_band_raw"])
    # far outside the peer group (strictly above check_data_ratio x the peer median): far more often a metering or
    # floor-area error than a real difference -> "check_data", not ranked as inefficient. efficiency_band_raw (and so
    # the stability / band-agreement evaluation) is unchanged.
    too_high = out["intensity_vs_peer_median"] > ec.get("check_data_ratio", np.inf)
    out["efficiency_band"] = np.where(too_high, "check_data", out["efficiency_band"])
    out["check_data_reason"] = np.where(too_high, "too_high", None)
    out["dead_all_reference_year"] = False
    if excluded_rows:
        nv = pd.DataFrame(excluded_rows).assign(confidence_level="n/a", efficiency_band="check_data",
                                                check_data_reason="no_valid_readings")
        out = pd.concat([out, nv[out.columns]], ignore_index=True)
    solar = solar_indicative(daily, buildings, train, year2, min_cov, cfg)
    if len(solar):
        out = pd.concat([out, solar], ignore_index=True)
    out["band_2017"] = np.where(out["efficiency_percentile_2017"].notna(), band_of(out["efficiency_percentile_2017"].fillna(0).to_numpy(), ec["bands"]), None)
    out.to_parquet(out_dir / "efficiency.parquet", index=False)
    pd.DataFrame(peers_rows).to_parquet(model_dir / "peer_distributions.parquet", index=False)

    # ---- evaluation
    for meter, g in out[out["meter_type"] != "solar"].groupby("meter_type"):
        both = g.dropna(subset=["efficiency_percentile_2017"])
        conf_hi = both[both["confidence_level"] == "high"]
        evaluation["meters"][meter] = {
            "assessed": int(len(g)), "bands": g["efficiency_band"].value_counts().to_dict(),
            "check_data_reasons": g["check_data_reason"].value_counts().to_dict(),
            "no_valid_readings": no_valid.get(meter, {}),
            "confidence_levels": g["confidence_level"].value_counts().to_dict(),
            "stability_spearman_2016_vs_2017": float(spearmanr(both["efficiency_percentile"], both["efficiency_percentile_2017"]).correlation) if len(both) > 5 else None,
            "band_agreement_2017": float((both["efficiency_band_raw"] == both["band_2017"]).mean()) if len(both) else None,
            "band_agreement_2017_high_confidence": float((conf_hi["efficiency_band_raw"] == conf_hi["band_2017"]).mean()) if len(conf_hi) else None,
            "buildings_scored_2017": int(len(both)),
        }
    if len(solar):
        evaluation["meters"]["solar"] = {
            "assessed": int(len(solar)), "bands": {"indicative": int(len(solar))}, "indicative_only": True,
            "sites": sorted(solar["site_id"].unique()),
            "note": "Solar is generation, not consumption: generation per m2 of floor area, compared only with the other solar "
                    "buildings (fewer than min_peer_group), so no percentile, band or confidence is given."}
    ext = {}
    el = out[out["meter_type"] == "electricity"].set_index("building_id")
    for name, col, transform, expect in (("energystar_score_hog", "energystarscore", lambda s: s, "positive"),
                                         ("rating_letter_uk_ie", "rating", lambda s: s.map(RATING_ORDER), "negative")):
        lab = transform(buildings[col]).dropna()
        j = el.join(lab.rename("label"), how="inner").dropna(subset=["label"])
        if len(j) >= 10:
            ext[name] = {"n": int(len(j)), "expected_sign": expect,
                         "spearman_peer_percentile": float(spearmanr(j["efficiency_percentile"], j["label"]).correlation),
                         "spearman_global_baseline": float(spearmanr(j["global_percentile_baseline"], j["label"]).correlation)}
    evaluation["external_validity_electricity"] = ext
    evaluation["note"] = ("Labels are used only as external checks, never for fitting. ENERGY STAR: higher = better "
                          "(expect positive correlation with efficiency percentile). Rating A=1..G=7: lower = better "
                          "(expect negative correlation).")
    with open((rep_dir / "metrics.json"), "w", encoding="utf-8", newline="\n") as fh:  # LF on Windows too
        fh.write(json.dumps(evaluation, indent=2, default=str))
    return evaluation


if __name__ == "__main__":
    print(json.dumps(run(), indent=1, default=str)[:4000])
