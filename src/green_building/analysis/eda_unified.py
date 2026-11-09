"""Multi-meter EDA on the unified BDG2 tables -> reports/phase1/eda_report.md + figures.

Covers all eight meters (not only electricity): availability and missingness, distributions,
building- and site-level intensity, building usage categories, weather relationships,
hourly/weekly/seasonal patterns. Descriptive only; no model fitting.

Usage: python -m src.green_building.analysis.eda_unified
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.dataset as ds

from src.green_building.config import load_config, path

PALETTE = ["#2a6f97", "#e07a5f", "#3d405b", "#81b29a", "#f2cc8f", "#9c6644", "#6d597a", "#adb5bd"]


def _save(fig, name: str, figs) -> str:
    fig.tight_layout()
    out = figs / name
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return f"figures/{name}"


def run(cfg: dict | None = None) -> dict:
    cfg = cfg or load_config()
    unified, reports = path("unified", cfg), path("reports", cfg)
    figs = path("figures", cfg)
    figs.mkdir(parents=True, exist_ok=True)
    meters = cfg["meters"]
    b = pd.read_parquet(unified / "buildings.parquet")
    avail = pd.read_parquet(unified / "meter_availability.parquet")
    daily = pd.read_parquet(unified / "building_daily.parquet")
    weather = pd.read_parquet(unified / "weather_hourly.parquet")
    stats: dict = {"generated": datetime.now(timezone.utc).isoformat()}
    images: dict[str, str] = {}

    # 1. availability: installed series per site x meter
    inst = avail[avail["installed"]].merge(b[["building_id", "site_id"]], on="building_id")
    grid = inst.pivot_table(index="site_id", columns="meter_type", values="building_id", aggfunc="count").reindex(columns=meters).fillna(0)
    fig, ax = plt.subplots(figsize=(9, 6.5))
    im = ax.imshow(grid.values, cmap="Blues", aspect="auto")
    ax.set_xticks(range(len(meters)), meters, rotation=35, ha="right")
    ax.set_yticks(range(len(grid)), grid.index)
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            v = int(grid.values[i, j])
            if v:
                ax.text(j, i, v, ha="center", va="center", fontsize=8, color="white" if v > grid.values.max() / 2 else "black")
    ax.set_title("Installed meters per site (buildings)")
    fig.colorbar(im, ax=ax, shrink=0.7)
    images["availability"] = _save(fig, "01_meter_availability_by_site.png", figs)
    stats["installed_series_by_meter"] = inst.groupby("meter_type").size().reindex(meters).fillna(0).astype(int).to_dict()
    stats["sites_by_meter"] = inst.groupby("meter_type")["site_id"].nunique().reindex(meters).fillna(0).astype(int).to_dict()
    stats["buildings_by_meter_count"] = inst.groupby("building_id").size().value_counts().sort_index().to_dict()

    # 2. observed share per month by meter
    dset = ds.dataset(unified / "meter_readings", format="parquet", partitioning="hive")
    monthly = {}
    removed = {}
    for m in meters:
        t = dset.to_table(columns=["timestamp", "obs_status"], filter=ds.field("meter_type") == m).to_pandas()
        monthly[m] = t.groupby(t["timestamp"].dt.to_period("M"))["obs_status"].apply(lambda s: (s == 1).mean() * 100)
        removed[m] = round(100 * float((t["obs_status"] == 2).mean()), 2)
    mon = pd.DataFrame(monthly)
    fig, ax = plt.subplots(figsize=(10, 4.5))
    for i, m in enumerate(meters):
        ax.plot(mon.index.to_timestamp(), mon[m], label=m, color=PALETTE[i], lw=1.6)
    ax.set_ylabel("Observed readings (% of installed series-hours)")
    ax.set_title("Data coverage over time by meter")
    ax.legend(ncol=4, fontsize=8)
    ax.set_ylim(0, 102)
    images["coverage"] = _save(fig, "02_observed_share_by_month.png", figs)
    stats["observed_pct_by_meter"] = {m: round(float(mon[m].mean()), 2) for m in meters}
    stats["removed_by_bdg2_cleaning_pct"] = removed

    # 3. distributions of daily totals per meter (log scale, native units)
    fig, axes = plt.subplots(2, 4, figsize=(13, 6))
    dist = {}
    for ax, m, c in zip(axes.ravel(), meters, PALETTE):
        v = daily[f"{m}_total"].dropna()
        pos = v[v > 0]
        dist[m] = {"days": int(len(v)), "zero_days_pct": round(100 * float((v == 0).mean()), 2),
                   "median": float(v.median()), "p95": float(v.quantile(0.95)), "max": float(v.max())}
        if len(pos):
            ax.hist(np.log10(pos), bins=60, color=c)
        ax.set_title(f"{m} ({cfg['units'][m].split(' ')[0]})", fontsize=10)
        ax.set_xlabel("log10 daily total")
    fig.suptitle("Daily consumption distributions by meter (native units, never combined)")
    images["distributions"] = _save(fig, "03_daily_total_distributions.png", figs)
    stats["daily_total_distribution"] = dist

    # 4. intensity by building usage (electricity, kWh/m2/day, train year)
    d16 = daily[daily["date"] < pd.Timestamp(cfg["splits"]["train"][1])]
    bi = d16.groupby("building_id").agg(elec_int=("electricity_per_sqm", "mean"), use=("primaryspaceusage", "first"), site=("site_id", "first"))
    bi = bi.dropna(subset=["elec_int"])
    order = bi.groupby("use")["elec_int"].median().sort_values().index
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.boxplot([bi.loc[bi["use"] == u, "elec_int"] * 365 for u in order], showfliers=False)
    ax.set_xticks(range(1, len(order) + 1), [f"{u}\n(n={int((bi['use'] == u).sum())})" for u in order], rotation=40, ha="right", fontsize=8)
    ax.set_ylabel("Electricity intensity, kWh/m²/yr (2016)")
    ax.set_title("Electricity intensity by primary space usage")
    images["usage"] = _save(fig, "04_electricity_intensity_by_usage.png", figs)
    stats["electricity_intensity_kwh_m2_yr_by_usage"] = (bi.groupby("use")["elec_int"].agg(["count", "median"]).assign(median=lambda x: (x["median"] * 365).round(1))).to_dict(orient="index")

    # 5. site differences
    site_med = (bi.groupby("site")["elec_int"].median() * 365).sort_values()
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.bar(site_med.index, site_med.values, color=PALETTE[0])
    ax.set_ylabel("Median kWh/m²/yr (2016)")
    ax.set_title("Electricity intensity by site (median building)")
    ax.tick_params(axis="x", rotation=45)
    images["sites"] = _save(fig, "05_electricity_intensity_by_site.png", figs)
    stats["electricity_intensity_median_by_site"] = site_med.round(1).to_dict()

    # 6. weather relationship: normalised daily consumption vs daily mean temperature
    fig, ax = plt.subplots(figsize=(9, 5))
    temp_corr = {}
    for i, m in enumerate(meters):
        if m == "solar":
            continue
        sub = daily[["building_id", "temp_mean_c", f"{m}_total"]].dropna()
        if sub.empty:
            continue
        sub = sub.assign(norm=sub[f"{m}_total"] / sub.groupby("building_id")[f"{m}_total"].transform("mean"))
        sub = sub.replace([np.inf, -np.inf], np.nan).dropna()
        bins = pd.cut(sub["temp_mean_c"], np.arange(-25, 36, 2.5))
        prof = sub.groupby(bins, observed=True)["norm"].median()
        ax.plot([iv.mid for iv in prof.index], prof.values, label=m, color=PALETTE[i], lw=1.8)
        per_b = sub.groupby("building_id").apply(lambda g: g["temp_mean_c"].corr(g[f"{m}_total"]) if len(g) > 30 else np.nan)
        temp_corr[m] = {"median_building_corr": round(float(per_b.median()), 3), "buildings": int(per_b.notna().sum())}
    ax.axhline(1, color="grey", lw=0.8, ls="--")
    ax.set_xlabel("Daily mean outdoor temperature (°C)")
    ax.set_ylabel("Daily consumption / building mean")
    ax.set_title("Weather sensitivity differs by meter")
    ax.legend(fontsize=8)
    images["weather"] = _save(fig, "06_weather_sensitivity_by_meter.png", figs)
    stats["temperature_correlation"] = temp_corr

    # 7. hourly profile weekday vs weekend, 8. monthly seasonality (normalised per series)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    seasonal = {}
    for i, m in enumerate(meters):
        t = dset.to_table(columns=["building_id", "timestamp", "value"], filter=ds.field("meter_type") == m).to_pandas().dropna()
        if t.empty:
            continue
        t["norm"] = t["value"] / t.groupby("building_id", observed=True)["value"].transform("mean")
        t = t.replace([np.inf, -np.inf], np.nan).dropna()
        wk = t["timestamp"].dt.dayofweek < 5
        axes[0].plot(t[wk].groupby(t["timestamp"].dt.hour)["norm"].mean(), color=PALETTE[i], label=m)
        axes[0].plot(t[~wk].groupby(t["timestamp"].dt.hour)["norm"].mean(), color=PALETTE[i], ls=":")
        mo = t.groupby(t["timestamp"].dt.month)["norm"].mean()
        axes[1].plot(mo.index, mo.values, color=PALETTE[i], label=m, marker="o", ms=3)
        seasonal[m] = {"peak_month": int(mo.idxmax()), "trough_month": int(mo.idxmin()),
                       "weekend_to_weekday": round(float(t[~wk]["norm"].mean() / t[wk]["norm"].mean()), 3)}
        del t
    axes[0].set_title("Hourly profile (solid weekday, dotted weekend)")
    axes[0].set_xlabel("Hour (site-local)")
    axes[0].set_ylabel("Consumption / series mean")
    axes[1].set_title("Monthly seasonality")
    axes[1].set_xlabel("Month")
    axes[1].legend(fontsize=8, ncol=2)
    images["temporal"] = _save(fig, "07_hourly_and_seasonal_profiles.png", figs)
    stats["seasonality"] = seasonal

    # weather missingness
    stats["weather_missing_pct"] = {c: round(100 * float(weather[c].isna().mean()), 2)
                                    for c in ["airTemperature", "dewTemperature", "cloudCoverage", "precipDepth1HR", "seaLvlPressure", "windSpeed"]}
    stats["usage_categories"] = b["primaryspaceusage"].fillna("Missing").value_counts().to_dict()
    stats["buildings_per_site"] = b["site_id"].value_counts().sort_index().to_dict()

    (reports / "eda_summary.json").write_text(json.dumps(stats, indent=2, default=str))
    _write_report(stats, images, reports, cfg)
    return stats


def _write_report(s: dict, img: dict, reports, cfg) -> None:
    meters = cfg["meters"]
    L = ["# Unified BDG2 dataset report (Phase 1)", "",
         f"Generated {s['generated'][:19]} UTC from `data/processed/unified/` (validated against `bdg2_integrated.parquet`: "
         "53,561,832 rows, 0 mismatches; see `reports/phase1/data/validation.json`).", "",
         "## 1. Meter availability and coverage", "",
         "| Meter | Unit | Installed series | Sites | Mean observed % | Removed by BDG2 cleaning % | Temp. corr. (median building) | Peak month | Weekend/weekday |",
         "|---|---|---|---|---|---|---|---|---|"]
    for m in meters:
        tc = s["temperature_correlation"].get(m, {}).get("median_building_corr", "")
        se = s["seasonality"].get(m, {})
        L.append(f"| {m} | {cfg['units'][m]} | {s['installed_series_by_meter'][m]} | {s['sites_by_meter'][m]} | "
                 f"{s['observed_pct_by_meter'][m]} | {s['removed_by_bdg2_cleaning_pct'][m]} | {tc} | {se.get('peak_month', '')} | {se.get('weekend_to_weekday', '')} |")
    L += ["", f"Buildings by number of installed meters: {s['buildings_by_meter_count']}.", "",
          f"![availability]({img['availability']})", "", f"![coverage]({img['coverage']})", "",
          "## 2. Consumption distributions (native units; meters are never combined)", "",
          "| Meter | Valid daily totals | Zero days % | Median | 95th pct | Max |", "|---|---|---|---|---|---|"]
    for m, d in s["daily_total_distribution"].items():
        L.append(f"| {m} | {d['days']:,} | {d['zero_days_pct']} | {d['median']:.1f} | {d['p95']:.1f} | {d['max']:.1f} |")
    L += ["", f"![distributions]({img['distributions']})", "",
          "## 3. Building usage and energy intensity", "",
          "Electricity intensity (kWh/m²/yr, 2016 mean daily intensity × 365) by primary space usage:", "",
          "| Usage | Buildings | Median kWh/m²/yr |", "|---|---|---|"]
    for u, v in sorted(s["electricity_intensity_kwh_m2_yr_by_usage"].items(), key=lambda kv: kv[1]["median"]):
        L.append(f"| {u} | {int(v['count'])} | {v['median']} |")
    L += ["", f"![usage]({img['usage']})", "", "## 4. Site-level differences", "",
          "Median building electricity intensity by site (kWh/m²/yr): " +
          ", ".join(f"{k} {v}" for k, v in s["electricity_intensity_median_by_site"].items()) + ".", "",
          f"![sites]({img['sites']})", "", "## 5. Weather and consumption", "",
          "Chilled water rises with temperature; steam, hot water and gas fall with it; electricity is comparatively flat. "
          "This is why Model 4 fits per-meter heating and cooling change points rather than one model for all meters.", "",
          f"![weather]({img['weather']})", "",
          "Weather missingness (%): " + ", ".join(f"{k} {v}" for k, v in s["weather_missing_pct"].items()) + ".", "",
          "## 6. Temporal and seasonal patterns", "", f"![temporal]({img['temporal']})", "",
          "## 7. Implications for the models", "",
          "- Scales differ by orders of magnitude between buildings, so prediction and anomaly models work on per-building normalised values.",
          "- Coverage varies by meter and over time, so every model filters on `meter_availability` coverage and reports it.",
          "- BDG2 cleaning removed zero readings for electricity; these hours are status 2 (`obs_*`), not consumption.",
          "- Only electricity is present in all 19 sites; multi-meter analysis (Models 1 and 4) covers the subset that has each meter.", ""]
    (reports / "eda_report.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    run()
