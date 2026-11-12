"""Unified BDG2 data foundation (Phase 1).

Builds six tables from the raw BDG2 sources (all eight meters, weather, metadata):

    buildings            building_id                         typed metadata + meter install flags
    meter_readings       building_id, meter_type, timestamp  long, one row per series-hour (full grid)
    weather_hourly       site_id, timestamp                  full site-hour grid, gaps explicit
    meter_availability   building_id, meter_type             installed / coverage per split
    panel_hourly         building_id, timestamp              meters wide (never summed) + flags + weather
    building_daily       building_id, date                   coverage-gated daily totals + intensity + weather

Rules enforced here (see docs/phase1_architecture.md):
* meters keep their native units and stay in separate columns; nothing sums two meter types;
* a missing reading stays missing (never 0); `obs_<meter>` records why it is missing;
* `has_<meter>` records whether the meter exists at all (different from a gap);
* timestamps are BDG2 site-local for both meters and weather (verified: peak temperature at
  14-16 h local at all 19 sites), so joins are on (site_id, local timestamp).

Usage:  python -m src.green_building.data.unified [--stage all|ingest|panel|daily|validate]
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from src.green_building.config import load_config, path, splits

OBS_MISSING, OBS_OBSERVED, OBS_REMOVED_BY_CLEANING = 0, 1, 2
WEATHER_VARS = ["airTemperature", "cloudCoverage", "dewTemperature", "precipDepth1HR",
                "precipDepth6HR", "seaLvlPressure", "windDirection", "windSpeed"]
PANEL_WEATHER = ["airTemperature", "dewTemperature", "cloudCoverage", "precipDepth1HR",
                 "seaLvlPressure", "windDirection", "windSpeed"]
STATIC_COLS = ["primaryspaceusage", "sub_primaryspaceusage", "sqm", "yearbuilt",
               "numberoffloors", "lat", "lng", "timezone"]
NUMERIC_TEXT_COLS = ["energystarscore", "eui", "site_eui", "source_eui"]


# --------------------------------------------------------------------------- helpers
def _log(stage: str, payload: dict[str, Any], reports: Path) -> None:
    out = reports / "data"
    out.mkdir(parents=True, exist_ok=True)
    payload = {"stage": stage, "generated": datetime.now(timezone.utc).isoformat(), **payload}
    (out / f"{stage}.json").write_text(json.dumps(payload, indent=2, default=str))


def read_wide(csv: Path) -> pd.DataFrame:
    df = pd.read_csv(csv)
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    bad = int(df["timestamp"].isna().sum())
    df = df.dropna(subset=["timestamp"])
    dups = int(df["timestamp"].duplicated().sum())
    df = df.drop_duplicates("timestamp", keep="first").set_index("timestamp").sort_index()
    df = df.apply(pd.to_numeric, errors="coerce").astype("float64")
    df.attrs.update(bad_timestamps=bad, duplicate_timestamps=dups)
    return df


def full_hour_grid(start: pd.Timestamp, end: pd.Timestamp) -> pd.DatetimeIndex:
    return pd.date_range(start, end, freq="h")


# --------------------------------------------------------------------------- buildings
def build_buildings(metadata_csv: Path, meter_columns: dict[str, list[str]]) -> pd.DataFrame:
    m = pd.read_csv(metadata_csv)
    if m["building_id"].duplicated().any():
        raise ValueError("duplicate building_id in metadata")
    for col in NUMERIC_TEXT_COLS:
        if col in m:
            m[col] = pd.to_numeric(m[col], errors="coerce")  # "-" and blanks -> NaN
    for meter, cols in meter_columns.items():
        flag = m[meter].astype(str).str.strip().str.lower().eq("yes") if meter in m else False
        present = m["building_id"].isin(cols)
        m[f"has_{meter}"] = present
        m[f"metadata_flag_{meter}"] = flag
        m = m.drop(columns=[meter], errors="ignore")
    return m


# --------------------------------------------------------------------------- ingest
def ingest_meter(meter: str, raw_dir: Path, cleaned_dir: Path, site_of: dict[str, str]) -> tuple[pd.DataFrame, dict]:
    """Wide raw + BDG2-cleaned CSVs -> long table with value status. Value = BDG2-cleaned reading."""
    cleaned = read_wide(cleaned_dir / f"{meter}_cleaned.csv")
    raw_path = raw_dir / f"{meter}.csv"
    raw = read_wide(raw_path) if raw_path.exists() else cleaned.copy()
    grid = full_hour_grid(min(cleaned.index.min(), raw.index.min()), max(cleaned.index.max(), raw.index.max()))
    buildings = sorted(set(cleaned.columns) | set(raw.columns))
    unknown = sorted(b for b in buildings if b not in site_of)
    if unknown:
        raise ValueError(f"{meter}: {len(unknown)} meter columns have no metadata row, e.g. {unknown[:3]}")
    cleaned = cleaned.reindex(index=grid, columns=buildings)
    raw = raw.reindex(index=grid, columns=buildings)
    value = cleaned.to_numpy().ravel(order="F")
    raw_value = raw.to_numpy().ravel(order="F")
    status = np.where(~np.isnan(value), OBS_OBSERVED,
                      np.where(~np.isnan(raw_value), OBS_REMOVED_BY_CLEANING, OBS_MISSING)).astype("int8")
    n_t = len(grid)
    codes = np.repeat(np.arange(len(buildings), dtype=np.int32), n_t)
    site_names = sorted({site_of[b] for b in buildings})
    site_codes = np.array([site_names.index(site_of[b]) for b in buildings], dtype=np.int32)
    long = pd.DataFrame({
        "building_id": pd.Categorical.from_codes(codes, categories=buildings),
        "site_id": pd.Categorical.from_codes(np.repeat(site_codes, n_t), categories=site_names),
        "timestamp": np.tile(grid.values, len(buildings)),
        "value": value,
        "raw_value": raw_value,
        "obs_status": status,
    })
    stats = {
        "meter": meter, "buildings": len(buildings), "hours": n_t, "rows": len(long),
        "observed": int((status == OBS_OBSERVED).sum()),
        "missing_raw": int((status == OBS_MISSING).sum()),
        "removed_by_bdg2_cleaning": int((status == OBS_REMOVED_BY_CLEANING).sum()),
        "removed_zero_readings": int(((status == OBS_REMOVED_BY_CLEANING) & (raw_value == 0)).sum()),
        "negative_values": int((value < 0).sum()),
        "zero_values": int((value == 0).sum()),
        "duplicate_timestamps_dropped": cleaned.attrs.get("duplicate_timestamps", 0) + raw.attrs.get("duplicate_timestamps", 0),
        "invalid_timestamps_dropped": cleaned.attrs.get("bad_timestamps", 0) + raw.attrs.get("bad_timestamps", 0),
        "time_start": str(grid.min()), "time_end": str(grid.max()),
    }
    return long, stats


def build_weather(weather_csv: Path, sites: list[str], grid: pd.DatetimeIndex) -> tuple[pd.DataFrame, dict]:
    w = pd.read_csv(weather_csv)
    w["timestamp"] = pd.to_datetime(w["timestamp"], errors="coerce")
    w = w.dropna(subset=["timestamp"])
    dups = int(w.duplicated(["site_id", "timestamp"]).sum())
    w = w.drop_duplicates(["site_id", "timestamp"], keep="first")
    idx = pd.MultiIndex.from_product([sites, grid], names=["site_id", "timestamp"])
    present = w.set_index(["site_id", "timestamp"]).reindex(idx)
    out = present.reset_index()
    out["weather_observed"] = out["airTemperature"].notna() | out["windSpeed"].notna()
    out["row_in_source"] = idx.isin(w.set_index(["site_id", "timestamp"]).index)
    sentinel = out["precipDepth1HR"].eq(-1)
    out["precip_trace"] = sentinel  # BDG2/NOAA -1 = trace precipitation
    out.loc[sentinel, "precipDepth1HR"] = np.nan
    out.loc[out["precipDepth6HR"].eq(-1), "precipDepth6HR"] = np.nan
    for c in WEATHER_VARS:
        out[c] = out[c].astype("float32")
    stats = {"rows": len(out), "rows_in_source": int(out["row_in_source"].sum()),
             "duplicate_site_hours_dropped": dups, "precip_sentinel_values": int(sentinel.sum()),
             "missing_pct": {c: round(100 * float(out[c].isna().mean()), 2) for c in WEATHER_VARS}}
    return out, stats


def availability(long: pd.DataFrame, meter: str, all_buildings: list[str], cfg: dict) -> pd.DataFrame:
    g = long.groupby("building_id", observed=True)
    obs = long["obs_status"].eq(OBS_OBSERVED)
    frame = pd.DataFrame({
        "observed_hours": obs.groupby(long["building_id"], observed=True).sum(),
        "total_hours": g.size(),
        "removed_by_cleaning_hours": long["obs_status"].eq(OBS_REMOVED_BY_CLEANING).groupby(long["building_id"], observed=True).sum(),
        "first_observed": long["timestamp"].where(obs).groupby(long["building_id"], observed=True).min(),
        "last_observed": long["timestamp"].where(obs).groupby(long["building_id"], observed=True).max(),
    })
    for name, sp in splits(cfg).items():
        in_split = sp.mask(long["timestamp"])
        frame[f"coverage_{name}"] = (obs & in_split).groupby(long["building_id"], observed=True).sum() / in_split.groupby(long["building_id"], observed=True).sum()
    frame = frame.reindex(all_buildings)
    frame["installed"] = frame["total_hours"].notna()
    frame["meter_type"] = meter
    frame.index.name = "building_id"
    return frame.reset_index()


def run_ingest(cfg: dict, root: Path | None = None) -> dict:
    t0 = time.time()
    out_dir = path("unified", cfg, root)
    reports = path("reports", cfg, root)
    out_dir.mkdir(parents=True, exist_ok=True)
    meters = cfg["meters"]
    meta = pd.read_csv(path("raw_metadata", cfg, root))
    site_of = dict(zip(meta["building_id"], meta["site_id"]))
    raw_dir, cleaned_dir = path("raw_meters_raw", cfg, root), path("raw_meters_cleaned", cfg, root)

    readings_dir = out_dir / "meter_readings"
    meter_columns, meter_stats, avail, grid = {}, [], [], None
    for meter in meters:
        long, stats = ingest_meter(meter, raw_dir, cleaned_dir, site_of)
        meter_columns[meter] = long["building_id"].cat.categories.tolist()
        grid = pd.DatetimeIndex(np.unique(long["timestamp"].values)) if grid is None else grid
        part = readings_dir / f"meter_type={meter}"
        part.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.Table.from_pandas(long, preserve_index=False), part / "part-0.parquet",
                       compression="zstd", row_group_size=1_000_000)
        avail.append(availability(long, meter, meta["building_id"].tolist(), cfg))
        meter_stats.append(stats)
        print(f"ingest {meter}: {stats['rows']:,} rows, {stats['buildings']} buildings", flush=True)
        del long

    buildings = build_buildings(path("raw_metadata", cfg, root), meter_columns)
    buildings.to_parquet(out_dir / "buildings.parquet", index=False)
    weather, wstats = build_weather(path("raw_weather", cfg, root), sorted(meta["site_id"].unique()), grid)
    weather.to_parquet(out_dir / "weather_hourly.parquet", index=False)
    availability_df = pd.concat(avail, ignore_index=True)
    availability_df.to_parquet(out_dir / "meter_availability.parquet", index=False)

    summary = {"meters": meter_stats, "weather": wstats, "buildings": len(buildings),
               "sites": int(buildings["site_id"].nunique()),
               "series_installed": int(availability_df["installed"].sum()),
               "readings_rows": int(sum(s["rows"] for s in meter_stats)),
               "seconds": round(time.time() - t0, 1)}
    _log("ingest", summary, reports)
    return summary


# --------------------------------------------------------------------------- panel
def build_panel_for_site(site: str, cfg: dict, root: Path | None = None) -> pd.DataFrame:
    out_dir = path("unified", cfg, root)
    buildings = pd.read_parquet(out_dir / "buildings.parquet")
    weather = pd.read_parquet(out_dir / "weather_hourly.parquet", filters=[("site_id", "==", site)])
    grid = pd.DatetimeIndex(weather["timestamp"].sort_values().unique())
    b_site = buildings.loc[buildings["site_id"] == site].sort_values("building_id")
    ids = b_site["building_id"].tolist()
    idx = pd.MultiIndex.from_product([ids, grid], names=["building_id", "timestamp"])
    panel = pd.DataFrame(index=idx)
    dataset = ds.dataset(out_dir / "meter_readings", format="parquet", partitioning="hive")
    for meter in cfg["meters"]:
        tbl = dataset.to_table(columns=["building_id", "timestamp", "value", "obs_status"],
                               filter=(ds.field("meter_type") == meter) & (ds.field("site_id") == site))
        df = tbl.to_pandas()
        if df.empty:
            panel[meter] = np.float32(np.nan)
            panel[f"obs_{meter}"] = np.int8(OBS_MISSING)
        else:
            df["building_id"] = df["building_id"].astype(str)
            df = df.set_index(["building_id", "timestamp"]).reindex(idx)
            panel[meter] = df["value"].astype("float32").to_numpy()
            panel[f"obs_{meter}"] = df["obs_status"].fillna(OBS_MISSING).astype("int8").to_numpy()
        panel[f"has_{meter}"] = np.repeat(b_site[f"has_{meter}"].to_numpy(), len(grid))
    panel = panel.reset_index()
    panel.insert(1, "site_id", site)
    w = weather.set_index("timestamp")[PANEL_WEATHER + ["weather_observed", "precip_trace"]]
    wvals = w.reindex(grid)
    for c in wvals.columns:
        panel[c] = np.tile(wvals[c].to_numpy(), len(ids))
    static = b_site.set_index("building_id")[STATIC_COLS]
    for c in STATIC_COLS:
        panel[c] = np.repeat(static[c].to_numpy(), len(grid))
    return panel


def run_panel(cfg: dict, root: Path | None = None) -> dict:
    t0 = time.time()
    out_dir = path("unified", cfg, root)
    target = out_dir / "panel_hourly"
    buildings = pd.read_parquet(out_dir / "buildings.parquet")
    rows, per_site = 0, {}
    for site in sorted(buildings["site_id"].unique()):
        panel = build_panel_for_site(site, cfg, root)
        part = target / f"site_id={site}"
        part.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.Table.from_pandas(panel.drop(columns=["site_id"]), preserve_index=False),
                       part / "part-0.parquet", compression="zstd", row_group_size=500_000)
        rows += len(panel)
        per_site[site] = len(panel)
        print(f"panel {site}: {len(panel):,} rows", flush=True)
        del panel
    summary = {"rows": rows, "rows_per_site": per_site, "seconds": round(time.time() - t0, 1)}
    _log("panel", summary, path("reports", cfg, root))
    return summary


# --------------------------------------------------------------------------- daily
def run_daily(cfg: dict, root: Path | None = None) -> dict:
    t0 = time.time()
    out_dir = path("unified", cfg, root)
    min_hours = cfg["data"]["daily_min_hours"]
    base = cfg["data"]["hdd_cdd_base_c"]
    buildings = pd.read_parquet(out_dir / "buildings.parquet")
    dataset = ds.dataset(out_dir / "meter_readings", format="parquet", partitioning="hive")
    frames = []
    for meter in cfg["meters"]:
        df = dataset.to_table(columns=["building_id", "timestamp", "value"],
                              filter=ds.field("meter_type") == meter).to_pandas()
        if df.empty:
            continue
        df["building_id"] = df["building_id"].astype(str)
        df["date"] = df["timestamp"].dt.normalize()
        g = df.groupby(["building_id", "date"], sort=False)["value"]
        daily = pd.DataFrame({f"{meter}_hours": g.count().astype("int16"), f"{meter}_total": g.sum(min_count=1)})
        daily.loc[daily[f"{meter}_hours"] < min_hours, f"{meter}_total"] = np.nan  # coverage gate, never zero-fill
        frames.append(daily)
        del df
    daily = pd.concat(frames, axis=1).reset_index()
    # every building x date row (buildings without a meter keep NaN totals and 0 hours)
    dates = pd.DatetimeIndex(sorted(daily["date"].unique()))
    idx = pd.MultiIndex.from_product([buildings["building_id"], dates], names=["building_id", "date"])
    daily = daily.set_index(["building_id", "date"]).reindex(idx).reset_index()
    sqm = buildings.set_index("building_id")["sqm"]
    for meter in cfg["meters"]:
        if f"{meter}_total" in daily:
            daily[f"{meter}_hours"] = daily[f"{meter}_hours"].fillna(0).astype("int16")
            daily[f"{meter}_per_sqm"] = daily[f"{meter}_total"] / daily["building_id"].map(sqm)
    meta = buildings.set_index("building_id")
    daily.insert(1, "site_id", daily["building_id"].map(meta["site_id"]))
    w = pd.read_parquet(out_dir / "weather_hourly.parquet", columns=["site_id", "timestamp", "airTemperature", "dewTemperature"])
    w["date"] = w["timestamp"].dt.normalize()
    wd = w.groupby(["site_id", "date"]).agg(temp_mean_c=("airTemperature", "mean"), temp_min_c=("airTemperature", "min"),
                                            temp_max_c=("airTemperature", "max"), dew_mean_c=("dewTemperature", "mean"),
                                            weather_hours=("airTemperature", "count")).reset_index()
    wd.loc[wd["weather_hours"] < min_hours, ["temp_mean_c", "temp_min_c", "temp_max_c", "dew_mean_c"]] = np.nan
    wd["hdd"] = (base - wd["temp_mean_c"]).clip(lower=0)
    wd["cdd"] = (wd["temp_mean_c"] - base).clip(lower=0)
    daily = daily.merge(wd, on=["site_id", "date"], how="left")
    for c in ["primaryspaceusage", "sqm"]:
        daily[c] = daily["building_id"].map(meta[c])
    daily.to_parquet(out_dir / "building_daily.parquet", index=False)
    summary = {"rows": len(daily), "buildings": int(daily["building_id"].nunique()), "days": len(dates),
               "daily_min_hours": min_hours,
               "valid_daily_totals": {m: int(daily[f"{m}_total"].notna().sum()) for m in cfg["meters"] if f"{m}_total" in daily},
               "seconds": round(time.time() - t0, 1)}
    _log("daily", summary, path("reports", cfg, root))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stage", default="all", choices=["all", "ingest", "panel", "daily", "validate"])
    args = parser.parse_args()
    cfg = load_config()
    if args.stage in ("all", "ingest"):
        print(json.dumps(run_ingest(cfg), indent=1, default=str)[:2000])
    if args.stage in ("all", "panel"):
        run_panel(cfg)
    if args.stage in ("all", "daily"):
        run_daily(cfg)
    if args.stage in ("all", "validate"):
        from src.green_building.data.contracts import validate_all
        result = validate_all(cfg)
        print(json.dumps({k: v["passed"] for k, v in result["checks"].items()}, indent=1))
        if not result["passed"]:
            raise SystemExit("data validation failed: see reports/phase1/data/validation.json")


if __name__ == "__main__":
    main()
