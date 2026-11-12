"""Reusable, leakage-safe feature engineering on the unified panel.

Series are handled as wide frames (rows = hourly timestamps, columns = buildings). The unified
contract guarantees a complete hourly grid per series, so `shift(k)` is exactly k hours and
rolling windows count hours, not rows that happen to exist.

Leakage rule: every feature for a target hour T is computed from readings at hours <= T - h,
where h >= 1 is the forecast horizon (`past_*` helpers take `end_shift=h`).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds


# ------------------------------------------------------------------ loading
def load_meter_wide(unified: Path, meter: str, value_col: str = "value") -> pd.DataFrame:
    """Meter readings as a T x B float32 frame (NaN = not observed)."""
    t = ds.dataset(unified / "meter_readings", format="parquet", partitioning="hive").to_table(
        columns=["building_id", "timestamp", value_col], filter=ds.field("meter_type") == meter).to_pandas()
    t["building_id"] = t["building_id"].astype(str)
    wide = t.pivot(index="timestamp", columns="building_id", values=value_col).sort_index()
    return wide.astype("float32")


def site_weather_wide(unified: Path, var: str, building_sites: pd.Series, index: pd.DatetimeIndex) -> pd.DataFrame:
    """Site weather variable broadcast to building columns (T x B)."""
    w = pd.read_parquet(unified / "weather_hourly.parquet", columns=["site_id", "timestamp", var])
    by_site = w.pivot(index="timestamp", columns="site_id", values=var).reindex(index)
    return pd.DataFrame(by_site[building_sites.values].to_numpy(dtype="float32"), index=index, columns=building_sites.index)


# ------------------------------------------------------------------ temporal
def lag(wide: pd.DataFrame, k: int) -> pd.DataFrame:
    if k < 1:
        raise ValueError("lags must be >= 1 hour to avoid using the target hour")
    return wide.shift(k)


def past_rolling(wide: pd.DataFrame, window: int, end_shift: int, stat: str = "mean", min_frac: float = 0.5) -> pd.DataFrame:
    """Rolling statistic over hours [T-end_shift-window+1, T-end_shift] (past only)."""
    if end_shift < 1:
        raise ValueError("end_shift must be >= 1 (the target hour must not be in its own window)")
    roll = wide.shift(end_shift).rolling(window, min_periods=max(1, int(window * min_frac)))
    return getattr(roll, stat)().astype("float32")


def calendar(index: pd.DatetimeIndex) -> pd.DataFrame:
    """Calendar features of the target hour (known in advance, so not leakage)."""
    hour, dow, doy = index.hour.to_numpy(), index.dayofweek.to_numpy(), index.dayofyear.to_numpy()
    return pd.DataFrame({
        "hour": hour, "day_of_week": dow, "month": index.month.to_numpy(), "is_weekend": (dow >= 5).astype("int8"),
        "hour_sin": np.sin(2 * np.pi * hour / 24), "hour_cos": np.cos(2 * np.pi * hour / 24),
        "dow_sin": np.sin(2 * np.pi * dow / 7), "dow_cos": np.cos(2 * np.pi * dow / 7),
        "doy_sin": np.sin(2 * np.pi * doy / 365.25), "doy_cos": np.cos(2 * np.pi * doy / 365.25),
    }, index=index).astype("float32")


# ------------------------------------------------------------------ static / building
def building_static(buildings: pd.DataFrame, ids: list[str]) -> pd.DataFrame:
    """Static metadata features per building (codes are stable sorted category codes)."""
    b = buildings.set_index("building_id").loc[ids]
    usage = b["primaryspaceusage"].fillna("Missing")
    out = pd.DataFrame(index=b.index)
    out["log_sqm"] = np.log10(b["sqm"].clip(lower=1)).astype("float32")
    out["usage_code"] = pd.Categorical(usage, categories=sorted(buildings["primaryspaceusage"].fillna("Missing").unique())).codes.astype("float32")
    out["site_code"] = pd.Categorical(b["site_id"], categories=sorted(buildings["site_id"].unique())).codes.astype("float32")
    out["yearbuilt"] = b["yearbuilt"].astype("float32")
    out["numberoffloors"] = b["numberoffloors"].astype("float32")
    out["lat"] = b["lat"].astype("float32")
    return out


# ------------------------------------------------------------------ daily
def degree_days(temp_mean_c: pd.Series, base_c: float) -> pd.DataFrame:
    return pd.DataFrame({"hdd": (base_c - temp_mean_c).clip(lower=0), "cdd": (temp_mean_c - base_c).clip(lower=0)})


def schedule_kpis(hourly: pd.Series, night_hours: list[int], day_hours: list[int]) -> dict[str, float]:
    """Operating-schedule indicators for one series (index = local timestamps, NaN = missing)."""
    s = hourly.dropna()
    if len(s) < 24 * 30:
        return {}
    weekday = s.index.dayofweek < 5
    hrs = s.index.hour
    day_mean = s[weekday & np.isin(hrs, day_hours)].mean()
    night_mean = s[weekday & np.isin(hrs, night_hours)].mean()
    daily = s.resample("D").mean()
    wkd = daily[daily.index.dayofweek < 5].mean()
    wke = daily[daily.index.dayofweek >= 5].mean()
    peak = s.quantile(0.99)
    return {
        "night_to_day_ratio": float(night_mean / day_mean) if day_mean > 0 else np.nan,
        "weekend_to_weekday_ratio": float(wke / wkd) if wkd > 0 else np.nan,
        "load_factor": float(s.mean() / peak) if peak > 0 else np.nan,      # mean / robust peak (p99)
        "baseload_hourly": float(s.quantile(0.05)),
        "baseload_ratio": float(s.quantile(0.05) / s.mean()) if s.mean() > 0 else np.nan,
        "mean_hourly": float(s.mean()),
        "peak_hourly_p99": float(peak),
    }
