"""Batch drift computation: loads one meter's readings, weather and stored Model 2 forecasts into T x B arrays and
evaluates the detectors of `drift.py` on weekly windows. Offline only (pandas/pyarrow); the API just serves the JSON.

Windows: Monday-aligned 7-day weeks lying fully inside a split. 2017 H1 (validation) = 25 weeks 2017-01-02 ..
2017-06-19 (Jan 1 and Jun 26-30 are not in a full week); 2017 H2 (test) = 26 weeks 2017-07-03 .. 2017-12-25 (Jul 1-2
dropped). Reference = 2016 training data, either the same calendar weeks +-2 weeks (shift of 364 days keeps the
weekday; clipped to 2016) or the whole of 2016 ("full_year", reported for comparison).

Feature values are building-hours where the meter reading is observed. Consumption and its lags are divided by the
building's own 2016 mean (fixed, training-only scale) so buildings of different size and unit can be pooled within a
meter; a level change therefore stays visible instead of being normalised away as in Model 2's 168-hour scale.
Model 2's error in a window = the median over buildings of the per-building nMAE (t+1 h, Model 2's published
forecasts), the metric the per-meter Model 2 is evaluated with.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from src.green_building.config import load_config, path
from src.green_building.monitoring import drift

WEATHER_FEATURES = ["airTemperature", "dewTemperature", "windSpeed", "cloudCoverage"]
LAGS = {"lag_1h": 1, "lag_24h": 24, "lag_168h": 168}
FEATURES = WEATHER_FEATURES + ["consumption", *LAGS, "hour", "day_of_week"]
NUMERIC_FEATURES = FEATURES  # all are numeric; hour/day_of_week are discrete (PSI/KS ~0 by construction, see DRIFT.md)
SEASONAL_PAD_DAYS = 14
YEAR_SHIFT = pd.Timedelta(days=364)
H = pd.Timedelta(hours=1)


def weeks(split: str) -> list[pd.Timestamp]:
    first, last = {"validation": ("2017-01-02", "2017-06-19"), "test": ("2017-07-03", "2017-12-25")}[split]
    return list(pd.date_range(first, last, freq="7D"))


def prediction_file(meter: str, h: int = 1, cfg: Optional[dict] = None) -> Path:
    out = path("outputs", cfg or load_config())
    return out / "prediction" / f"predictions_h{h}.parquet" if meter == "electricity" else \
        out / "prediction_meters" / meter / f"predictions_h{h}.parquet"


@dataclass
class MeterData:
    meter: str
    index: pd.DatetimeIndex          # hourly 2016-01-01 .. 2017-12-31 23:00
    buildings: list[str]
    sites: np.ndarray                # site_id per building
    y: np.ndarray                    # T x B readings (NaN = missing)
    scale: np.ndarray                # B: 2016 mean of observed readings (NaN if none / <= 0)
    site_idx: np.ndarray             # B: column of the building's site in the weather arrays
    weather: dict[str, np.ndarray]   # var -> T x S
    pred: np.ndarray                 # T x B: stored t+1 h forecast (NaN where none)

    def t(self, ts) -> int:
        return int((pd.Timestamp(ts) - self.index[0]) / H)

    def copy(self) -> "MeterData":
        return MeterData(self.meter, self.index, list(self.buildings), self.sites.copy(), self.y.copy(), self.scale.copy(),
                         self.site_idx.copy(), {k: v.copy() for k, v in self.weather.items()}, self.pred.copy())


def _wide_from_long(frame: pd.DataFrame, value: str, index: pd.DatetimeIndex, cols: dict[str, int], out: np.ndarray) -> None:
    ti = ((pd.to_datetime(frame["timestamp"]) - index[0]) / H).to_numpy().astype(np.int64)
    bi = frame["building_id"].astype(str).map(cols).to_numpy()
    keep = ~pd.isna(bi) & (ti >= 0) & (ti < len(index))
    out[ti[keep], bi[keep].astype(np.int64)] = frame[value].to_numpy(dtype="float32")[keep]


def load_predictions(f: Path, index: pd.DatetimeIndex, cols: dict[str, int], out: np.ndarray) -> None:
    """Fill `out` (T x B) with the xgboost column of a predictions parquet, reading row group by row group."""
    pf = pq.ParquetFile(f)
    for i in range(pf.num_row_groups):
        _wide_from_long(pf.read_row_group(i, columns=["building_id", "timestamp", "xgboost"]).to_pandas(), "xgboost",
                        index, cols, out)


FULL_INDEX = pd.date_range("2016-01-01", "2017-12-31 23:00", freq="h")


def load_readings(meter: str, cfg: Optional[dict] = None, buildings: Optional[list[str]] = None
                  ) -> tuple[pd.DatetimeIndex, list[str], np.ndarray]:
    """Readings of one meter as a T x B array over 2016-2017 (NaN = missing), optionally for a subset of buildings."""
    cfg = cfg or load_config()
    flt = ds.field("meter_type") == meter
    if buildings is not None:
        flt = flt & ds.field("building_id").isin(list(buildings))
    t = ds.dataset(path("unified", cfg) / "meter_readings", format="parquet", partitioning="hive").to_table(
        columns=["building_id", "timestamp", "value"], filter=flt).to_pandas()
    t["building_id"] = t["building_id"].astype(str)
    blds = sorted(t["building_id"].unique())
    cols = {b: i for i, b in enumerate(blds)}
    y = np.full((len(FULL_INDEX), len(blds)), np.nan, dtype="float32")
    _wide_from_long(t, "value", FULL_INDEX, cols, y)
    return FULL_INDEX, blds, y


def year_weeks(year: int) -> list[pd.Timestamp]:
    """Monday-aligned weeks lying fully inside a calendar year (2016: 51, 2017: 52)."""
    first = pd.Timestamp(f"{year}-01-01")
    first += pd.Timedelta(days=(7 - first.dayofweek) % 7)
    return [w for w in pd.date_range(first, f"{year}-12-31", freq="7D") if w + pd.Timedelta(days=7) <= pd.Timestamp(f"{year + 1}-01-01")]


def dead_all_year(meter: str, year: int, cfg: Optional[dict] = None) -> set[str]:
    """Building ids of `meter` that are dead (drift.is_dead: > DEAD_SHARE of 168 h zero or missing) in every week of
    `year` (the fixed dead-meter rule of the monitoring census, reports/phase3/dead_meters.csv `dead_all_year`)."""
    idx, blds, y = load_readings(meter, cfg)
    t = [int((w - idx[0]) / pd.Timedelta(hours=1)) for w in year_weeks(year)]
    dead = np.stack([drift.is_dead(drift.dead_hours(y[a:a + 168]), 168) for a in t])
    return {b for b, d in zip(blds, dead.all(0)) if d}


def load_meter(meter: str, cfg: Optional[dict] = None, buildings: Optional[list[str]] = None) -> MeterData:
    """All buildings of `meter` (or the given subset) with weather of their sites and the stored t+1 h forecasts."""
    cfg = cfg or load_config()
    unified = path("unified", cfg)
    subset = buildings is not None
    index, buildings, y = load_readings(meter, cfg, buildings)
    cols = {b: i for i, b in enumerate(buildings)}
    meta = pd.read_parquet(unified / "buildings.parquet", columns=["building_id", "site_id"]).set_index("building_id")
    sites = meta.loc[buildings, "site_id"].astype(str).to_numpy()
    w = pd.read_parquet(unified / "weather_hourly.parquet", columns=["site_id", "timestamp", *WEATHER_FEATURES])
    w["site_id"] = w["site_id"].astype(str)
    site_list = sorted(set(sites))
    weather = {}
    for v in WEATHER_FEATURES:
        p = w.pivot(index="timestamp", columns="site_id", values=v).reindex(index=index, columns=site_list)
        weather[v] = p.to_numpy(dtype="float32")
    site_idx = np.array([site_list.index(s) for s in sites])
    tr = slice(0, int((pd.Timestamp("2017-01-01") - index[0]) / H))
    with np.errstate(invalid="ignore"):
        scale = np.nanmean(y[tr], axis=0)
    scale[~(scale > 0)] = np.nan
    pred = np.full_like(y, np.nan)
    if subset:   # a few buildings: read only their row groups (the files are sorted by building)
        f = pq.read_table(prediction_file(meter, 1, cfg), columns=["building_id", "timestamp", "xgboost"],
                          filters=[("building_id", "in", buildings)]).to_pandas()
        _wide_from_long(f, "xgboost", index, cols, pred)
    else:
        load_predictions(prediction_file(meter, 1, cfg), index, cols, pred)
    return MeterData(meter, index, buildings, sites, y, scale.astype("float32"), site_idx, weather, pred)


# ------------------------------------------------------------------ site weather (one series per site, all meters)
@dataclass
class SiteWeather:
    index: pd.DatetimeIndex
    sites: list[str]
    weather: dict[str, np.ndarray]   # var -> T x S

    def t(self, ts) -> int:
        return int((pd.Timestamp(ts) - self.index[0]) / H)


def site_weather(frame: pd.DataFrame, index: pd.DatetimeIndex = FULL_INDEX) -> SiteWeather:
    """T x S arrays of the weather features from a weather_hourly-like frame (site_id, timestamp, features)."""
    frame = frame.assign(site_id=frame["site_id"].astype(str))
    sites = sorted(frame["site_id"].unique())
    w = {v: frame.pivot(index="timestamp", columns="site_id", values=v).reindex(index=index, columns=sites)
         .to_numpy(dtype="float32") for v in WEATHER_FEATURES}
    return SiteWeather(index, sites, w)


def load_site_weather(cfg: Optional[dict] = None) -> SiteWeather:
    w = pd.read_parquet(path("unified", cfg or load_config()) / "weather_hourly.parquet",
                        columns=["site_id", "timestamp", *WEATHER_FEATURES])
    return site_weather(w)


def site_week(sw: SiteWeather, week_start: pd.Timestamp, sites: Optional[list[str]] = None) -> dict[str, dict[str, float]]:
    """KS statistic per site and weather feature: the site's hourly values in the week vs the same 2016 weeks +-2
    (the per-meter reference span, so a site alert means the same thing as the pooled weather KS). NaN when either
    side has no observed hour (e.g. cloud cover at sites that do not report it)."""
    a = sw.t(week_start)
    ra, rb = reference_span(sw, week_start, "seasonal")
    out = {}
    for s in sites or sw.sites:
        j = sw.sites.index(s)
        out[s] = {f: drift.ks(sw.weather[f][ra:rb, j], sw.weather[f][a:a + 168, j])[0] for f in WEATHER_FEATURES}
    return out


# ------------------------------------------------------------------ feature values
def feature_values(md: MeterData, feature: str, a: int, b: int) -> np.ndarray:
    """Pooled values of `feature` over hours [a, b) and the building-hours with an observed reading."""
    obs = np.isfinite(md.y[a:b])
    if feature == "consumption":
        v = md.y[a:b] / md.scale
    elif feature in LAGS:
        k = LAGS[feature]
        src = np.full((b - a, md.y.shape[1]), np.nan, dtype="float32")
        lo = max(a - k, 0)
        src[lo - (a - k):] = md.y[lo:b - k]
        v = src / md.scale
    elif feature in WEATHER_FEATURES:
        v = md.weather[feature][a:b][:, md.site_idx]
    elif feature == "hour":
        v = np.broadcast_to(md.index[a:b].hour.to_numpy()[:, None], obs.shape)
    elif feature == "day_of_week":
        v = np.broadcast_to(md.index[a:b].dayofweek.to_numpy()[:, None], obs.shape)
    else:
        raise KeyError(feature)
    v = np.asarray(v)[obs]
    return v[np.isfinite(v)]


def prediction_values(md: MeterData, a: int, b: int) -> np.ndarray:
    v = (md.pred[a:b] / md.scale).ravel()
    return v[np.isfinite(v)]


MIN_ERROR_ROWS = 24   # a building enters a window's error only with >= 24 forecast hours in it


def window_error(md: MeterData, a: int, b: int) -> float:
    """Median over buildings of the per-building nMAE (mean |forecast - actual| / mean actual over the same rows),
    the per-meter metric Model 2 is judged by (reports/phase1/prediction_meters, quality gates). Scale-free per
    building, so a building whose 2016 level was ~0 cannot dominate (a pooled error divided by the 2016 mean was 90 %
    one chilledwater building with a 2016 mean of 1e-6)."""
    y, p = md.y[a:b], md.pred[a:b]
    ok = np.isfinite(y) & np.isfinite(p)
    n = ok.sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        mae = np.where(ok, np.abs(p - y), 0).sum(0) / n
        mean = np.where(ok, y, 0).sum(0) / n
        nmae = mae / mean
    keep = (n >= MIN_ERROR_ROWS) & (mean > 0) & np.isfinite(nmae)
    return float(np.median(nmae[keep])) if keep.any() else float("nan")


def reference_span(md: MeterData, week_start: pd.Timestamp, reference: str) -> tuple[int, int]:
    train_end = md.t("2017-01-01")
    if reference == "full_year":
        return 0, train_end
    s = week_start - YEAR_SHIFT - pd.Timedelta(days=SEASONAL_PAD_DAYS)
    e = week_start - YEAR_SHIFT + pd.Timedelta(days=7 + SEASONAL_PAD_DAYS)
    return max(md.t(s), 0), min(md.t(e), train_end)


REF_MAX_N = drift.KS_MAX_N   # reference values kept per (feature, span): fixed-seed subsample, float32; KS uses at
                             # most this many anyway, and PSI edges/shares from 200k values differ from the full
                             # reference by ~1/sqrt(200k)


class RefCache(dict):
    """Bounded first-in-first-out cache of reference values (one full sweep of weeks x features fits)."""

    def __init__(self, maxsize: int = 600):
        super().__init__()
        self.maxsize = maxsize

    def __setitem__(self, k, v):
        if k not in self and len(self) >= self.maxsize:
            del self[next(iter(self))]
        super().__setitem__(k, v)


def _reference(md: MeterData, key: str, ra: int, rb: int, cache: Optional[dict]) -> tuple[np.ndarray, np.ndarray]:
    """Reference values (subsampled to REF_MAX_N with a fixed seed) and their PSI edges, cached per span. Only the
    reference is cached; it is 2016 data, which no scenario changes."""
    k = (md.meter, key, ra, rb)
    if cache is not None and k in cache:
        return cache[k]
    v = prediction_values(md, ra, rb) if key == "__prediction__" else feature_values(md, key, ra, rb)
    if v.size > REF_MAX_N:
        v = np.random.default_rng(0).choice(v, REF_MAX_N, replace=False)
    v = v.astype("float32")
    r = (v, drift.psi_edges(v))
    if cache is not None:
        cache[k] = r
    return r


def week_detectors(md: MeterData, week_start: pd.Timestamp, reference: str = "seasonal",
                   features: list[str] = FEATURES, ks_seed: int = 0, cache: Optional[dict] = None) -> dict:
    """PSI and KS per feature, prediction PSI and the window error for one week. Pass the same `cache` dict for
    every week of a meter to reuse the 2016 reference values."""
    a = md.t(week_start)
    b = a + 168
    ra, rb = reference_span(md, week_start, reference)
    out = {"features": {}}
    for f in features:
        ref, edges = _reference(md, f, ra, rb, cache)
        cur = feature_values(md, f, a, b)
        stat, p = drift.ks(ref, cur, seed=ks_seed)
        out["features"][f] = {"psi": drift.psi(ref, cur, edges=edges), "ks_stat": stat, "ks_p": p, "n": int(cur.size)}
    ref, edges = _reference(md, "__prediction__", ra, rb, cache)
    out["prediction_psi"] = drift.psi(ref, prediction_values(md, a, b), edges=edges)
    out["error"] = window_error(md, a, b)
    return out


def week_data_quality(md: MeterData, week_start: pd.Timestamp) -> dict[str, np.ndarray]:
    a = md.t(week_start)
    return drift.longest_runs(md.y[a:a + 168])


def test_error(md: MeterData) -> float:
    """Model 2's error over the whole 2017 H2 test period (the error-ratio denominator)."""
    return window_error(md, md.t("2017-07-01"), len(md.index))


# ------------------------------------------------------------------ per-building detectors
MIN_LEVEL_FRAC = 0.5      # a week / reference span needs >= 50 % observed hours for a level
MIN_WEEKEND_H, MIN_WEEKDAY_H = 24, 60


def _masked_mean(v: np.ndarray, m: np.ndarray, min_n: int) -> np.ndarray:
    ok = np.isfinite(v) & m[:, None]
    n = ok.sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.where(ok, v, 0).sum(0) / n
    out[n < min_n] = np.nan
    return out


def _level_and_schedule(md: MeterData, a: int, b: int) -> tuple[np.ndarray, np.ndarray]:
    """Mean reading and weekend/weekday ratio of each building over hours [a, b)."""
    v = md.y[a:b]
    allh = np.ones(b - a, dtype=bool)
    level = _masked_mean(v, allh, int(MIN_LEVEL_FRAC * (b - a)))
    we = md.index[a:b].dayofweek.to_numpy() >= 5
    w_mean = _masked_mean(v, we, MIN_WEEKEND_H)
    d_mean = _masked_mean(v, ~we, MIN_WEEKDAY_H)
    with np.errstate(invalid="ignore", divide="ignore"):
        sched = np.where(d_mean > 0, w_mean / d_mean, np.nan)
    return level, sched


def building_nmae(md: MeterData, a: int, b: int) -> np.ndarray:
    """Per-building nMAE of the stored t+1 h forecasts over [a, b) (NaN with < MIN_ERROR_ROWS rows or mean <= 0)."""
    y, p = md.y[a:b], md.pred[a:b]
    ok = np.isfinite(y) & np.isfinite(p)
    n = ok.sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        mae = np.where(ok, np.abs(p - y), 0).sum(0) / n
        mean = np.where(ok, y, 0).sum(0) / n
        out = mae / mean
    out[(n < MIN_ERROR_ROWS) | ~(mean > 0)] = np.nan
    return out


def h1_building_nmae(md: MeterData) -> np.ndarray:
    """Each building's own Model 2 error level over the whole of 2017 H1 (the per-building error-ratio denominator)."""
    return building_nmae(md, md.t("2017-01-01"), md.t("2017-07-01"))


def building_week(md: MeterData, week_start: pd.Timestamp, h1_nmae: np.ndarray) -> dict[str, np.ndarray]:
    """Per-building values for one week (arrays over md.buildings):
    * level: log(weekly mean / mean over the same 2016 weeks +-2): + = uses more than last year, - = less;
    * schedule: weekend/weekday ratio this week minus the same ratio in the 2016 weeks (a difference, because a
      building that is off at weekends has a ratio of 0);
    * error: per-building nMAE this week / the building's own 2017 H1 nMAE;
    * stuck_value / zero_run / missing_run: longest runs (hours);
    * week_mean / ref_mean: mean hourly reading this week and over the same 2016 weeks +-2, in the meter's own unit
      (NaN with < 50 % observed hours; missing hours are never read as zero). Used for the energy-impact ranking."""
    a = md.t(week_start)
    ra, rb = reference_span(md, week_start, "seasonal")
    lc, sc = _level_and_schedule(md, a, a + 168)
    lr, sr = _level_and_schedule(md, ra, rb)
    with np.errstate(invalid="ignore", divide="ignore"):
        level = np.where((lc > 0) & (lr > 0), np.log(lc / lr), np.nan)
        err = building_nmae(md, a, a + 168) / h1_nmae
    return {"level": level, "schedule": sc - sr, "error": err, **drift.longest_runs(md.y[a:a + 168]),
            "dead_hours": drift.dead_hours(md.y[a:a + 168]), "week_mean": lc, "ref_mean": lr}


def building_means(md: MeterData, week_start: pd.Timestamp) -> tuple[np.ndarray, np.ndarray]:
    """week_mean and ref_mean of building_week() alone (backfill for values computed before they were stored)."""
    a = md.t(week_start)
    ra, rb = reference_span(md, week_start, "seasonal")
    return _level_and_schedule(md, a, a + 168)[0], _level_and_schedule(md, ra, rb)[0]
