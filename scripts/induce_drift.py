"""Induce drift on a COPY of the 2017 H2 test data and re-run Model 2 (t+1 h) on each drifted copy.

    python scripts/induce_drift.py [--scenario heatwave ...] [--out data/monitoring/scenarios]

The real tables in data/processed/unified are only read. For each scenario this writes, under <out>/<scenario>/:
  meter_readings.parquet  2017-07-01 .. 2017-12-31, every meter, long (building_id, meter_type, timestamp, value),
                          same columns/units as unified/meter_readings; drifted where the scenario says so
  weather_hourly.parquet  2017-07-01 .. 2017-12-31, same columns as unified/weather_hourly
  predictions_h1.parquet  Model 2 t+1 h forecasts re-made from the drifted copy for every (building, meter) whose
                          inputs changed, from the drift start on (building_id, meter_type, timestamp, actual, xgboost);
                          all other forecasts are the stored ones (data/outputs/prediction*/predictions_h1.parquet)
  manifest.json           start/end, what was changed, affected buildings, parity check

Scenarios (weeks are Monday-aligned, like the drift windows):
  heatwave         +4 C airTemperature at every site, 2017-07-17 .. 2017-08-07 (3 weeks). Dew point unchanged.
  sensor_fault     one building per meter: readings 0 for 2017-08-14 .. 08-21, then missing until 09-04, then real.
                   The building is drawn among those with a complete 2017 H1 and fault period (no missing hour), so
                   the fault is the only data-quality event.
  new_equipment    +30 % on every consumption meter (not solar) of 10 % of buildings from 2017-09-04 on.
  schedule_change  weekday-level use on weekends in 10 % of buildings from 2017-10-02 on: each weekend hour becomes
                   the mean of the same hour on that week's Monday-Friday (consumption meters, not solar).
Random choices use the seed below; the 10 % samples are drawn independently.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.green_building.config import load_config, path  # noqa: E402
from src.green_building.features import timeseries as fts  # noqa: E402
from src.green_building.models.prediction import train as m2  # noqa: E402
from src.green_building.models.prediction import train_meters as tm  # noqa: E402
from src.green_building.models.prediction.model import load as load_model, model_file  # noqa: E402

SEED = 20170701
BUFFER_START = pd.Timestamp("2017-06-01")   # history for lags (168 h), scale (168 h) and the seasonal baseline
H2_START, H2_END = pd.Timestamp("2017-07-01"), pd.Timestamp("2018-01-01")
SCENARIOS = {
    "heatwave": {"start": "2017-07-17", "end": "2017-08-07", "drift_type": "data_drift",
                 "change": "+4 C airTemperature at every site (dew point unchanged)", "delta_c": 4.0},
    "sensor_fault": {"start": "2017-08-14", "zero_end": "2017-08-21", "end": "2017-09-04", "drift_type": "data_quality",
                     "change": "one building per meter: 0 for a week, then missing for two weeks"},
    "new_equipment": {"start": "2017-09-04", "end": None, "drift_type": "concept_drift", "factor": 1.3, "share": 0.10,
                      "change": "+30 % consumption (all consumption meters) in 10 % of buildings"},
    "schedule_change": {"start": "2017-10-02", "end": None, "drift_type": "concept_drift", "share": 0.10,
                        "change": "weekend hours set to the same hour's Monday-Friday mean in 10 % of buildings"},
}
CHUNK = 250


# ------------------------------------------------------------------ loading (read-only)
def load_real(cfg: dict) -> tuple[dict[str, pd.DataFrame], pd.DataFrame, pd.DataFrame]:
    unified = path("unified", cfg)
    t = ds.dataset(unified / "meter_readings", format="parquet", partitioning="hive").to_table(
        columns=["building_id", "meter_type", "timestamp", "value"],
        filter=ds.field("timestamp") >= pa.scalar(BUFFER_START.to_pydatetime(), pa.timestamp("us"))).to_pandas()
    t["building_id"] = t["building_id"].astype(str)
    t["meter_type"] = t["meter_type"].astype(str)
    index = pd.date_range(BUFFER_START, H2_END - pd.Timedelta(hours=1), freq="h")
    wide = {m: g.pivot(index="timestamp", columns="building_id", values="value").reindex(index).astype("float32")
            for m, g in t.groupby("meter_type")}
    weather = pd.read_parquet(unified / "weather_hourly.parquet")
    weather = weather[weather["timestamp"] >= BUFFER_START].reset_index(drop=True)
    meta = pd.read_parquet(unified / "buildings.parquet")
    return wide, weather, meta


# ------------------------------------------------------------------ scenarios (on copies)
def consumption_buildings(wide: dict[str, pd.DataFrame], cfg: dict) -> list[str]:
    return sorted({b for m in cfg["consumption_meters"] if m in wide for b in wide[m].columns})


def apply(name: str, wide: dict[str, pd.DataFrame], weather: pd.DataFrame, cfg: dict, rng: np.random.Generator):
    """Return drifted copies (wide, weather) and the record of what changed."""
    sc = SCENARIOS[name]
    wide = {m: w.copy() for m, w in wide.items()}
    weather = weather.copy()
    start = pd.Timestamp(sc["start"])
    rec: dict = {"affected": {}}
    if name == "heatwave":
        end = pd.Timestamp(sc["end"])
        sel = (weather["timestamp"] >= start) & (weather["timestamp"] < end)
        weather.loc[sel, "airTemperature"] = weather.loc[sel, "airTemperature"] + sc["delta_c"]
        rec["weather_rows_changed"] = int(sel.sum() - weather.loc[sel, "airTemperature"].isna().sum())
        rec["affected"] = {m: sorted(w.columns) for m, w in wide.items()}
    elif name == "sensor_fault":
        zero_end, end = pd.Timestamp(sc["zero_end"]), pd.Timestamp(sc["end"])
        for m, w in sorted(wide.items()):
            ok = complete_buildings(m, cfg, w, start, end)
            if not ok:
                rec["affected"][m] = []
                continue
            b = str(rng.choice(ok))
            w.loc[(w.index >= start) & (w.index < zero_end), b] = 0.0
            w.loc[(w.index >= zero_end) & (w.index < end), b] = np.nan
            rec["affected"][m] = [b]
        rec["candidates_note"] = "building drawn among those with no missing hour in 2017 H1 and in the fault period"
    else:
        pool = consumption_buildings(wide, cfg)
        chosen = sorted(rng.choice(pool, max(1, int(round(sc["share"] * len(pool)))), replace=False).tolist())
        rec["buildings"] = chosen
        rec["buildings_total"] = len(pool)
        for m in cfg["consumption_meters"]:
            if m not in wide:
                continue
            w = wide[m]
            cols = [b for b in chosen if b in w.columns]
            rec["affected"][m] = cols
            if not cols:
                continue
            after = w.index >= start
            if name == "new_equipment":
                w.loc[after, cols] = w.loc[after, cols] * sc["factor"]
            else:  # schedule_change
                orig = w[cols]
                week = (w.index - pd.to_timedelta(w.index.dayofweek, unit="D")).normalize()
                wkday = orig[w.index.dayofweek < 5]
                level = wkday.groupby([week[w.index.dayofweek < 5], wkday.index.hour]).mean()
                weekend = after & (w.index.dayofweek >= 5)
                keys = pd.MultiIndex.from_arrays([week[weekend], w.index[weekend].hour])
                new = level.reindex(keys).to_numpy()
                cur = orig.loc[weekend].to_numpy()
                w.loc[weekend, cols] = np.where(np.isfinite(new), new, cur).astype("float32")
        # buildings that only have solar are never chosen (pool = consumption meters); solar of chosen buildings unchanged
        rec["affected"]["solar"] = []
    return wide, weather, rec


_H1_COMPLETE: dict[str, set[str]] = {}


def complete_buildings(meter: str, cfg: dict, w: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> list[str]:
    """Buildings of `meter` with no missing hour in 2017 H1 (validation) and in [start, end)."""
    if meter not in _H1_COMPLETE:
        unified = path("unified", cfg)
        t = ds.dataset(unified / "meter_readings", format="parquet", partitioning="hive").to_table(
            columns=["building_id", "timestamp", "value"],
            filter=(ds.field("meter_type") == meter)
            & (ds.field("timestamp") >= pa.scalar(pd.Timestamp("2017-01-01").to_pydatetime(), pa.timestamp("us")))
            & (ds.field("timestamp") < pa.scalar(pd.Timestamp("2017-07-01").to_pydatetime(), pa.timestamp("us")))).to_pandas()
        n = t.dropna(subset=["value"]).groupby(t["building_id"].astype(str)).size()
        _H1_COMPLETE[meter] = set(n[n == 181 * 24].index)
    seg = w[(w.index >= start) & (w.index < end)]
    full = seg.columns[seg.notna().all()]
    return sorted(set(full) & _H1_COMPLETE[meter])


# ------------------------------------------------------------------ Model 2 re-run
def _weather_wide(weather: pd.DataFrame, var: str, sites: pd.Series, index: pd.DatetimeIndex) -> pd.DataFrame:
    by_site = weather.pivot(index="timestamp", columns="site_id", values=var).reindex(index)
    return pd.DataFrame(by_site[sites.values].to_numpy(dtype="float32"), index=index, columns=sites.index)


def model_features(meter: str, cfg: dict) -> list[str] | None:
    if meter == "electricity":
        return None
    f = model_file(1, meter, cfg).parent / "features_h1.json"
    return json.loads(f.read_text(encoding="utf-8"))


def rerun(meter: str, ids: list[str], wide: dict[str, pd.DataFrame], weather: pd.DataFrame, meta: pd.DataFrame,
          cfg: dict, from_ts: pd.Timestamp, until_ts: pd.Timestamp = H2_END, model=None) -> pd.DataFrame:
    """Model 2 t+1 h forecasts for `ids` on the given (possibly drifted) tables, test rows in [from_ts, until_ts)."""
    model = model or load_model(1, meter, cfg)
    feats = model_features(meter, cfg)
    y = wide[meter][ids]
    index = y.index
    sites = meta.set_index("building_id").loc[ids, "site_id"]
    if meter == "electricity":
        d = m2.build_design(1, y, {v: _weather_wide(weather, v, sites, index) for v in m2.WEATHER},
                            fts.building_static(meta, ids))
        n_expected = model.get_booster().num_features()
        if len(d.feature_names) != n_expected:
            raise RuntimeError(f"electricity: {len(d.feature_names)} features, model expects {n_expected}")
    else:
        wvars = list(m2.WEATHER) + tm.EXTRA_WEATHER + ["windDirection"]
        others = {}
        for f in feats:
            if f.startswith("x_") and f.endswith("_lag"):
                o = f[2:-4]
                others[o] = (wide[o].reindex(index=index, columns=ids) if o in wide else
                             pd.DataFrame(np.nan, index=index, columns=ids)).astype("float32")
        d = tm.build_design_x(1, meter, "full", y, {v: _weather_wide(weather, v, sites, index) for v in wvars},
                              tm.full_static(meta, ids, cfg["meters"]), others)
        if d.feature_names != feats:
            raise RuntimeError(f"{meter}: feature names differ from the saved model's features_h1.json")
    mask = np.asarray((index >= max(from_ts, H2_START)) & (index < until_ts))
    ti, bi = np.nonzero(m2.eligible(d, mask))
    return pd.DataFrame({"building_id": np.asarray(ids)[bi], "meter_type": meter, "timestamp": index[ti],
                         "actual": d.y[ti, bi], "xgboost": m2.predict_kwh(model, d, ti, bi).astype("float32")})


def rerun_many(meter: str, ids: list[str], wide, weather, meta, cfg, from_ts, until_ts=H2_END) -> pd.DataFrame:
    if not ids:
        return pd.DataFrame(columns=["building_id", "meter_type", "timestamp", "actual", "xgboost"])
    model = load_model(1, meter, cfg)
    parts = [rerun(meter, ids[i:i + CHUNK], wide, weather, meta, cfg, from_ts, until_ts, model)
             for i in range(0, len(ids), CHUNK)]
    return pd.concat(parts, ignore_index=True)


def parity_check(wide, weather, meta, cfg, rng, n: int = 2) -> dict:
    """Re-run Model 2 on the REAL tables for a few buildings per meter (one test week) and compare with the stored
    forecasts: shows that the re-run reproduces the published model, so differences in scenarios come from the drift."""
    from src.green_building.monitoring.compute import prediction_file
    out = {}
    a, b = pd.Timestamp("2017-07-03"), pd.Timestamp("2017-07-10")
    for m in sorted(wide):
        wk = wide[m][(wide[m].index >= a) & (wide[m].index < b)]
        pool = list(wk.columns[wk.notna().sum() >= 100])   # buildings with readings in the check week
        ids = sorted(rng.choice(pool, min(n, len(pool)), replace=False).tolist())
        new = rerun_many(m, ids, wide, weather, meta, cfg, a, b)
        f = prediction_file(m, 1, cfg)
        st = pq.read_table(f, columns=["building_id", "timestamp", "xgboost"],
                           filters=[("building_id", "in", ids), ("timestamp", ">=", a), ("timestamp", "<", b)]).to_pandas()
        st["building_id"] = st["building_id"].astype(str)
        j = new.merge(st, on=["building_id", "timestamp"], suffixes=("", "_stored"), how="outer", indicator=True)
        both = j["_merge"] == "both"
        diff = (j.loc[both, "xgboost"].astype("float64") - j.loc[both, "xgboost_stored"].astype("float64")).abs()
        rel = diff / j.loc[both, "xgboost_stored"].abs().clip(lower=1e-6)
        out[m] = {"buildings": ids, "rows_compared": int(both.sum()), "rows_only_one_side": int((~both).sum()),
                  "max_abs_diff": float(diff.max()) if len(diff) else None,
                  "max_rel_diff": float(rel.max()) if len(rel) else None}
    return out


# ------------------------------------------------------------------ writing
def to_long(wide: dict[str, pd.DataFrame]) -> pd.DataFrame:
    parts = []
    for m, w in sorted(wide.items()):
        h2 = w[w.index >= H2_START]
        f = h2.rename_axis("timestamp").reset_index().melt(id_vars="timestamp", var_name="building_id", value_name="value")
        f["meter_type"] = m
        parts.append(f[["building_id", "meter_type", "timestamp", "value"]])
    out = pd.concat(parts, ignore_index=True)
    return out.sort_values(["meter_type", "building_id", "timestamp"], kind="stable").reset_index(drop=True)


def write_parquet(frame: pd.DataFrame, f: Path) -> None:
    for c in ("building_id", "meter_type", "site_id"):
        if c in frame:
            frame[c] = frame[c].astype(str)
    pq.write_table(pa.Table.from_pandas(frame, preserve_index=False), f, row_group_size=200_000, compression="zstd")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenario", action="append", choices=list(SCENARIOS))
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "monitoring" / "scenarios")
    ap.add_argument("--skip-parity", action="store_true")
    a = ap.parse_args(argv)
    cfg = load_config()
    t0 = time.time()
    wide, weather, meta = load_real(cfg)
    print(f"loaded real 2017-06..12 tables (read-only) in {time.time() - t0:.0f}s", flush=True)
    parity = None if a.skip_parity else parity_check(wide, weather, meta, cfg, np.random.default_rng(SEED))
    if parity:
        print("parity on real data:", json.dumps({m: (p["rows_compared"], p["max_rel_diff"]) for m, p in parity.items()}), flush=True)
    for i, name in enumerate(a.scenario or list(SCENARIOS)):
        t1 = time.time()
        rng = np.random.default_rng(SEED + list(SCENARIOS).index(name))
        dw, dweather, rec = apply(name, wide, weather, cfg, rng)
        out = a.out / name
        out.mkdir(parents=True, exist_ok=True)
        write_parquet(to_long(dw), out / "meter_readings.parquet")
        write_parquet(dweather[dweather["timestamp"] >= H2_START].reset_index(drop=True), out / "weather_hourly.parquet")
        sc = SCENARIOS[name]
        start = pd.Timestamp(sc["start"])
        # heatwave: inputs differ only from the start until 48 h after the end (24-h temperature mean, t+1 h)
        until = pd.Timestamp(sc["end"]) + pd.Timedelta(hours=48) if name == "heatwave" else H2_END
        if name == "heatwave":
            rerun_ids = rec["affected"]
        else:  # a building's meters feed each other's models (cross-meter features): re-run all its meters
            changed = {b for bs in rec["affected"].values() for b in bs}
            rerun_ids = {m: sorted(set(w.columns) & changed) for m, w in dw.items()}
        preds = [rerun_many(m, ids, dw, dweather, meta, cfg, start, until) for m, ids in sorted(rerun_ids.items())]
        p = pd.concat([x for x in preds if len(x)], ignore_index=True)
        write_parquet(p, out / "predictions_h1.parquet")
        manifest = {"scenario": name, **{k: v for k, v in sc.items()}, "seed": SEED + list(SCENARIOS).index(name),
                    "copy_of": "data/processed/unified (2017-07-01 .. 2017-12-31); real tables not modified",
                    "affected_counts": {m: len(v) for m, v in rec["affected"].items()},
                    "affected": rec["affected"], **{k: v for k, v in rec.items() if k != "affected"},
                    "reran": {"rows": int(len(p)), "from": str(start), "until": str(until),
                              "series": {m: len(v) for m, v in rerun_ids.items()}},
                    "parity_on_real_data": parity}
        (out / "manifest.json").write_text(json.dumps(manifest, indent=1, default=str) + "\n", encoding="utf-8")
        print(f"{name}: {len(p):,} forecast rows re-made, {time.time() - t1:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
