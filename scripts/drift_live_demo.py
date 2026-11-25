"""Live drift demo: apply a drift to an in-memory copy of a sample of real 2017 data and run every detector on it.

    python scripts/drift_live_demo.py --scenario heatwave --size 4 --meter electricity --weeks 4
    python scripts/drift_live_demo.py --scenario new_equipment --size 0.5 --meter steam --weeks 6 --buildings 40

--size per scenario (default in brackets):
  heatwave         degrees C added to the air temperature at every site                         [4]
  sensor_fault     days one building reads 0; it is then missing until the end of the drift    [7]
  new_equipment    relative increase in use of --share of the sampled buildings (0.3 = +30 %)   [0.3]
  schedule_change  share of the gap to the weekday level closed on weekend hours (1 = weekday)  [1.0]

The real data is only read (pyarrow, no write path anywhere in this script): a seeded sample of the meter's monitored
buildings, 2016-2017, with its site weather and stored Model 2 forecasts. The drift is applied to a copy in memory from
--start (a Monday in 2017 H2; default: the batch scenario's start) for --weeks weeks; Model 2 (t+1 h) is re-run on every changed series with
the same code as scripts/induce_drift.py. Each week from two weeks before the start is then checked with the batch
detectors and their calibrated thresholds (configs/monitoring.yaml, reports/phase3/*thresholds.json): pooled KS per
input, prediction PSI, error ratio, site weather, and per building data quality, dead meter, level, schedule and own
error. Alerts that the real data raises in the same week are counted but not listed (they are not caused by the drift).
The portfolio alert is skipped (it is calibrated on every building of the meter). Pooled detectors on a sample are
noisier than on the whole meter, so a pooled alert here is indicative only.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from src.green_building.config import load_config, path  # noqa: E402
from src.green_building.monitoring import compute as c  # noqa: E402
from src.green_building.monitoring import live  # noqa: E402
from src.green_building.monitoring import run as R  # noqa: E402

SCEN = {"heatwave": ("2017-07-17", 4.0, "°C added to the air temperature at every site"),
        "sensor_fault": ("2017-08-14", 7.0, "days the meter reads 0, then missing to the end of the drift"),
        "new_equipment": ("2017-09-04", 0.3, "relative increase in use"),
        "schedule_change": ("2017-10-02", 1.0, "share of the gap to the weekday level closed at weekends")}
ACTION_TAG = {"check_meter": "CHECK METER", "monitor": "monitor", "investigate_building": "INVESTIGATE BUILDING",
              "retrain_candidate": "RETRAIN CANDIDATE"}


def apply_drift(name: str, size: float, d: c.MeterData, sw: c.SiteWeather, a: int, b: int, share: float,
                rng: np.random.Generator) -> list[str]:
    """Change the copy `d` (and the site weather copy) in hours [a, b); return the changed buildings."""
    if name == "heatwave":
        d.weather["airTemperature"][a:b] += size
        sw.weather["airTemperature"][a:b] += size
        return list(d.buildings)
    if name == "sensor_fault":
        full = [j for j in range(len(d.buildings)) if np.isfinite(d.y[a:b, j]).all()] or list(range(len(d.buildings)))
        j = int(rng.choice(full))
        z = min(a + int(round(size * 24)), b)
        d.y[a:z, j] = 0.0
        d.y[z:b, j] = np.nan
        return [d.buildings[j]]
    k = max(1, int(round(share * len(d.buildings))))
    cols = sorted(rng.choice(len(d.buildings), k, replace=False).tolist())
    if name == "new_equipment":
        d.y[a:b, cols] *= (1 + size)
    else:   # schedule_change: weekend hours move towards the mean of the same hour on that week's Monday-Friday
        idx = d.index
        for t0 in range(a, b, 168):
            wk = slice(t0, min(t0 + 168, b))
            dow, hr = idx[wk].dayofweek.to_numpy(), idx[wk].hour.to_numpy()
            seg = d.y[wk][:, cols]
            for h in range(24):
                wd, we = (dow < 5) & (hr == h), (dow >= 5) & (hr == h)
                if not we.any() or not wd.any():
                    continue
                with np.errstate(invalid="ignore"):
                    lvl = np.nanmean(seg[wd], axis=0)
                cur = seg[we]
                seg[we] = np.where(np.isfinite(lvl), cur + size * (lvl - cur), cur)
            d.y[wk, cols] = seg
    return [d.buildings[j] for j in cols]


def rerun_model2(meter: str, changed: list[str], d: c.MeterData, cfg: dict, start: pd.Timestamp, end: pd.Timestamp,
                 heat: float | None) -> int:
    """Re-make Model 2's t+1 h forecasts for the changed series on the drifted copy (scripts/induce_drift.py code)."""
    import induce_drift as I
    lo, hi = d.t(start - pd.Timedelta(days=21)), d.t(end)
    index = d.index[lo:hi]
    wide = {meter: pd.DataFrame(d.y[lo:hi], index=index, columns=d.buildings)}
    if meter != "electricity":   # cross-meter features: the sampled buildings' other meters, real values (unchanged)
        for o in cfg["meters"]:
            if o != meter:
                _, ob, oy = c.load_readings(o, cfg, d.buildings)
                wide[o] = pd.DataFrame(oy[lo:hi], index=index, columns=ob).reindex(columns=d.buildings)
    unified = path("unified", cfg)
    w = pd.read_parquet(unified / "weather_hourly.parquet")
    w = w[(w["timestamp"] >= index[0]) & (w["timestamp"] <= index[-1])].reset_index(drop=True)
    if heat is not None:
        sel = (w["timestamp"] >= start) & (w["timestamp"] < end)
        w.loc[sel, "airTemperature"] = w.loc[sel, "airTemperature"] + heat
    meta = pd.read_parquet(unified / "buildings.parquet")
    p = I.rerun_many(meter, changed, wide, w, meta, cfg, start, end)
    cols = {b: i for i, b in enumerate(d.buildings)}
    a, b = d.t(start), d.t(end)
    for bld in changed:
        d.pred[a:b, cols[bld]] = np.nan
    c._wide_from_long(p, "xgboost", d.index, cols, d.pred)
    return len(p)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenario", choices=list(SCEN), required=True)
    ap.add_argument("--size", type=float, default=None)
    ap.add_argument("--meter", default="electricity")
    ap.add_argument("--weeks", type=int, default=4)
    ap.add_argument("--buildings", type=int, default=60, help="buildings sampled from the meter (default 60)")
    ap.add_argument("--share", type=float, default=0.1, help="share of the sample changed by new_equipment / schedule_change")
    ap.add_argument("--start", default=None, help="Monday the drift starts (default: the batch scenario's start)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    t0 = time.time()
    cfg = load_config()
    start_s, default_size, size_desc = SCEN[a.scenario]
    size = default_size if a.size is None else a.size
    start = pd.Timestamp(a.start or start_s)
    if start.dayofweek or start < pd.Timestamp("2017-07-17") or start >= pd.Timestamp("2017-12-25"):
        sys.exit("--start must be a Monday between 2017-07-17 and 2017-12-18 (2017 H2, where Model 2 is re-run; "
                 "two earlier weeks are shown for comparison)")
    end = min(start + pd.Timedelta(weeks=a.weeks), pd.Timestamp("2018-01-01"))
    th = live.thresholds()
    monitored = sorted(th["building"].get(a.meter, {}).get("level", {}))
    if not monitored:
        sys.exit(f"no monitored buildings for meter {a.meter!r}")
    rng = np.random.default_rng(a.seed)
    sample = sorted(rng.choice(monitored, min(a.buildings, len(monitored)), replace=False).tolist())
    md = c.load_meter(a.meter, cfg, sample)          # read-only
    sw = c.load_site_weather(cfg)                   # read-only
    t_load = time.time() - t0
    d = md.copy()
    dsw = c.SiteWeather(sw.index, sw.sites, {k: v.copy() for k, v in sw.weather.items()})
    changed = apply_drift(a.scenario, size, d, dsw, d.t(start), d.t(end), a.share, rng)
    t1 = time.time()
    n_pred = rerun_model2(a.meter, changed, d, cfg, start, end, size if a.scenario == "heatwave" else None)
    t_m2 = time.time() - t1

    thr = live.meter_thresholds(a.meter, md.buildings, list(md.sites))
    te = th["config"]["test_error"][a.meter]
    h1 = c.h1_building_nmae(md)
    msites = sorted(set(md.sites))
    det = R.Detector()
    weeks = list(pd.date_range(start - pd.Timedelta(weeks=2), end - pd.Timedelta(days=7), freq="7D"))
    real, drifted = {}, {}
    for w in weeks:
        for out, (m_, s_) in ((real, (md, sw)), (drifted, (d, dsw))):
            wk = {"seasonal": det.week(m_, w, "seasonal"), "bld": c.building_week(m_, w, h1), "site": c.site_week(s_, w, msites)}
            out[str(w.date())] = R.week_alerts(a.meter, md.buildings, wk, thr, te)
    R.assign_actions(real)
    R.assign_actions(drifted)

    print(f"\nLive drift demo: {a.scenario}, size {size:g} ({size_desc}), meter {a.meter}")
    print(f"Sample: {len(md.buildings)} of {len(monitored)} monitored {a.meter} buildings (seed {a.seed}), {len(msites)} sites. "
          f"Drift {start.date()} to {(end - pd.Timedelta(days=1)).date()} ({a.weeks} weeks) on an in-memory copy; "
          f"the real data is only read.")
    print(f"Changed: {len(changed)} building(s){': ' + ', '.join(changed) if len(changed) <= 6 else ''}. "
          f"Model 2 re-run: {n_pred:,} hourly forecasts. Thresholds: rule {th['rule']} (configs/monitoring.yaml).\n")
    first: dict[str, str] = {}
    for w in weeks:
        ws = str(w.date())
        rk = {tuple(x["key"]) for x in real[ws]}
        new = [x for x in drifted[ws] if tuple(x["key"]) not in rk]
        phase = "before the drift" if w < start else f"drift week {(w - start).days // 7 + 1}"
        print(f"Week of {ws} ({phase}): {len(new)} new alert(s); {len(real[ws])} also raised by the real data that week (not listed)")
        order = {"check_meter": 0, "retrain_candidate": 1, "investigate_building": 2, "monitor": 3}
        for x in sorted(new, key=lambda x: (order[x["recommended_action"]], x["scope"], x["message"]))[:12]:
            print(f"   [{ACTION_TAG[x['recommended_action']]}] {x['message']}")
            first.setdefault(R.detector(tuple(x["key"])), ws)
        if len(new) > 12:
            print(f"   ... and {len(new) - 12} more")
    print("\nFirst new alert per detector: " + (", ".join(f"{k} {v}" for k, v in sorted(first.items(), key=lambda kv: kv[1]))
                                                 or "none: the drift was not caught"))
    never = [k for k in ["ks", "prediction_psi", "error_ratio", "site_weather", "data_quality", "dead_meter", "building_level",
                         "building_schedule", "building_error"] if k not in first]
    print("Detectors with no new alert: " + (", ".join(never) or "none"))
    print(f"\nDone in {time.time() - t0:.0f} s (loading {t_load:.0f} s, Model 2 re-run {t_m2:.0f} s). Portfolio alert not run "
          "(calibrated on all buildings); pooled detectors on a sample are indicative only.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
