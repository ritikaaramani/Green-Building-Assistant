"""Pick the default building, meter and week of the site's "Induce drift" panel (MLOps tab). Read-only.

    python scripts/pick_drift_demo.py [--meter electricity] [--per-site 6]

Rule, in this order:
1. Site-weeks (Monday weeks of 2017, api/site.py DRIFT_YEAR) where the real week raises no site weather alert and the
   default heatwave does (POST /api/v1/monitoring/check logic, monitoring/live.py).
2. Buildings of those sites with `meter` drift thresholds, not Model 1 "check data" on any meter, a reliable Model 4
   card with a cooling slope (so the heatwave visibly changes energy use), and all 168 hours of the week observed (up
   to --per-site per site, in id order).
3. Keep the building-weeks where the real week raises no alert at all and every drift type at its default size and
   first mode (monitoring/simulate.py SIZES, MODES) raises at least one.
4. Among those, the largest smallest margin: min over the drift types of (largest alert value / its threshold).
Prints the choice and the candidates; the result is copied into api/site.py DRIFT_DEMO by hand.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.green_building.api import site  # noqa: E402
from src.green_building.monitoring import live  # noqa: E402
from src.green_building.monitoring import simulate as S  # noqa: E402


def margin(alerts: list[dict]) -> float:
    r = [abs(a["value"]) / abs(a["threshold"]) for a in alerts
         if a.get("value") is not None and a.get("threshold") not in (None, 0)]
    return max(r) if r else (1.0 if alerts else 0.0)


def check(bid, meter, site_id, start, y, w):
    return live.check_week(bid, meter, site_id, start, y, w, None)["alerts"]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--meter", default="electricity")
    ap.add_argument("--per-site", type=int, default=6)
    a = ap.parse_args(argv)
    eff = pd.read_parquet(site.OUTPUTS / "efficiency" / "efficiency.parquet", columns=["building_id", "efficiency_band"])
    bad = set(eff.loc[eff["efficiency_band"] == "check_data", "building_id"].astype(str))
    b = site._app().buildings().reset_index()
    thr = set(live.thresholds()["building"].get(a.meter, {}).get("missing_run", {}))
    perf = site._app().performance()
    cool = set(perf.loc[(perf["meter_type"] == a.meter) & perf["model_reliable"].astype(bool)
                        & (perf["cooling_slope_per_c_day"] > 0), "building_id"].astype(str))
    pool = b[b["building_id"].isin(thr) & ~b["building_id"].isin(bad) & b["building_id"].isin(cool)].sort_values("building_id")
    weeks = pd.date_range(*site.DRIFT_YEAR, freq="7D")
    found = []
    for site_id, g in pool.groupby("site_id"):
        w_all = pd.read_parquet(site.UNIFIED / "weather_hourly.parquet", columns=["site_id", "timestamp", *site.V1_WEATHER],
                                filters=[("site_id", "==", site_id)]).drop(columns="site_id").set_index("timestamp").sort_index()
        sw = []
        for wk in weeks:
            w = w_all.reindex(S.week_index(wk))
            k0 = live.site_week_values(wk, site_id, w, str(ROOT))
            k1 = live.site_week_values(wk, site_id, S.apply(S.Drift("heatwave"), wk, np.zeros(S.WEEK_H), w).weather, str(ROOT))
            t = live.thresholds()["site"].get(site_id, {})
            fires = lambda k: any(np.isfinite(v) and t.get(f) is not None and v > t[f] for f, v in k.items())  # noqa: E731
            if not fires(k0) and fires(k1):
                sw.append(wk)
        print(f"{site_id}: {len(sw)} weeks where only the heatwave fires the site check", flush=True)
        for bid in g["building_id"].head(a.per_site):
            for wk in sw:
                _, y, w = site.drift_week_data(bid, a.meter, wk)
                if not np.isfinite(y).all() or (y <= 0).all():
                    continue
                if check(bid, a.meter, site_id, wk, y, w):
                    continue
                ms = {}
                card = site.m4_card(bid, a.meter)
                for kind in S.KINDS:
                    r = S.apply(S.Drift(kind), wk, y, w, card=card)
                    al = check(bid, a.meter, site_id, wk, r.readings, r.weather)
                    if not al:
                        break
                    ms[kind] = round(margin(al), 3)
                else:
                    found.append({"building_id": bid, "site_id": site_id, "week": str(wk.date()), "margins": ms,
                                  "score": min(ms.values())})
    found.sort(key=lambda x: (-x["score"], x["building_id"], x["week"]))
    print(json.dumps(found[:10], indent=1))
    if not found:
        print("no building-week satisfies the rule", file=sys.stderr)
        return 1
    print("choice:", json.dumps({"building_id": found[0]["building_id"], "meter": a.meter, "week": found[0]["week"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
