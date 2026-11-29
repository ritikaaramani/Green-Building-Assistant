"""Facts for each intent: short sentences built only from the real files (data.py), each with its unit and source.

Rules kept here (CLAUDE.md): no number that a file does not hold (only rounding, counts and sums of one meter's own
values); units on every quantity; different meters are never added; missing readings are left out, never zero;
BDG2 covers 2016-01-01 to 2017-12-31.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Optional

import pandas as pd

from src.green_building.assistant import data as D

PERIOD = "BDG2 covers 2016-01-01 to 2017-12-31 (train 2016, validation 2017 H1, test 2017 H2)"

SOURCES = {
    "buildings": ("Building metadata", D.FILES["buildings"], "/api/site/building/{id}"),
    "m1": ("Model 1 · efficiency (peer benchmark)", D.FILES["efficiency"], "/api/site/m1/{id}"),
    "m2": ("Model 2 · XGBoost forecast accuracy, test period", D.FILES["m2_h1"] + ", " + D.FILES["m2_h24"],
           "/api/site/building/{id}"),
    "m2_pred": ("Model 2 · day-ahead (t+24 h) forecasts", D.FILES["predictions_h24"],
                "/api/site/series/{id}?meter=electricity&horizon=24"),
    "m3": ("Model 3 · anomaly episodes (IsolationForest on Model 2 residuals)", D.FILES["episodes"],
           "/api/site/series/{id}?meter=electricity"),
    "m4": ("Model 4 · change-point weather model", D.FILES["performance"], "/api/site/building/{id}"),
    "recs": ("Integrated recommendations (M1–M4)", D.FILES["recommendations"], "/api/site/building/{id}"),
    "daily": ("Daily consumption", D.FILES["daily"], None),
    "versions": ("Model version history", D.FILES["versions"], "/api/v1/versions"),
    "project": ("Project documentation", "README.md, docs/model_cards/", None),
}
METER_LABEL = {"electricity": "electricity", "chilledwater": "chilled water", "steam": "steam", "hotwater": "hot water",
               "gas": "gas", "water": "water", "irrigation": "irrigation", "solar": "solar"}
FORM = {"1P": "no clear temperature dependence (a constant baseload plus a weekend offset)",
        "3PH": "use rises as it gets colder (heating)", "3PC": "use rises as it gets warmer (cooling)",
        "5P": "use rises both when it is cold (heating) and when it is warm (cooling)"}


@dataclass
class Facts:
    facts: list[dict] = field(default_factory=list)       # {"text", "source"}
    sources: set[str] = field(default_factory=set)
    links: list[dict] = field(default_factory=list)       # {"label", "hash"}
    missing: list[str] = field(default_factory=list)      # what could not be answered (plain sentences)

    def add(self, text: str, source: str) -> None:
        self.facts.append({"text": text, "source": source})
        self.sources.add(source)

    def link(self, label: str, view: str, building: Optional[str] = None, meter: str = "electricity") -> None:
        h = f"#{view}/{building}/{meter}" if building else f"#{view}"
        if all(x["hash"] != h for x in self.links):
            self.links.append({"label": label, "hash": h})


def num(v, d: Optional[int] = None) -> str:
    """Rounded with thousands separators (the LLM is told to copy these strings, so the check can find them)."""
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "n/a"
    x = float(v)
    if d is None:
        d = 0 if abs(x) >= 100 else 1 if abs(x) >= 10 else 2
    s = f"{x:,.{d}f}"
    return "0" if re.fullmatch(r"-?0(\.0+)?", s) else s


def _ok(v) -> bool:
    return v is not None and not (isinstance(v, float) and not math.isfinite(v)) and not pd.isna(v)


def unit_of(row: pd.Series, meter: str) -> str:
    u = row.get("unit") if hasattr(row, "get") else None
    if isinstance(u, str) and u:
        return u
    return "kWh" if meter in ("electricity", "solar") else "native units"


def source_list(keys: set[str], building: Optional[str]) -> list[dict]:
    out = []
    for k in [k for k in SOURCES if k in keys]:
        label, file, ep = SOURCES[k]
        out.append({"id": k, "label": label, "file": file,
                    "endpoint": ep.replace("{id}", building or "<building_id>") if ep else None})
    return out


# ------------------------------------------------------------------ per building
def building_meta(f: Facts, bid: str) -> pd.Series:
    b = D.buildings()
    m = b.loc[bid]
    parts = [f"{bid} is at site {m.get('site_id')}"]
    if _ok(m.get("primaryspaceusage")):
        parts.append(f"primary use {m.get('primaryspaceusage')}")
    if _ok(m.get("sqm")):
        parts.append(f"floor area {num(m.get('sqm'), 0)} m²")
    if _ok(m.get("yearbuilt")):
        parts.append(f"built in {int(m.get('yearbuilt'))}")
    meters = [METER_LABEL[x] for x in D.METERS if bool(m.get(f"has_{x}"))]
    f.add(", ".join(parts) + "." + (f" Meters: {', '.join(meters)}." if meters else " No meters are listed."), "buildings")
    if not _ok(m.get("sqm")):
        f.add(f"BDG2 gives no floor area for {bid}.", "buildings")
    return m


def efficiency(f: Facts, bid: str, meter: Optional[str]) -> None:
    e = D.efficiency()
    rows = e[e["building_id"] == bid]
    if meter:
        rows = rows[rows["meter_type"] == meter]
    f.link("Open the Efficiency tab", "m1", bid, meter or "electricity")
    if rows.empty:
        f.missing.append(f"Model 1 has no efficiency result for {bid}" + (f" on {METER_LABEL[meter]}" if meter else "") + ".")
        return
    rows = rows.assign(_o=rows["meter_type"].map({m: i for i, m in enumerate(D.METERS)})).sort_values("_o")
    for _, r in rows.iterrows():
        m, unit = r["meter_type"], unit_of(r, r["meter_type"])
        band = str(r.get("efficiency_band"))
        lab = METER_LABEL.get(m, m)
        if band == "check_data":
            f.add(f"Model 1 marks {lab} as 'check data': its readings look implausible for benchmarking, so no band is given.", "m1")
            continue
        txt = (f"{cap(lab)}: Model 1 band '{band.replace('_', ' ')}', peer percentile {num(r.get('efficiency_percentile'), 1)} "
               f"of 100 among {num(r.get('peer_n'), 0)} '{r.get('peer_group')}' peers (100 = least energy-intensive; based on 2016).")
        f.add(txt, "m1")
        if _ok(r.get("intensity_per_sqm_yr")):
            f.add(f"{cap(lab)} intensity in 2016: {num(r.get('intensity_per_sqm_yr'), 1)} {unit} per m² per year, vs a peer "
                  f"median of {num(r.get('peer_median_intensity'), 1)} {unit} per m² per year.", "m1")
        if band == "uncertain":
            f.add(f"The {lab} band is 'uncertain' because it was not stable when the year was resampled.", "m1")
        elif _ok(r.get("confidence_level")):
            f.add(f"Confidence in the {lab} band: {r.get('confidence_level')} ({num(r.get('confidence'), 2)} of bootstrap "
                  f"resamples give the same band).", "m1")
        if _ok(r.get("band_2017")) and _ok(r.get("efficiency_percentile_2017")):
            f.add(f"In 2017 the {lab} percentile was {num(r.get('efficiency_percentile_2017'), 1)} (band "
                  f"'{str(r.get('band_2017')).replace('_', ' ')}').", "m1")


def forecast(f: Facts, bid: str, meter: Optional[str]) -> None:
    f.link("Open the Prediction tab", "m2", bid)
    if meter and meter != "electricity":
        f.missing.append(f"The assistant reads Model 2 forecasts for electricity only; open the Prediction tab for {METER_LABEL[meter]}.")
    f.add("BDG2 ends on 2017-12-31, so Model 2's forecasts are for the 2017 test period, not for future dates.", "project")
    any_metric = False
    for h, name, base in ((1, "hour-ahead (t+1 h)", "persistence"), (24, "day-ahead (t+24 h)", "persistence")):
        try:
            p = D.m2_test_metrics(h)
        except D.DataUnavailable:
            continue
        if bid not in p.index:
            continue
        r, any_metric = p.loc[bid], True
        f.add(f"Model 2 {name} electricity forecast, test period 2017 H2 ({num(r.get('rows'), 0)} hours): mean absolute error "
              f"{num(r.get('xgboost_mae'))} kWh per hour, vs {num(r.get(f'{base}_mae'))} kWh per hour for the persistence "
              f"baseline and {num(r.get('seasonal_naive_mae'))} kWh per hour for the seasonal-naive baseline; average "
              f"measured use {num(r.get('mean_actual'))} kWh per hour.", "m2")
    if not any_metric:
        f.missing.append(f"Model 2 has no test-period forecast accuracy for {bid}.")
        return
    try:
        t = D.last_day_forecast(bid)
    except D.DataUnavailable:
        f.missing.append("The hourly forecast table is not available in this deployment, so the last-day forecast is not shown.")
        return
    t = t.dropna(subset=["actual", "xgboost"]) if len(t) else t
    if len(t):
        f.add(f"Last day of BDG2 (2017-12-31): Model 2's day-ahead forecasts total {num(t['xgboost'].sum(), 0)} kWh vs "
              f"{num(t['actual'].sum(), 0)} kWh measured, over the {len(t)} hours that have both values.", "m2_pred")
        top = t.loc[t["xgboost"].idxmax()]
        f.add(f"Highest forecast hour that day: {pd.Timestamp(top['timestamp']).strftime('%H:00')} with "
              f"{num(top['xgboost'])} kWh forecast ({num(top['actual'])} kWh measured).", "m2_pred")


def anomalies(f: Facts, bid: str, meter: Optional[str], year: Optional[int]) -> None:
    f.link("Open the Anomalies tab", "m3", bid)
    if meter and meter != "electricity":
        f.missing.append(f"The published Model 3 detector covers electricity; {METER_LABEL[meter]} anomalies are not in the file the assistant reads.")
    b = D.buildings().loc[bid]
    if not bool(b.get("has_electricity")):
        f.missing.append(f"Model 3 runs on electricity and {bid} has no electricity meter.")
        return
    if year == 2016:
        f.missing.append("Model 3 episodes cover 2017 only (2016 is the training year).")
        return
    e = D.episodes()
    e = e[e["building_id"] == bid]
    if e.empty:
        scored = False
        try:
            scored = bid in D.m2_test_metrics(1).index
        except D.DataUnavailable:
            pass
        if scored:
            f.add(f"Model 3 found no anomaly episodes in {bid}'s electricity in 2017.", "m3")
        else:
            f.missing.append(f"Model 3 has no anomaly results for {bid} (it was not scored).")
        return
    n_hours = int(e["flagged_hours"].sum()) if "flagged_hours" in e else None
    sev = e["severity"].value_counts()
    sev_txt = ", ".join(f"{int(sev[s])} {s}" for s in ("high", "medium", "low") if s in sev)
    f.add(f"Model 3 found {len(e)} anomaly episodes in {bid}'s electricity in 2017 ({sev_txt} severity"
          + (f"; {n_hours} flagged hours" if n_hours is not None else "") + ").", "m3")
    for split, label in (("validation", "2017 H1 (validation)"), ("test", "2017 H2 (test)")):
        k = int((e["split"] == split).sum())
        if k:
            f.add(f"{k} of them are in {label}.", "m3")
    types = e["type"].value_counts().head(4)
    f.add("Most common types: " + ", ".join(f"{str(t).replace('_', ' ')} ({int(c)})" for t, c in types.items()) + ".", "m3")
    ex = e["excess_kwh"].dropna()
    if len(ex):
        f.add(f"Energy above the Model 2 forecast during the episodes: {num(ex[ex > 0].sum(), 0)} kWh in total "
              f"(electricity only).", "m3")
    for _, r in e.sort_values("peak_score", ascending=False).head(3).iterrows():
        f.add(f"Strong episode: {pd.Timestamp(r['start']).strftime('%Y-%m-%d %H:00')}, {int(r['duration_h'])} h, "
              f"{str(r['type']).replace('_', ' ')}, {r['severity']} severity"
              + (f", {num(r['excess_kwh'], 0)} kWh vs forecast" if _ok(r.get("excess_kwh")) else "") + ".", "m3")


def performance(f: Facts, bid: str, meter: Optional[str]) -> None:
    p = D.performance()
    rows = p[p["building_id"] == bid]
    if meter:
        rows = rows[rows["meter_type"] == meter]
    f.link("Open the Performance tab", "m4", bid, meter or "electricity")
    if rows.empty:
        f.missing.append(f"Model 4 has no weather model for {bid}" + (f" on {METER_LABEL[meter]}" if meter else "") + ".")
        return
    rows = rows.assign(_o=rows["meter_type"].map({m: i for i, m in enumerate(D.METERS)})).sort_values("_o").head(3)
    for _, r in rows.iterrows():
        m, unit = r["meter_type"], unit_of(r, r["meter_type"])
        lab = METER_LABEL.get(m, m)
        form = str(r.get("model_form"))
        f.add(f"{cap(lab)}: Model 4 picked the {form} change-point model: {FORM.get(form, 'see the Performance tab')}.", "m4")
        if _ok(r.get("baseload_daily")):
            f.add(f"{cap(lab)} baseload: {num(r.get('baseload_daily'), 0)} {unit} per day; weekend offset "
                  f"{num(r.get('weekend_offset_daily'), 0)} {unit} per day.", "m4")
        if form in ("3PH", "5P") and _ok(r.get("heating_slope_per_c_day")):
            f.add(f"{cap(lab)} heating: +{num(r.get('heating_slope_per_c_day'))} {unit} per day for each °C below "
                  f"{num(r.get('heating_balance_c'), 1)} °C; heating share {num(100 * r.get('heating_share'), 0)}% of use.", "m4")
        if form in ("3PC", "5P") and _ok(r.get("cooling_slope_per_c_day")):
            f.add(f"{cap(lab)} cooling: +{num(r.get('cooling_slope_per_c_day'))} {unit} per day for each °C above "
                  f"{num(r.get('cooling_balance_c'), 1)} °C; cooling share {num(100 * r.get('cooling_share'), 0)}% of use.", "m4")
        if _ok(r.get("test_cvrmse")):
            rel = "reliable" if bool(r.get("model_reliable")) else "not reliable (validation CV(RMSE) above 0.30)"
            f.add(f"{cap(lab)} model fit on the 2017 H2 test days: CV(RMSE) {num(r.get('test_cvrmse'), 2)} vs "
                  f"{num(r.get('test_baseline_cvrmse'), 2)} for the no-weather baseline; the model is {rel}.", "m4")
        flags = [n for k, n in (("flag_high_after_hours", "high after-hours use"), ("flag_weekend_operation", "weekend operation"),
                                ("flag_high_baseload", "high baseload"), ("flag_weather_sensitive", "weather sensitive"))
                 if bool(r.get(k))]
        f.add(f"{cap(lab)} flags: {', '.join(flags) if flags else 'none raised'}.", "m4")


def recommendations(f: Facts, bid: str, n: int = 4) -> None:
    r = D.recommendations()
    r = r[r["building_id"] == bid].sort_values("rank")
    f.link("Open the Building page", "building", bid)
    if r.empty:
        f.missing.append(f"The recommendation engine produced no recommendations for {bid}.")
        return
    f.add(f"{len(r)} recommendations for {bid}; the top {min(n, len(r))} by priority follow.", "recs")
    for _, x in r.head(n).iterrows():
        models = ", ".join(x["models"]) if isinstance(x.get("models"), list) else ""
        txt = f"#{int(x['rank'])} {x['action']} ({x['severity']} severity; from {models}). Why: {x['reason']}"
        ev = x.get("evidence")
        if isinstance(ev, list) and ev:
            txt += f" Evidence: {ev[0]}"
        if _ok(x.get("energy_impact_kwh_yr")):
            txt += f" Electricity at stake: about {num(x['energy_impact_kwh_yr'], 0)} kWh per year above expected (an estimate)."
        f.add(txt, "recs")
    if "score_basis" in r and (r["score_basis"] == "assumption").any():
        f.add("Priorities use the recommendation catalog's assumptions; check feasibility on site before acting.", "recs")


def summary(f: Facts, bid: str, meter: Optional[str]) -> None:
    building_meta(f, bid)
    f.link("Open the Building page", "building", bid)
    m = meter or "electricity"
    for fn, args in ((efficiency, (bid, m)), (performance, (bid, m))):
        sub = Facts()
        try:
            fn(sub, *args)
        except D.DataUnavailable as exc:
            f.missing.append(f"Not available in this deployment: {exc}.")
            continue
        for x in sub.facts[:2]:
            f.add(x["text"], x["source"])
        f.missing.extend(sub.missing)
    try:
        e = D.episodes()
        k = int((e["building_id"] == bid).sum())
        if k:
            f.add(f"Model 3 found {k} electricity anomaly episodes in 2017.", "m3")
    except D.DataUnavailable:
        pass
    try:
        r = D.recommendations()
        r = r[r["building_id"] == bid].sort_values("rank")
        if len(r):
            f.add(f"Top recommendation: {r.iloc[0]['action']} ({r.iloc[0]['severity']} severity); {len(r)} in total.", "recs")
    except D.DataUnavailable:
        pass


# ------------------------------------------------------------------ portfolio
def kwh_sites(meter: str) -> Optional[set]:
    """None = every site is kWh; a set = only those sites are kWh (chilled/hot water); empty = native units."""
    if meter in ("electricity", "solar"):
        return None
    if meter not in ("chilledwater", "hotwater"):
        return set()
    try:
        from src.green_building.models.prediction.train_meters import kwh_sites as ks
        return ks(meter)
    except (OSError, ValueError, ImportError):
        return set()


def rank_usage(f: Facts, meter: str, year: Optional[int], n: int = 5) -> None:
    year = year or 2017
    lab = METER_LABEL[meter]
    ks = kwh_sites(meter)
    if ks is not None and not ks:
        f.missing.append(f"{cap(lab)} is stored in native units that can differ by site, so buildings are not ranked across sites.")
        return
    g = D.meter_totals(meter)
    g = g[g["year"] == year]
    b = D.buildings()
    if ks:
        g = g[g["building_id"].map(b["site_id"]).isin(ks)]
    if g.empty:
        f.missing.append(f"No {lab} readings for {year}.")
        return
    top = g.sort_values("total", ascending=False).head(n)
    scope = "" if ks is None else f" (only sites where {lab} is confirmed kWh: {', '.join(sorted(ks))})"
    f.add(f"Buildings with the highest total {lab} use in {year}{scope}, summed over days with readings "
          f"(days without readings are left out, not counted as zero):", "daily")
    for i, (_, r) in enumerate(top.iterrows(), 1):
        meta = b.loc[r["building_id"]] if r["building_id"] in b.index else {}
        use = meta.get("primaryspaceusage") if hasattr(meta, "get") else None
        f.add(f"{i}. {r['building_id']}" + (f" ({use})" if _ok(use) else "") + f": {num(r['total'], 0)} kWh over "
              f"{int(r['days'])} days with readings.", "daily")
        f.link(f"Open {r['building_id']}", "building", r["building_id"])
    f.add("This ranks total use, not use per m²; the Efficiency tab compares buildings with their peers.", "project")


def rank_efficiency(f: Facts, q: str, n: int = 5) -> None:
    e = D.efficiency()
    e = e[(e["meter_type"] == "electricity") & e["efficiency_band"].isin(["efficient", "typical", "inefficient"])]
    if "confidence_level" in e:
        e = e[e["confidence_level"] == "high"]
    worst = bool(re.search(r"\b(least|worst)\b", q.lower()))
    e = e.sort_values("efficiency_percentile", ascending=worst).head(n)
    f.add(f"Electricity, Model 1 ({'least' if worst else 'most'} efficient first; high-confidence bands only; percentile "
          f"within each building's peer group, 100 = least energy-intensive, based on 2016):", "m1")
    for i, (_, r) in enumerate(e.iterrows(), 1):
        f.add(f"{i}. {r['building_id']}: percentile {num(r['efficiency_percentile'], 1)}, band '{r['efficiency_band']}', "
              f"{num(r['intensity_per_sqm_yr'], 1)} kWh per m² per year (peer median {num(r['peer_median_intensity'], 1)}).", "m1")
        f.link(f"Open {r['building_id']}", "m1", r["building_id"])


def versions(f: Facts) -> None:
    v = D.versions()
    names = {"gba-efficiency": "Model 1 efficiency", "gba-prediction": "Model 2 prediction (electricity)",
             "gba-anomaly": "Model 3 anomaly (electricity)", "gba-performance": "Model 4 performance"}
    for k, label in names.items():
        if k not in v["production"]:
            continue
        recs = v["records"][k]
        others = ", ".join(f"{r['label']} {r['status'].replace('_', ' ')}" for r in recs if r["status"] != "production")
        prod = v["production"][k]
        f.add(f"{label} ({k}): {'version ' + prod + ' is in production' if prod else 'no version in production'}; "
              f"{len(recs)} version{'s' if len(recs) != 1 else ''} recorded" + (f" (others: {others})." if others else "."), "versions")
    rest = [k for k in v["collections"] if k not in names]
    if rest:
        live = [f"{k} {v['production'][k]}" for k in rest if v["production"].get(k)]
        f.add(f"Per-meter collections in production: {', '.join(live) if live else 'none'}; "
              f"{len(rest) - len(live)} other per-meter collections have no production version.", "versions")
    f.add("Production moves only when every quality gate passes and the candidate is not worse than the champion "
          "on the same rows.", "project")
    f.link("Open Phase 3 · Versioning", "mlops-versioning")


def about(f: Facts) -> None:
    b = D.buildings()
    f.add(f"Green Building Assistant: one MLOps platform for the Building Data Genome Project 2 (BDG2): "
          f"{len(b):,} buildings at {b['site_id'].nunique()} sites, hourly readings of 8 meters. {PERIOD}.", "project")
    f.add("Model 1 (efficiency) ranks each building's energy per m² against similar buildings (peer percentile and band).", "project")
    f.add("Model 2 (prediction) is an XGBoost forecaster of energy use 1 hour and 24 hours ahead.", "project")
    f.add("Model 3 (anomaly) is an IsolationForest on Model 2's forecast errors; it flags unusual episodes.", "project")
    f.add("Model 4 (performance) fits change-point weather models: baseload, heating and cooling response.", "project")
    try:
        r = D.recommendations()
        f.add(f"The recommendation engine combines M1–M4 into {len(r):,} recommendations for "
              f"{r['building_id'].nunique():,} buildings.", "recs")
    except D.DataUnavailable:
        f.add("The recommendation engine combines M1–M4 into ranked energy-saving actions per building.", "project")
    f.link("Open Phase 1 · pipeline", "pipe-acquisition")


def cap(s: str) -> str:
    return s[:1].upper() + s[1:] if s else s
