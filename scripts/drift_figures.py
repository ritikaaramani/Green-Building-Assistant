"""Slide figures for Phase 3 Part A (drift), rule A. Read-only: nothing is recomputed into the results.

    python scripts/drift_figures.py                      # -> reports/phase3/figures/*.png (both sets)
    python scripts/drift_figures.py --part electricity   # the electricity figures only
    python scripts/drift_figures.py --part all_meters    # *_all_meters.png, summary_grid.png, table_meter_scenario_results.png

Sources: data/monitoring/drift_results.json (weekly KS, alerts), reports/phase3/drift_summary.json (rule comparison,
false alarms), reports/phase3/building_thresholds.json, and the real + drifted readings / forecasts (DVC data), from
which the example buildings' weekly level, schedule and error are recomputed with monitoring.compute (the same code
the detectors use). Example buildings are picked by a stated rule (see each function) among those the detector caught.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
import matplotlib.dates

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.green_building.config import ROOT, load_config  # noqa: E402
from src.green_building.monitoring import compute as c  # noqa: E402
from src.green_building.monitoring import run as R  # noqa: E402

OUT = ROOT / "reports" / "phase3" / "figures"
METER = "electricity"
# reference palette (dataviz skill, light mode)
SURFACE, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#8a8984", "#e4e3df"
SERIES, SERIES2 = "#2a78d6", "#eb6834"
plt.rcParams.update({"figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
                     "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
                     "axes.spines.top": False, "axes.spines.right": False, "font.size": 11,
                     "axes.titlesize": 13, "axes.titleweight": "bold", "axes.titlelocation": "left",
                     "legend.frameon": False, "lines.linewidth": 2, "axes.axisbelow": True,
                     "axes.titlepad": 30})


def _results() -> dict:
    return json.loads((ROOT / "data" / "monitoring" / "drift_results.json").read_text(encoding="utf-8"))


def _summary() -> dict:
    return json.loads((ROOT / "reports" / "phase3" / "drift_summary.json").read_text(encoding="utf-8"))


def _windows(res: dict, scenario: str, meter: str = METER) -> list[dict]:
    return [w for w in res["scenarios"][scenario]["windows"] if w["meter"] == meter]


def _marks(ax, start: str, alert: str | None, ytext: float | None = None) -> None:
    """Drift start (solid) and first alert (dashed), both labelled."""
    top = ytext if ytext is not None else ax.get_ylim()[1]
    ax.axvline(pd.Timestamp(start), color=INK2, lw=1.2)
    ax.annotate("drift starts", (pd.Timestamp(start), top), xytext=(4, -4), textcoords="offset points",
                va="top", fontsize=10, color=INK2)
    if alert:
        ax.axvline(pd.Timestamp(alert), color=INK, lw=1.2, ls="--")
        ax.annotate("first alert", (pd.Timestamp(alert), top), xytext=(4, -20), textcoords="offset points",
                    va="top", fontsize=10, color=INK, fontweight="bold")


def _save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", OUT / name)


def _first_alert(windows: list[dict], start: str, pred) -> str | None:
    return next((w["week_start"] for w in sorted(windows, key=lambda w: w["week_start"]) if w["week_start"] >= start
                 and any(pred(a) and not a.get("also_in_none") for a in w["alerts"])), None)


# ------------------------------------------------------------------ heatwave: air-temperature KS
def heatwave(res: dict) -> None:
    sc, none = _windows(res, "heatwave"), {w["week_start"]: w for w in _windows(res, "none")}
    start = res["scenarios"]["heatwave"]["drift_start"]
    ks = lambda w: next(f for f in w["features"] if f["name"] == "airTemperature")  # noqa: E731
    x = [pd.Timestamp(w["week_start"]) for w in sc]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.plot(x, [ks(w)["ks_stat"] for w in sc], color=SERIES, label="with heatwave (+4 °C, 3 weeks)", marker="o", ms=4)
    ax.plot(x, [ks(none[w["week_start"]])["ks_stat"] for w in sc], color=INK2, ls="--", lw=1.4,
            label="real 2017 data (same line outside the heatwave)")
    thr = ks(sc[0])["ks_threshold"]
    ax.axhline(thr, color=INK2, lw=1, ls=":")
    ax.annotate(f"alert threshold {thr:.2f}", (x[-1], thr), xytext=(0, 4), textcoords="offset points", ha="right",
                fontsize=10, color=INK2)
    ax.set_ylim(0, max(0.35, thr * 1.3))
    _marks(ax, start, _first_alert(sc, start, lambda a: a["scope"] == "meter" and a.get("feature") == "airTemperature"))
    ax.set_title("Heatwave: air temperature vs the same weeks of 2016 (electricity sites)")
    ax.set_ylabel("KS statistic (0 = same as 2016)")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, fontsize=10)
    _save(fig, "scenario_heatwave_ks.png")


# ------------------------------------------------------------------ sensor fault: the building's readings
def sensor_fault(res: dict, md: c.MeterData, cfg: dict) -> None:
    man = R.manifest("sensor_fault")
    b = man["affected"][METER][0]   # set by the scenario (manifest), not picked here
    print("sensor_fault building", b, "check_data" if b in _check_data() else "not check_data")
    s = R.scenario_meter(md, "sensor_fault")
    i = md.buildings.index(b)
    a, z = md.t("2017-08-01"), md.t("2017-09-18")
    x = md.index[a:z]
    start = man["start"]
    alert = _first_alert(_windows(res, "sensor_fault"), start,
                         lambda al: al["scope"] == "building" and al.get("building_id") == b)
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.plot(x, md.y[a:z, i], color=MUTED, lw=1, label="real readings")
    ax.plot(x, s.y[a:z, i], color=SERIES, lw=1.2, label="with sensor fault (same as real outside the fault)")
    ax.axvspan(pd.Timestamp("2017-08-21"), pd.Timestamp("2017-09-04"), color=GRID, alpha=0.6, lw=0)
    ax.annotate("no data", (pd.Timestamp("2017-08-28"), np.nanmax(md.y[a:z, i]) * 0.5), ha="center", color=INK2)
    ax.set_ylim(bottom=0)
    ax.xaxis.set_major_locator(matplotlib.dates.WeekdayLocator(byweekday=0, interval=2))
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%d %b"))
    _marks(ax, start, alert)
    ax.set_title(f"Sensor fault: {b} (electricity) reads 0, then nothing")
    ax.set_ylabel("kWh per hour")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, fontsize=10)
    _save(fig, "scenario_sensor_fault_readings.png")
    del s


def _weekly(s: c.MeterData, h1: np.ndarray, i: int) -> pd.DataFrame:
    rows = []
    for w in c.weeks("test"):
        bw = c.building_week(s, w, h1)
        rows.append({"week": w, "level": bw["level"][i], "schedule": bw["schedule"][i], "error": bw["error"][i]})
    return pd.DataFrame(rows).set_index("week")


def _check_data() -> set[str]:
    """Buildings Model 1 bands "check_data" on any meter (intensity far above the peer median: more often a metering
    or floor-area error than a real difference). They are not used as example buildings."""
    e = pd.read_parquet(ROOT / "data" / "outputs" / "efficiency" / "efficiency.parquet", columns=["building_id", "efficiency_band"])
    return set(e.loc[e["efficiency_band"] == "check_data", "building_id"].astype(str))


def _bthr(rule: str, check: str, b: str, meter: str = METER) -> float:
    t = json.loads((ROOT / "reports" / "phase3" / "building_thresholds.json").read_text(encoding="utf-8"))
    v = t[rule][meter][check].get(b)
    return float("nan") if v is None else v


# ------------------------------------------------------------------ new equipment: level stays up, error recovers
def new_equipment(res: dict, md: c.MeterData) -> None:
    start = res["scenarios"]["new_equipment"]["drift_start"]
    wins = _windows(res, "new_equipment")
    caught = sorted({a["building_id"] for w in wins if w["week_start"] == start for a in w["alerts"]
                     if a["scope"] == "building" and a.get("check") == "level" and not a["also_in_none"]})
    s = R.scenario_meter(md, "new_equipment")
    h1 = c.h1_building_nmae(md)
    # rule: among buildings caught by the level check in week 0 whose error was normal before the drift (median weekly
    # error ratio over 2017 H2 before the start within 0.7-1.5), the one whose first-week error rose most over the real
    # data; buildings Model 1 bands "check_data" on any meter are excluded
    w0d, w0r = c.building_week(s, pd.Timestamp(start), h1), c.building_week(md, pd.Timestamp(start), h1)
    pre = np.nanmedian(np.stack([c.building_week(md, w, h1)["error"] for w in c.weeks("test") if w < pd.Timestamp(start)]), 0)
    bad = _check_data()
    idx = [md.buildings.index(b) for b in caught if b not in bad and 0.7 <= pre[md.buildings.index(b)] <= 1.5]
    i = max(idx, key=lambda k: np.nan_to_num(w0d["error"][k] - w0r["error"][k], nan=-1))
    b = md.buildings[i]
    d, r = _weekly(s, h1, i), _weekly(md, h1, i)
    thr = _bthr("A", "level", b)
    alert = _first_alert(wins, start, lambda a: a.get("building_id") == b and a.get("check") == "level")
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 6.4), sharex=True)
    ax1.plot(d.index, np.exp(d["level"]), color=SERIES, marker="o", ms=4, label="with +30 % new equipment")
    ax1.plot(r.index, np.exp(r["level"]), color=INK2, ls="--", lw=1.4, label="real data")
    ax1.axhline(np.exp(thr), color=INK2, lw=1, ls=":")
    ax1.annotate(f"alert above ×{np.exp(thr):.2f}", (d.index[0], np.exp(thr)), xytext=(0, 4), textcoords="offset points",
                 fontsize=10, color=INK2)
    ax1.set_ylabel("weekly use ÷ same\nweeks of 2016")
    ax1.set_title(f"New equipment: {b} keeps using more, Model 2's error recovers")
    ax1.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, fontsize=10)
    _marks(ax1, start, alert)
    ax2.plot(d.index, d["error"], color=SERIES2, marker="o", ms=4, label="with +30 % new equipment")
    ax2.plot(r.index, r["error"], color=INK2, ls="--", lw=1.4, label="real data")
    ax2.axhline(1, color=INK2, lw=1, ls=":")
    ax2.set_ylabel("Model 2 error ÷ the\nbuilding's 2017 H1 error")
    ax2.set_ylim(bottom=0)
    ax2.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, fontsize=10)
    _marks(ax2, start, None)
    _save(fig, "scenario_new_equipment_level_vs_error.png")
    print("new_equipment example", b, "of", len(idx), "eligible;", len(caught), "caught in week 0,",
          sum(x in bad for x in caught), "of them check_data")
    del s


# ------------------------------------------------------------------ schedule change: weekend/weekday ratio
def schedule_change(res: dict, md: c.MeterData) -> None:
    start = res["scenarios"]["schedule_change"]["drift_start"]
    wins = _windows(res, "schedule_change")
    first = {}
    for w in sorted(wins, key=lambda w: w["week_start"]):
        for a in w["alerts"]:
            if a["scope"] == "building" and a.get("check") == "schedule" and not a["also_in_none"]:
                first.setdefault(a["building_id"], (w["week_start"], a["value"]))
    # rule: among buildings caught in week 0, the one with the median change (a typical catch, not the largest);
    # buildings Model 1 bands "check_data" on any meter are excluded
    bad = _check_data()
    week0 = sorted((v[1], b) for b, v in first.items() if v[0] == start and b not in bad)
    b = week0[len(week0) // 2][1]
    i = md.buildings.index(b)
    s = R.scenario_meter(md, "schedule_change")
    ratio = lambda m: [c._level_and_schedule(m, m.t(w), m.t(w) + 168)[1][i] for w in c.weeks("test")]  # noqa: E731
    x = c.weeks("test")
    ra, rb = zip(*[c.reference_span(md, w, "seasonal") for w in x])
    ref = [c._level_and_schedule(md, a, z)[1][i] for a, z in zip(ra, rb)]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.plot(x, ref, color=MUTED, ls=":", lw=1.5, label="same weeks of 2016")
    ax.plot(x, ratio(s), color=SERIES, marker="o", ms=4, label="with weekday schedule at weekends")
    ax.plot(x, ratio(md), color=INK2, ls="--", lw=1.4, label="real 2017 data")
    ax.set_ylim(0, 1.15)
    _marks(ax, start, first[b][0])
    ax.set_title(f"Schedule change: {b} (electricity) runs its weekends like weekdays")
    ax.set_ylabel("weekend ÷ weekday use")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, fontsize=10)
    _save(fig, "scenario_schedule_change_ratio.png")
    print("schedule example", b, "median of", len(week0), "caught in week 0 without check_data;", len(first), "caught overall")
    del s


# ------------------------------------------------------------------ table: scenario -> detector -> caught/delay -> H2 FA
ROWS = [  # (scenario, detector key, label, scope)
    ("heatwave", "ks", "Data drift: KS on inputs", "meter"),
    ("heatwave", "building_error", "Per-building error", "building"),
    ("sensor_fault", "ks", "Pooled: KS, prediction, error", "meter"),
    ("sensor_fault", "data_quality", "Per-building data quality", "building"),
    ("new_equipment", "ks", "Data drift: KS on inputs", "meter"),
    ("new_equipment", "prediction_psi", "Prediction drift: PSI", "meter"),
    ("new_equipment", "error_ratio", "Performance: error ratio", "meter"),
    ("new_equipment", "building_level", "Per-building level", "building"),
    ("schedule_change", "building_schedule", "Per-building schedule", "building"),
    ("schedule_change", "portfolio", "Portfolio (experimental)", "meter"),
]
SC_LABEL = {"heatwave": "Heatwave", "sensor_fault": "Sensor fault", "new_equipment": "New equipment",
            "schedule_change": "Schedule change"}


def table(summ: dict) -> None:
    comp = summ["rule_comparison"]["A"]
    bc = summ["building_catches"]["A"]
    meters = list(comp)
    h2 = {m: comp[m]["false_alarms"]["H2_headline"] for m in meters}
    cells = []
    for s, d, label, scope in ROWS:
        dets = ["ks", "prediction_psi", "error_ratio"] if (s == "sensor_fault" and d == "ks") else [d]
        hits = {m: min([comp[m]["scenarios"][s]["delay_by_detector"][k] for k in dets
                        if comp[m]["scenarios"][s]["delay_by_detector"][k] is not None], default=None) for m in meters}
        changed = [m for m in meters if s in ("heatwave",) or m in bc.get(s, {})]
        got = {m: v for m, v in hits.items() if v is not None and m in changed}
        caught = f"{len(got)} of {len(changed)} meters"
        if scope == "building" and s != "heatwave":
            row = bc[s][METER] if METER in bc[s] else None
            if row:
                caught += f" (electricity: {row[d]['affected_caught']} of {row['affected']} buildings)"
        delay = "—" if not got else (f"{min(got.values())}–{max(got.values())} d" if len(set(got.values())) > 1
                                     else f"{min(got.values())} d")
        if scope == "meter":
            fa_w = sum(sum(h2[m][f"{k}_weeks"] for k in dets) for m in meters)
            n = 26 * len(meters) * len(dets)
            fa = f"{fa_w / n:.1%} of meter-weeks"
        else:
            bw = sum(h2[m][f"{d}_building_weeks"] for m in meters)
            obs = sum(h2[m]["building_weeks_observed"] for m in meters)
            fa = f"{bw / obs:.1%} of building-weeks"
        cells.append([SC_LABEL[s], label, caught, delay, fa])
    cols = ["Scenario", "Detector", "Caught", "Delay", "False alarms on real 2017 H2"]
    fig, ax = plt.subplots(figsize=(15, 0.42 * (len(cells) + 1)))
    ax.axis("off")
    tb = ax.table(cellText=cells, colLabels=cols, loc="center", cellLoc="left", colLoc="left",
                  colWidths=[0.13, 0.22, 0.34, 0.09, 0.22])
    tb.auto_set_font_size(False)
    tb.set_fontsize(10.5)
    tb.scale(1, 1.55)
    prev = None
    for (r, k), cell in tb.get_celld().items():
        cell.set_edgecolor(GRID)
        cell.set_linewidth(0.6)
        cell.set_facecolor(SURFACE)
        if r == 0:
            cell.set_text_props(fontweight="bold", color=INK)
        else:
            cell.set_text_props(color=INK if k else INK2)
    for r, row in enumerate(cells, start=1):   # show the scenario only on its first row
        if row[0] == prev:
            tb[r, 0].get_text().set_text("")
        prev = row[0]
    ax.set_title("Which detector catches which drift (rule A; meters where the scenario changed something; "
                 "delays move in whole weeks)", pad=2)
    _save(fig, "table_scenario_detectors.png")


# ------------------------------------------------------------------ rule A vs B
def rules(summ: dict) -> None:
    comp = summ["rule_comparison"]
    pooled, ports = ["ks", "prediction_psi", "error_ratio"], ["portfolio"]
    det, fa_p, fa_port = {}, {}, {}
    for r in ("A", "B"):
        det[r] = sum(any(comp[r][m]["scenarios"][s]["delay_by_detector"][d] is not None for d in pooled + ports)
                     for m in comp[r] for s in R.SCENARIOS)
        fa_p[r] = sum(comp[r][m]["false_alarms"]["H2_headline"][f"{d}_weeks"] for m in comp[r] for d in pooled)
        fa_port[r] = sum(comp[r][m]["false_alarms"]["H2_headline"]["portfolio_weeks"] for m in comp[r])
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    panels = [("Drifts detected at meter level", "scenario × meter pairs (of 32)", det),
              ("False alarms on real 2017 H2", "pooled-detector meter-weeks (of 624)", fa_p)]
    for ax, (title, ylab, v) in zip(axes, panels):
        bars = ax.bar(["Rule A\nlargest week + 5 %", "Rule B\n2nd-largest + 5 %"], [v["A"], v["B"]],
                      color=[SERIES, SERIES2], width=0.55)
        for bar, val in zip(bars, [v["A"], v["B"]]):
            ax.annotate(str(val), (bar.get_x() + bar.get_width() / 2, val), xytext=(0, 3), textcoords="offset points",
                        ha="center", fontweight="bold")
        ax.set_title(title, fontsize=12)
        ax.set_ylabel(ylab)
        ax.set_ylim(0, max(v.values()) * 1.2)
        ax.grid(axis="x", visible=False)
    fig.suptitle("Rule B: 2 more detections, twice the false alarms (rule A kept)", x=0.02, ha="left",
                 fontweight="bold", fontsize=13)
    fig.text(0.02, -0.03, f"Portfolio alerts (experimental) on real H2: rule A {fa_port['A']}, rule B {fa_port['B']} "
             "of 208 meter-weeks.", fontsize=10, color=INK2)
    fig.tight_layout()
    _save(fig, "rule_a_vs_b.png")


# ================================================================== all 8 meters (small multiples, grid, table)
METERS = ["electricity", "chilledwater", "steam", "hotwater", "gas", "water", "irrigation", "solar"]
NON_PORTFOLIO = ["ks", "prediction_psi", "error_ratio", "site_weather", "data_quality", "dead_meter", "building_level",
                 "building_schedule", "building_error"]
DET_LABEL = {"ks": "KS on inputs", "prediction_psi": "prediction PSI", "error_ratio": "error ratio",
             "site_weather": "site weather", "data_quality": "data quality", "dead_meter": "dead meter",
             "building_level": "building level", "building_schedule": "building schedule", "building_error": "building error"}
PICKS: dict = {}   # scenario -> meter -> (building, how it was picked); printed at the end


def meter_status(summ: dict, scenario: str, meter: str) -> dict:
    """Meter-level result of a scenario without the experimental portfolio alert: tested?, first delay (days) and the
    detectors that fired first. Delays come from drift_summary.json (first attributable alert per detector)."""
    if not R.manifest(scenario)["affected"].get(meter):
        return {"tested": False, "delay": None, "first": [], "hits": {}}
    d = summ["rule_comparison"][summ["rule"]][meter]["scenarios"][scenario]["delay_by_detector"]
    hits = {k: d[k] for k in NON_PORTFOLIO if d.get(k) is not None}
    best = min(hits.values()) if hits else None
    return {"tested": True, "delay": best, "first": [k for k, v in hits.items() if v == best], "hits": hits}


def _speed(st: dict) -> str:
    if not st["tested"]:
        return "not tested"
    if st["delay"] is None:
        return "never"
    return "same week" if st["delay"] == 0 else ("1–2 weeks" if st["delay"] <= 14 else "later")


def _status_line(st: dict) -> str:
    if not st["tested"]:
        return "not tested"
    if st["delay"] is None:
        return "not caught"
    when = "same week" if st["delay"] == 0 else f"after {st['delay']} d"
    return f"caught {when} by {' + '.join(DET_LABEL[k] for k in st['first'])}"


def _panel_head(ax, meter: str, st: dict, building: str | None = None, note: str | None = None) -> None:
    ax.set_title(meter + (f" · {building}" if building else ""), fontsize=11, pad=30)
    miss = not st["tested"] or st["delay"] is None
    t = ax.text(0, 1.015, "meter: " + _status_line(st) + (f"\n{note}" if note else ""), transform=ax.transAxes,
                fontsize=8.5, color=SERIES2 if miss else INK2, va="bottom", fontweight="bold" if miss else "normal",
                linespacing=1.3)
    t.set_in_layout(False)


def _not_tested(ax, meter: str) -> None:
    ax.set_title(meter, fontsize=11, pad=30)
    ax.text(0.5, 0.5, "not tested\n(scenario not injected on this meter)", transform=ax.transAxes, ha="center",
            va="center", color=INK2, fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)


def _vlines(ax, start: str, alert: str | None) -> None:
    ax.axvline(pd.Timestamp(start), color=INK2, lw=1.2)
    if alert:
        ax.axvline(pd.Timestamp(alert), color=INK, lw=1.2, ls="--")


def _small_dates(ax, interval: int = 4) -> None:
    if interval == 6:   # 2017 H2 panels: the same ticks everywhere
        ax.set_xticks(pd.to_datetime(["2017-07-24", "2017-09-04", "2017-10-16", "2017-11-27"]))
    else:
        ax.xaxis.set_major_locator(matplotlib.dates.WeekdayLocator(byweekday=0, interval=interval))
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%d %b"))
    ax.tick_params(labelsize=8.5)


def _grid_fig(nrows: int = 2, ncols: int = 4, h: float = 7.6):
    return plt.subplots(nrows, ncols, figsize=(19, h), squeeze=False)


def _fig_legend(fig, handles: list, title: str, note: str) -> None:
    from matplotlib.lines import Line2D
    handles = handles + [Line2D([], [], color=INK2, lw=1.2, label="drift starts"),
                         Line2D([], [], color=INK, lw=1.2, ls="--", label="first alert (signal shown)")]
    fig.suptitle(title, x=0.01, ha="left", fontweight="bold", fontsize=14, y=1.0)
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.01, 0.975), ncol=len(handles), fontsize=10)
    fig.text(0.01, -0.01, note, fontsize=9.5, color=INK2, va="top")
    fig.tight_layout(rect=(0, 0, 1, 0.93))


def _first_building_alerts(wins: list[dict], aff: set, lo: str, hi: str, check: str | None) -> dict:
    """building -> (first week, value) of its first attributable building-scope alert (of `check`, or any) in [lo, hi)."""
    first: dict = {}
    for w in sorted(wins, key=lambda w: w["week_start"]):
        if not lo <= w["week_start"] < hi:
            continue
        for a in w["alerts"]:
            if (a["scope"] == "building" and not a["also_in_none"] and a["building_id"] in aff
                    and (check is None or a.get("check") == check)):
                first.setdefault(a["building_id"], (w["week_start"], a.get("value")))
    return first


def _weekly_all(md: c.MeterData, h1: np.ndarray) -> dict:
    return {w: c.building_week(md, w, h1) for w in c.weeks("test")}


def _median_affected(cands: list[str], md: c.MeterData, wk_s: dict, key: str, start: str) -> str | None:
    """The candidate with the median drift-period value of `key` (level or schedule) on the drifted data."""
    ws = [w for w in wk_s if w >= pd.Timestamp(start)]
    vals = []
    for b in cands:
        i = md.buildings.index(b)
        v = np.array([wk_s[w][key][i] for w in ws], dtype=float)
        if np.isfinite(v).any():
            vals.append((float(np.nanmedian(v)), b))
    vals.sort()
    return vals[len(vals) // 2][1] if vals else None


# ------------------------------------------------------------------ heatwave, all meters
def heatwave_all(res: dict, summ: dict) -> None:
    from matplotlib.lines import Line2D
    start = res["scenarios"]["heatwave"]["drift_start"]
    fig, axes = _grid_fig()
    ks = lambda w: next(f for f in w["features"] if f["name"] == "airTemperature")  # noqa: E731

    def pooled(w):   # pooled air-temperature KS / its threshold (None when the meter has no threshold)
        f = ks(w)
        return f["ks_stat"] / f["ks_threshold"] if f.get("ks_threshold") else np.nan

    def site(w):     # strongest site of the meter: KS / that site's threshold
        x = (w.get("site_weather") or {}).get("airTemperature") or {}
        return x.get("ks_over_threshold", np.nan)
    for ax, m in zip(axes.flat, METERS):
        sc, none = _windows(res, "heatwave", m), {w["week_start"]: w for w in _windows(res, "none", m)}
        x = [pd.Timestamp(w["week_start"]) for w in sc]
        vp, vs = [pooled(w) for w in sc], [site(w) for w in sc]
        ax.plot(x, [site(none[w["week_start"]]) for w in sc], color=INK2, ls="--", lw=1.2)
        ax.plot(x, vp, color=SERIES, marker="o", ms=3, lw=1.8)
        ax.plot(x, vs, color=SERIES2, marker="s", ms=3, lw=1.8)
        ax.axhline(1, color=INK2, lw=1, ls=":")
        ax.annotate("threshold", (x[-1], 1), xytext=(0, 3), textcoords="offset points", ha="right", fontsize=8.5, color=INK2)
        ax.set_ylim(0, max(1.4, np.nanmax(np.array(vp + vs, dtype=float)) * 1.12))
        _vlines(ax, start, _first_alert(sc, start, lambda a: a.get("feature") == "airTemperature" and a["scope"] in ("meter", "site")))
        _panel_head(ax, m, meter_status(summ, "heatwave", m))
        _small_dates(ax, 6)
    for ax in axes[:, 0]:
        ax.set_ylabel("KS ÷ threshold\n(above 1 = alert)")
    _fig_legend(fig, [Line2D([], [], color=SERIES, marker="o", ms=3, label="pooled over the meter's sites (heatwave)"),
                      Line2D([], [], color=SERIES2, marker="s", ms=3, label="strongest single site (heatwave)"),
                      Line2D([], [], color=INK2, ls="--", lw=1.2, label="strongest single site, real 2017 data")],
                "Heatwave, all meters: air temperature vs the same weeks of 2016, pooled per meter and per site",
                "KS divided by its rule-A threshold (pooled: the meter's; site: that site's), so 1 is the alert line on "
                "every panel. A site alert applies to every meter with a building at that site. Status line = the meter's "
                "first attributable alert from any detector except the experimental portfolio alert.")
    _save(fig, "scenario_heatwave_all_meters.png")


# ------------------------------------------------------------------ per-building scenarios, all meters
def building_scenarios_all(res: dict, summ: dict, cfg: dict) -> None:
    from matplotlib.lines import Line2D
    bad = _check_data()
    fig_sf, ax_sf = _grid_fig()
    fig_ne, ax_ne = _grid_fig(4, 4, 13.5)
    fig_sc, ax_sc = _grid_fig()
    for j, m in enumerate(METERS):
        r, col = divmod(j, 4)
        a_sf, a_sc = ax_sf[r, col], ax_sc[r, col]
        a_lv, a_er = ax_ne[2 * r, col], ax_ne[2 * r + 1, col]
        tested = {s: bool(R.manifest(s)["affected"].get(m)) for s in ("sensor_fault", "new_equipment", "schedule_change")}
        if not tested["sensor_fault"]:
            _not_tested(a_sf, m)
        if not tested["new_equipment"]:
            _not_tested(a_lv, m)
            a_er.axis("off")
        if not tested["schedule_change"]:
            _not_tested(a_sc, m)
        if not any(tested.values()):
            continue
        md = c.load_meter(m, cfg)
        h1 = c.h1_building_nmae(md)
        wk_r = _weekly_all(md, h1)
        if tested["sensor_fault"]:
            _sf_panel(a_sf, res, summ, md, m)
        if tested["new_equipment"]:
            _ne_panel(a_lv, a_er, res, summ, md, m, h1, wk_r, bad)
        if tested["schedule_change"]:
            _sc_panel(a_sc, res, summ, md, m, h1, wk_r, bad)
        del md, wk_r
        print("done", m)
    for ax in ax_sf[:, 0]:
        ax.set_ylabel("reading per hour\n(meter's own unit)")
    _fig_legend(fig_sf, [Line2D([], [], color=MUTED, lw=1, label="real readings"),
                         Line2D([], [], color=SERIES, lw=1.2, label="with sensor fault")],
                "Sensor fault, all meters: one building per meter reads 0 for a week, then nothing for two weeks",
                "Buildings set by the scenario's fixed seed (20170702), not picked here. Grey band = no data. Water, "
                "irrigation and solar had no fault injected. First alert = the building's first attributable "
                "per-building alert.")
    _save(fig_sf, "scenario_sensor_fault_all_meters.png")
    for r in range(2):
        ax_ne[2 * r, 0].set_ylabel("weekly use ÷ same\nweeks of 2016")
        ax_ne[2 * r + 1, 0].set_ylabel("Model 2 error ÷\nown 2017 H1 error")
    _fig_legend(fig_ne, [Line2D([], [], color=SERIES, marker="o", ms=3, label="level, with +30 % new equipment"),
                         Line2D([], [], color=SERIES2, marker="o", ms=3, label="error, with +30 % new equipment"),
                         Line2D([], [], color=INK2, ls="--", lw=1.2, label="real data"),
                         Line2D([], [], color=INK2, ls=":", lw=1, label="level threshold / error 1.0")],
                "New equipment, all meters: one affected building's weekly level (top) and Model 2's error (bottom)",
                "Example: caught by the level check in week 0 with normal pre-drift error (0.7–1.5), largest first-week "
                "error rise; Model 1 'check data' buildings skipped; fallbacks named in the panel's status line. "
                "Solar: no consumption series changed.")
    _save(fig_ne, "scenario_new_equipment_all_meters.png")
    for ax in ax_sc[:, 0]:
        ax.set_ylabel("weekend ÷ weekday use")
    _fig_legend(fig_sc, [Line2D([], [], color=MUTED, ls=":", lw=1.5, label="same weeks of 2016"),
                         Line2D([], [], color=SERIES, marker="o", ms=3, label="with weekday schedule at weekends"),
                         Line2D([], [], color=INK2, ls="--", lw=1.2, label="real 2017 data")],
                "Schedule change, all meters: one affected building's weekend/weekday ratio",
                "Example: median change among buildings caught by the schedule check in week 0; Model 1 'check data' "
                "buildings skipped; fallbacks named in the panel's status line. Solar: not injected.")
    _save(fig_sc, "scenario_schedule_change_all_meters.png")


def _sf_panel(ax, res: dict, summ: dict, md: c.MeterData, m: str) -> None:
    man = R.manifest("sensor_fault")
    b = man["affected"][m][0]   # set by the scenario (manifest), not picked here
    PICKS.setdefault("sensor_fault", {})[m] = (b, "set by the scenario seed" + (", check_data" if b in _check_data() else ""))
    s = R.scenario_meter(md, "sensor_fault")
    i = md.buildings.index(b)
    a, z = md.t("2017-08-01"), md.t("2017-09-18")
    x = md.index[a:z]
    alert = _first_alert(_windows(res, "sensor_fault", m), man["start"],
                         lambda al: al["scope"] == "building" and al.get("building_id") == b)
    ax.plot(x, md.y[a:z, i], color=MUTED, lw=0.9)
    ax.plot(x, s.y[a:z, i], color=SERIES, lw=1.0)
    ax.axvspan(pd.Timestamp(man["zero_end"]), pd.Timestamp(man["end"]), color=GRID, alpha=0.6, lw=0)
    ax.set_ylim(bottom=0)
    _small_dates(ax, 2)
    _vlines(ax, man["start"], alert)
    pre = md.y[a:md.t(man["start"]), i]   # plotted weeks before the fault (real = drifted there)
    zero = float(np.mean(pre[np.isfinite(pre)] == 0))
    note = f"real readings already 0 in {zero:.0%} of hours before the fault: only the missing weeks show" if zero > 0.5 else None
    _panel_head(ax, m, meter_status(summ, "sensor_fault", m), b, note)
    PICKS["sensor_fault"][m] = (b, PICKS["sensor_fault"][m][1] + f"; real readings 0 in {zero:.0%} of hours 1-13 Aug 2017")
    if alert is None:
        ax.text(0.98, 0.95, "building not caught", transform=ax.transAxes, ha="right", va="top", fontsize=9, color=SERIES2)
    del s


def _ne_panel(a_lv, a_er, res, summ, md, m, h1, wk_r, bad) -> None:
    name = "new_equipment"
    man = R.manifest(name)
    start, ts = man["start"], pd.Timestamp(man["start"])
    aff = set(man["affected"][m]) & set(md.buildings)
    s = R.scenario_meter(md, name)
    wk_s = _weekly_all(s, h1)
    first = _first_building_alerts(_windows(res, name, m), aff - bad, start, "2018-01-01", "level")
    pre = np.nanmedian(np.stack([wk_r[w]["error"] for w in wk_r if w < ts]), 0)
    week0 = sorted(b for b, (w, _) in first.items() if w == start)
    pool, how = (week0, None) if week0 else (sorted(first), "example: no eligible building caught in week 0")
    if pool:
        ii = [md.buildings.index(b) for b in pool]
        good = [k for k in ii if 0.7 <= pre[k] <= 1.5]
        if not good:
            good, how = ii, (how + "; " if how else "") + "no normal pre-drift error"
        i = max(good, key=lambda k: np.nan_to_num(wk_s[ts]["error"][k] - wk_r[ts]["error"][k], nan=-1))
        b = md.buildings[i]
        log = f"{'caught in week 0' if week0 else 'caught later'}, {len(good)} eligible" + (f" ({how})" if how else "")
    else:
        monitored = [x for x in sorted(aff - bad) if np.isfinite(_bthr("A", "level", x, m))]
        b = _median_affected(monitored, md, wk_s, "level", start)
        how = "example: median affected, none caught by level"
        log = f"no affected building caught by the level check; median of {len(monitored)} monitored affected"
        i = md.buildings.index(b)
    PICKS.setdefault(name, {})[m] = (b, log)
    x = list(wk_s)
    a_lv.plot(x, [np.exp(wk_s[w]["level"][i]) for w in x], color=SERIES, marker="o", ms=3, lw=1.8)
    a_lv.plot(x, [np.exp(wk_r[w]["level"][i]) for w in x], color=INK2, ls="--", lw=1.2)
    thr = _bthr("A", "level", b, m)
    if np.isfinite(thr):
        a_lv.axhline(np.exp(thr), color=INK2, lw=1, ls=":")
        a_lv.annotate(f"alert above ×{np.exp(thr):.2f}", (x[0], np.exp(thr)), xytext=(0, 3), textcoords="offset points",
                      fontsize=8.5, color=INK2)
    _vlines(a_lv, start, first.get(b, (None,))[0])
    _panel_head(a_lv, m, meter_status(summ, name, m), b, how)
    if b not in first:
        a_lv.text(0.98, 0.04, "building not caught", transform=a_lv.transAxes, ha="right", fontsize=9, color=SERIES2,
                  bbox={"facecolor": SURFACE, "edgecolor": "none", "pad": 1})
    a_er.plot(x, [wk_s[w]["error"][i] for w in x], color=SERIES2, marker="o", ms=3, lw=1.8)
    a_er.plot(x, [wk_r[w]["error"][i] for w in x], color=INK2, ls="--", lw=1.2)
    a_er.axhline(1, color=INK2, lw=1, ls=":")
    a_er.set_ylim(bottom=0)
    _vlines(a_er, start, None)
    for ax in (a_lv, a_er):
        _small_dates(ax, 6)
    del s


def _sc_panel(ax, res, summ, md, m, h1, wk_r, bad) -> None:
    name = "schedule_change"
    man = R.manifest(name)
    start = man["start"]
    aff = set(man["affected"][m]) & set(md.buildings)
    first = _first_building_alerts(_windows(res, name, m), aff - bad, start, "2018-01-01", "schedule")
    week0 = sorted((v[1], b) for b, v in first.items() if v[0] == start)
    s = R.scenario_meter(md, name)
    how = None
    if week0:
        b, log = week0[len(week0) // 2][1], f"median of {len(week0)} caught in week 0"
    elif first:
        later = sorted((v[1], b) for b, v in first.items())
        b, how, log = (later[len(later) // 2][1], "example: no eligible building caught in week 0",
                       f"none in week 0; median of {len(later)} caught later")
    else:
        wk_s = _weekly_all(s, h1)
        monitored = [x for x in sorted(aff - bad) if np.isfinite(_bthr("A", "schedule", x, m))]
        b = _median_affected(monitored, md, wk_s, "schedule", start)
        how = "example: median affected, none caught by schedule"
        log = f"no affected building caught by the schedule check; median of {len(monitored)} monitored affected"
    PICKS.setdefault(name, {})[m] = (b, log)
    i = md.buildings.index(b)
    x = c.weeks("test")
    ratio = lambda d: [c._level_and_schedule(d, d.t(w), d.t(w) + 168)[1][i] for w in x]  # noqa: E731
    ra, rb = zip(*[c.reference_span(md, w, "seasonal") for w in x])
    ref = [c._level_and_schedule(md, a, z)[1][i] for a, z in zip(ra, rb)]
    vs, vr = ratio(s), ratio(md)
    ax.plot(x, ref, color=MUTED, ls=":", lw=1.5)
    ax.plot(x, vs, color=SERIES, marker="o", ms=3, lw=1.8)
    ax.plot(x, vr, color=INK2, ls="--", lw=1.2)
    allv = np.array([*ref, *vs, *vr], dtype=float)
    top = np.nanmax(allv) if np.isfinite(allv).any() else 1.0
    if top > 3:   # one extreme week (e.g. near-zero weekday use) would flatten the rest
        ax.set_ylim(0, 3)
        ax.text(0.02, 0.95, f"axis cut at 3 (max {top:.0f})", transform=ax.transAxes, fontsize=8.5, color=INK2, va="top")
    else:
        ax.set_ylim(0, max(1.15, top * 1.1))
    _vlines(ax, start, first.get(b, (None,))[0])
    _panel_head(ax, m, meter_status(summ, name, m), b, how)
    if b not in first:
        ax.text(0.98, 0.04, "building not caught", transform=ax.transAxes, ha="right", fontsize=9, color=SERIES2,
                bbox={"facecolor": SURFACE, "edgecolor": "none", "pad": 1})
    _small_dates(ax, 6)
    del s


# ------------------------------------------------------------------ summary grid: meters x scenarios
SPEED_COLOR = {"same week": ("#1c5cab", "#ffffff"), "1–2 weeks": ("#5b9be0", INK), "later": ("#c4dbf3", INK),
               "never": ("#f6c9a8", INK), "not tested": ("#efeeeb", INK2)}


def summary_grid(summ: dict) -> None:
    from matplotlib.patches import Patch, Rectangle
    fig, ax = plt.subplots(figsize=(13, 7.4))
    gap = 0.03
    for r, m in enumerate(METERS):
        for k, s in enumerate(R.SCENARIOS):
            st = meter_status(summ, s, m)
            sp = _speed(st)
            fc, tc = SPEED_COLOR[sp]
            ax.add_patch(Rectangle((k + gap, r + gap), 1 - 2 * gap, 1 - 2 * gap, facecolor=fc, edgecolor=GRID if
                                   sp == "not tested" else fc, hatch="//" if sp == "not tested" else None, lw=0.5))
            if st["tested"] and st["delay"] is not None:
                dets = [DET_LABEL[d] for d in st["first"]]
                det = ", ".join(dets[:2]) + (f" +{len(dets) - 2}" if len(dets) > 2 else "")
                txt = f"{'week 0' if st['delay'] == 0 else str(st['delay']) + ' days'}\n{det}"
            else:
                txt = sp
            ax.text(k + 0.5, r + 0.5, txt, ha="center", va="center", fontsize=9.5, color=tc,
                    fontweight="bold" if sp in ("same week", "never") else "normal",
                    bbox={"facecolor": SURFACE, "edgecolor": "none", "pad": 2} if sp == "not tested" else None)
    ax.set_xlim(0, len(R.SCENARIOS))
    ax.set_ylim(len(METERS), 0)
    ax.set_xticks(np.arange(len(R.SCENARIOS)) + 0.5, [SC_LABEL[s] for s in R.SCENARIOS], fontsize=11)
    ax.set_yticks(np.arange(len(METERS)) + 0.5, METERS, fontsize=11)
    ax.xaxis.tick_top()
    ax.tick_params(length=0)
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title("How fast each drift was caught, per meter (rule A; portfolio alert excluded)", pad=34)
    ax.legend(handles=[Patch(facecolor=v[0], edgecolor=GRID, label=k, hatch="//" if k == "not tested" else None)
                       for k, v in SPEED_COLOR.items()],
              loc="upper left", bbox_to_anchor=(0, -0.01), ncol=5, fontsize=10)
    fig.text(0.01, 0.0, "Cell = first attributable alert after the drift starts (alerts move in whole weeks) and the "
             "detector(s) that raised it first. Sensor fault was injected on 5 meters; new equipment and schedule "
             "change have no solar series.", fontsize=9, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    _save(fig, "summary_grid.png")


# ------------------------------------------------------------------ results table: meter x scenario
def _h2_false_alarms(res: dict, m: str) -> tuple[int, int, int, float, float]:
    """Real 2017 H2: weeks with any pooled meter-level alert and weeks with any site-weather alert, of all weeks;
    share of observed building-weeks with any learned per-building alert (data quality runs, level, schedule, own
    error; one count per building and week) and with a dead-meter flag (fixed rule, a real broken meter)."""
    ws = [w for w in _windows(res, "none", m) if w["week_start"] >= "2017-07-01"]
    pooled = sum(any(a["scope"] == "meter" for a in w["alerts"]) for w in ws)
    site = sum(any(a["scope"] == "site" for a in w["alerts"]) for w in ws)
    bw = sum(len({a["building_id"] for a in w["alerts"] if a["scope"] == "building" and a.get("check") != "dead_meter"})
             for w in ws)
    dead = sum(len({a["building_id"] for a in w["alerts"] if a.get("check") == "dead_meter"}) for w in ws)
    obs = sum(w["buildings_observed"] for w in ws)
    return pooled, site, len(ws), bw / obs if obs else float("nan"), dead / obs if obs else float("nan")


def table_all(res: dict, summ: dict) -> None:
    bc = summ["building_catches"][summ["rule"]]
    cells, speeds = [], []
    for m in METERS:
        p, si, n, share, dead = _h2_false_alarms(res, m)
        fa = [f"{p} of {n} weeks", f"{si} of {n} weeks", f"{share:.1%}", f"{dead:.1%}"]
        for s in R.SCENARIOS:
            st = meter_status(summ, s, m)
            sp = _speed(st)
            speeds.append(sp)
            if not st["tested"]:
                cells.append([m, SC_LABEL[s], "—", "not tested", "—", "—", *fa])
                continue
            row = bc[s][m]
            first = "not caught" if st["delay"] is None else f"{st['delay']} d ({sp})"
            dets = ", ".join(f"{DET_LABEL[k]} {v} d" for k, v in sorted(st["hits"].items(), key=lambda kv: kv[1])) or "—"
            cells.append([m, SC_LABEL[s], f"{row['affected']}", first, dets,
                          f"{row['any_building_check']['affected_caught']} of {row['affected']}", *fa])
    cols = ["Meter", "Scenario", "Affected\nbuildings", "First alert", "Detectors that fired (first alert, days)",
            "Caught by a\nper-building check", "H2 real alerts:\npooled", "H2 real alerts:\nsite weather",
            "H2 real alerts:\nper-building", "H2 dead\nmeters"]
    fig, ax = plt.subplots(figsize=(24, 0.3 * (len(cells) + 3)))
    ax.axis("off")
    tb = ax.table(cellText=cells, colLabels=cols, cellLoc="left", colLoc="left", bbox=[0, 0, 1, 1],
                  colWidths=[0.065, 0.08, 0.055, 0.085, 0.335, 0.085, 0.075, 0.08, 0.08, 0.06])
    tb.auto_set_font_size(False)
    tb.set_fontsize(9.5)
    for (r, k), cell in tb.get_celld().items():
        cell.set_edgecolor(GRID)
        cell.set_linewidth(0.6)
        cell.set_facecolor(SURFACE)
        cell.set_text_props(color=INK, fontweight="bold" if r == 0 else "normal")
        if r == 0:
            cell.set_height(cell.get_height() * 2.2)   # two-line headers; bbox mode rescales the rest
        if k == 3 and r:
            fc, tc = SPEED_COLOR[speeds[r - 1]]
            cell.set_facecolor(fc)
            cell.set_text_props(color=tc)
    for r in range(1, len(cells) + 1):   # meter name and its false-alarm rate only on the meter's first row
        if (r - 1) % len(R.SCENARIOS):
            tb[r, 0].get_text().set_text("")
            for k in range(6, 10):
                tb[r, k].get_text().set_text("")
    ax.set_title("Drift results per meter and scenario (rule A; portfolio alert excluded; delays in days after the "
                 "drift starts, whole weeks)", pad=8)
    ax.text(0, -0.01, "H2 real alerts = alerts on the real (undrifted) 2017 H2 data: weeks with any KS / prediction PSI "
            "/ error-ratio alert, weeks with any site-weather alert at the meter's sites, and the share of observed\n"
            "building-weeks with any learned per-building alert (data-quality runs, level, schedule, own error). Dead "
            "meters = share of observed building-weeks zero or missing in > 90 % of hours (a broken meter, not a model "
            "false alarm).", transform=ax.transAxes, fontsize=9, color=INK2, va="top")
    _save(fig, "table_meter_scenario_results.png")


def all_meters(res: dict, summ: dict, cfg: dict) -> None:
    summary_grid(summ)
    table_all(res, summ)
    heatwave_all(res, summ)
    building_scenarios_all(res, summ, cfg)
    print("\nexample buildings (all-meter figures):")
    for s, d in PICKS.items():
        for m, (b, how) in d.items():
            print(f"  {s:16s} {m:13s} {b:32s} {how}")


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description="Phase 3 drift slide figures (read-only).")
    ap.add_argument("--part", choices=["all", "electricity", "all_meters"], default="all")
    a = ap.parse_args(argv)
    cfg = load_config()
    res, summ = _results(), _summary()
    if a.part in ("all", "electricity"):
        table(summ)
        rules(summ)
        heatwave(res)
        md = c.load_meter(METER, cfg)
        sensor_fault(res, md, cfg)
        new_equipment(res, md)
        schedule_change(res, md)
        del md
    if a.part in ("all", "all_meters"):
        all_meters(res, summ, cfg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
