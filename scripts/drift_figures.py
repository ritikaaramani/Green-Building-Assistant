"""Slide figures for Phase 3 Part A (drift), electricity, rule A. Read-only: nothing is recomputed into the results.

    python scripts/drift_figures.py            # -> reports/phase3/figures/*.png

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


def _windows(res: dict, scenario: str) -> list[dict]:
    return [w for w in res["scenarios"][scenario]["windows"] if w["meter"] == METER]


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


def _bthr(rule: str, check: str, b: str) -> float:
    t = json.loads((ROOT / "reports" / "phase3" / "building_thresholds.json").read_text(encoding="utf-8"))
    return t[rule][METER][check][b]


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


def main() -> int:
    cfg = load_config()
    res, summ = _results(), _summary()
    table(summ)
    rules(summ)
    heatwave(res)
    md = c.load_meter(METER, cfg)
    sensor_fault(res, md, cfg)
    new_equipment(res, md)
    schedule_change(res, md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
