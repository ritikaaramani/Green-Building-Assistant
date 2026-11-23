"""W&B charts for the tracked runs, built from the committed metrics and the stored model outputs.

Nothing is retrained or recomputed beyond selecting rows: bar charts come from ``reports/phase1/**/metrics.json``,
prediction and anomaly plots from the stored ``data/outputs/**`` parquet files (a few example buildings and a
fixed random sample). Every chart is a ``wandb.plot.*`` object backed by a ``wandb.Table``, so W&B draws it in
the run's workspace (summaries alone only appear in the Runs table).

``build(component, metrics, root)`` returns ``{key: chart}`` for ``run.log``; it is called by ``wandb_utils.track``
for new runs and by ``log_charts.py`` to add the charts to the runs that already exist.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

SPLITS = ("validation", "test")
BASELINES = ("xgboost", "persistence", "seasonal_naive", "dummy")
EXAMPLE_WINDOW = ("2017-10-02", "2017-10-15 23:00")  # two weeks of the test split (2017 H2)
SCATTER_ROWS = 3000
SEED = 0


def _wb():
    import wandb
    return wandb


def _bar(rows: list[tuple[str, float]], label: str, value: str, title: str):
    wandb = _wb()
    rows = [(str(k), float(v)) for k, v in rows if v is not None and np.isfinite(float(v))]
    return wandb.plot.bar(wandb.Table(data=rows, columns=[label, value]), label, value, title=title)


def _lines(df: pd.DataFrame, series: list[str], title: str, xname: str):
    """Line chart over hours; rows where a series is missing are dropped from that series only."""
    wandb = _wb()
    xs, ys, keys = [], [], []
    x = np.arange(len(df), dtype=float)
    for s in series:
        ok = df[s].notna().to_numpy()
        if ok.any():
            xs.append(x[ok].tolist())
            ys.append(df[s].to_numpy(dtype=float)[ok].tolist())
            keys.append(s)
    return wandb.plot.line_series(xs=xs, ys=ys, keys=keys, title=title, xname=xname)


def _hist(values, column: str, title: str):
    wandb = _wb()
    v = pd.Series(values, dtype=float).dropna()
    return wandb.plot.histogram(wandb.Table(data=[[x] for x in v.tolist()], columns=[column]), column, title=title)


def _read(path: Path, buildings: list[str] | None = None, columns: list[str] | None = None) -> pd.DataFrame:
    import pyarrow.parquet as pq
    filters = [("building_id", "in", buildings)] if buildings else None
    return pq.read_table(path, columns=columns, filters=filters).to_pandas()


def _sample_rows(path: Path, columns: list[str], split: str = "test", n: int = SCATTER_ROWS) -> pd.DataFrame:
    """Fixed random sample of `split` rows from up to 12 random row groups (the files are sorted by building)."""
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(path)
    rng = np.random.default_rng(SEED)
    groups = sorted(rng.choice(pf.num_row_groups, size=min(12, pf.num_row_groups), replace=False).tolist())
    df = pf.read_row_groups(groups, columns=columns).to_pandas()
    df = df[df["split"] == split].dropna()
    return df.sample(n=min(n, len(df)), random_state=SEED) if len(df) else df


def _window(df: pd.DataFrame) -> pd.DataFrame:
    t = pd.to_datetime(df["timestamp"])
    return df[(t >= EXAMPLE_WINDOW[0]) & (t <= EXAMPLE_WINDOW[1])].sort_values("timestamp")


def _example_buildings(per_building_csv: Path, k: int = 3) -> list[str]:
    """Buildings at the 25th/50th/75th percentile of test nMAE (well-covered series only)."""
    pb = pd.read_csv(per_building_csv)
    pb = pb[pb["rows"] >= 0.8 * pb["rows"].max()].sort_values("xgboost_nmae").reset_index(drop=True)
    if pb.empty:
        return []
    idx = sorted({int(round(q * (len(pb) - 1))) for q in (0.25, 0.5, 0.75)[:k]})
    return pb.loc[idx, "building_id"].tolist()


# ------------------------------------------------------------------ prediction (Model 2, electricity)
def prediction(metrics: dict, root: Path) -> dict[str, Any]:
    out: dict[str, Any] = {}
    rep, outs = root / "reports" / "phase1" / "prediction", root / "data" / "outputs" / "prediction"
    for h, hm in (metrics.get("horizons") or {}).items():
        for split in SPLITS:
            s = (hm.get("splits") or {}).get(split) or {}
            for metric in ("mae", "rmse"):
                rows = [(m, s[m][metric]) for m in BASELINES if m in s]
                if rows:
                    out[f"charts/h{h}_{split}_{metric}_vs_baselines"] = _bar(
                        rows, "model", f"{metric.upper()} (kWh)", f"Model 2 t+{h}h {split} {metric.upper()} vs baselines (kWh)")
            pbm = (s.get("per_building") or {}).get("median_nmae")
            if pbm:
                out[f"charts/h{h}_{split}_median_building_nmae"] = _bar(
                    list(pbm.items()), "model", "median nMAE", f"Model 2 t+{h}h {split}: median per-building nMAE")
        if hm.get("top_features"):
            out[f"charts/h{h}_top_features"] = _bar(list(hm["top_features"].items()), "feature", "gain share",
                                                    f"Model 2 t+{h}h top features (gain)")
        pb_csv = rep / f"per_building_h{h}_test.csv"
        if pb_csv.exists():
            pb = pd.read_csv(pb_csv)
            out[f"charts/h{h}_test_building_nmae_hist"] = _hist(pb["xgboost_nmae"].clip(upper=1.0), "nMAE",
                                                               f"Model 2 t+{h}h test nMAE per building (clipped at 1)")
        out.update(_prediction_plots(outs / f"predictions_h{h}.parquet", rep / f"per_building_h{h}_test.csv",
                                     f"h{h}", f"Model 2 t+{h}h", "kWh"))
    return out


def _prediction_plots(pred: Path, per_building_csv: Path | None, tag: str, label: str, unit: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if not pred.exists():
        return out
    wandb = _wb()
    cols = ["building_id", "timestamp", "split", "actual", "xgboost", "persistence", "residual"]
    if per_building_csv is not None and per_building_csv.exists():
        examples = _example_buildings(per_building_csv)
    else:
        sample = _sample_rows(pred, ["building_id", "split", "actual"], n=50_000)
        examples = sample["building_id"].value_counts().index[:3].tolist()
    if examples:
        ex = _read(pred, examples, cols)
        for b in examples:
            w = _window(ex[ex["building_id"] == b])
            if len(w):
                out[f"charts/{tag}_actual_vs_predicted/{b}"] = _lines(
                    w, ["actual", "xgboost", "persistence"],
                    f"{label} {b}: actual vs predicted, {EXAMPLE_WINDOW[0]} to {EXAMPLE_WINDOW[1][:10]} ({unit})",
                    f"hours since {EXAMPLE_WINDOW[0]}")
    s = _sample_rows(pred, cols)
    if len(s):
        tbl = wandb.Table(dataframe=s[["actual", "xgboost"]].rename(columns={"xgboost": "predicted"}).reset_index(drop=True))
        out[f"charts/{tag}_test_actual_vs_predicted_scatter"] = wandb.plot.scatter(
            tbl, "actual", "predicted", title=f"{label} test: predicted vs actual ({len(s)} sampled hours, {unit})")
        q = s["residual"].quantile([0.01, 0.99])
        out[f"charts/{tag}_test_residual_hist"] = _hist(s["residual"].clip(q.iloc[0], q.iloc[1]), f"residual ({unit})",
                                                        f"{label} test residual (actual - predicted, 1-99% range, {unit})")
    return out


# ------------------------------------------------------------------ anomaly (Model 3)
def anomaly(metrics: dict, root: Path, outputs: Path | None = None, label: str = "Model 3", unit: str = "kWh") -> dict[str, Any]:
    out: dict[str, Any] = {}
    inj = metrics.get("injection") or {}
    hl = inj.get("hour_level") or {}
    for metric in ("f1", "precision", "recall"):
        rows = [(m, v[metric]) for m, v in hl.items() if metric in v]
        if rows:
            out[f"charts/injection_hour_{metric}"] = _bar(rows, "method", metric,
                                                          f"{label} injected anomalies: hour-level {metric} by method")
    wdr = inj.get("window_detection_rate") or {}
    m3 = next((v for k, v in wdr.items() if "Model 3" in k), None)
    if m3:
        out["charts/injection_window_detection_rate"] = _bar(list(m3.items()), "injected type", "detection rate",
                                                             f"{label}: share of injected windows detected, by type")
    real = metrics.get("real_data") or {}
    rows = []
    for split in SPLITS:
        for month, rate in ((real.get(split) or {}).get("monthly_flag_rate") or {}).items():
            rows.append((month, rate))
    if rows:
        out["charts/monthly_flag_rate"] = _bar(sorted(rows), "month", "flag rate",
                                               f"{label}: share of hours flagged per month (validation + test)")
    test = real.get("test") or {}
    for key in ("episodes_by_type", "episodes_by_severity"):
        if test.get(key):
            out[f"charts/test_{key}"] = _bar(list(test[key].items()), key.split("_by_")[1], "episodes",
                                             f"{label} test {key.replace('_', ' ')}")
    rates = [(k.replace("flag_rate_baseline_", "baseline ").replace("flag_rate", "Model 3 flag rate"), v)
             for k, v in test.items() if k.startswith("flag_rate")]
    if rates:
        out["charts/test_flag_rates"] = _bar(rates, "rule", "share of hours", f"{label} test flag rates")
    outputs = outputs if outputs is not None else root / "data" / "outputs" / "anomaly"
    out.update(_anomaly_plots(outputs, label, unit))
    return out


def _anomaly_plots(outputs: Path, label: str, unit: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    scores, episodes = outputs / "anomaly_scores.parquet", outputs / "episodes.parquet"
    if not (scores.exists() and episodes.exists()):
        return out
    wandb = _wb()
    ep = pd.read_parquet(episodes)
    ep = ep[(ep["split"] == "test") & (ep["severity"] == "high")].sort_values("peak_score", ascending=False)
    if ep.empty:
        return out
    top = ep.iloc[0]
    sc = _read(scores, [top["building_id"]], ["building_id", "timestamp", "actual", "forecast", "anomaly_score",
                                               "zscore", "is_anomaly", "severity"])
    sc = sc.sort_values("timestamp")
    t = pd.to_datetime(sc["timestamp"])
    start = pd.Timestamp(top["start"]) - pd.Timedelta(days=5)
    w = sc[(t >= start) & (t < start + pd.Timedelta(days=12))].reset_index(drop=True)
    if w.empty:
        return out
    b = top["building_id"]
    span = f"{w['timestamp'].iloc[0]:%Y-%m-%d} to {w['timestamp'].iloc[-1]:%Y-%m-%d}"
    out[f"charts/example_actual_vs_forecast/{b}"] = _lines(
        w, ["actual", "forecast"], f"{label} {b}: actual vs Model 2 forecast, {span} ({unit})", f"hours since {span[:10]}")
    out[f"charts/example_anomaly_score/{b}"] = _lines(
        w, ["anomaly_score"], f"{label} {b}: anomaly score, {span}", f"hours since {span[:10]}")
    flagged = w[w["is_anomaly"]].assign(timestamp=lambda d: d["timestamp"].astype(str))
    out[f"charts/example_flagged_hours/{b}"] = wandb.Table(
        dataframe=flagged[["timestamp", "actual", "forecast", "zscore", "anomaly_score", "severity"]].reset_index(drop=True))
    return out


# ------------------------------------------------------------------ performance (Model 4)
def performance(metrics: dict, root: Path) -> dict[str, Any]:
    out: dict[str, Any] = {}
    cp = metrics.get("changepoint") or {}
    for key, title in (("median_test_cvrmse", "median test CV(RMSE), change-point model"),
                       ("median_test_baseline_cvrmse", "median test CV(RMSE), 1P baseline"),
                       ("share_beats_baseline_test", "share of buildings beating the 1P baseline (test)"),
                       ("cards", "performance cards")):
        rows = [(m, v[key]) for m, v in sorted(cp.items()) if isinstance(v, dict) and v.get(key) is not None]
        if rows:
            out[f"charts/{key}_by_meter"] = _bar(rows, "meter", key, f"Model 4 {title}, by meter")
    elec = cp.get("electricity") or {}
    if elec.get("forms"):
        out["charts/electricity_model_forms"] = _bar(list(elec["forms"].items()), "form", "buildings",
                                                     "Model 4 electricity: change-point form chosen")
    rf = root / "reports" / "phase1" / "performance" / "rf_driver_importance.csv"
    if rf.exists():
        d = pd.read_csv(rf).head(15)
        out["charts/rf_driver_importance"] = _bar(list(zip(d["feature"], d["importance_mean"])), "feature",
                                                  "drop in R²", "Model 4 RF drivers: validation permutation importance")
    return out


# ------------------------------------------------------------------ efficiency (Model 1)
def efficiency(metrics: dict, root: Path) -> dict[str, Any]:
    out: dict[str, Any] = {}
    meters = metrics.get("meters") or {}
    for key, title in (("stability_spearman_2016_vs_2017", "Spearman 2016 vs 2017"),
                       ("band_agreement_2017", "band agreement 2017"),
                       ("assessed", "series assessed")):
        rows = [(m, v[key]) for m, v in sorted(meters.items()) if isinstance(v, dict) and v.get(key) is not None]
        if rows:
            out[f"charts/{key}_by_meter"] = _bar(rows, "meter", key, f"Model 1 {title}, by meter")
    for m, v in sorted(meters.items()):
        if isinstance(v, dict) and v.get("bands"):
            out[f"charts/bands/{m}"] = _bar(list(v["bands"].items()), "band", "series", f"Model 1 {m}: efficiency bands")
    return out


# ------------------------------------------------------------------ recommendations
def recommendations(metrics: dict, root: Path) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key in ("by_action", "by_severity", "recommendations_citing_each_model", "evidence_items_by_meter",
                "buildings_with_evidence_from_n_models"):
        if isinstance(metrics.get(key), dict) and metrics[key]:
            out[f"charts/{key}"] = _bar(list(metrics[key].items()), key, "count",
                                        f"Recommendations: {key.replace('_', ' ')}")
    return out


# ------------------------------------------------------------------ per-meter runs
def _unit(metrics: dict) -> str:
    return "kWh" if metrics.get("kwh_sites") == "all" else "native units"


def prediction_meter(meter: str, metrics: dict, root: Path) -> dict[str, Any]:
    out: dict[str, Any] = {}
    unit = _unit(metrics)
    for h, hm in (metrics.get("horizons") or {}).items():
        full = hm.get("full") or {}
        for split in SPLITS:
            pbm = (((full.get("splits") or {}).get(split) or {}).get("per_building") or {}).get("median_nmae")
            if pbm:
                out[f"charts/h{h}_{split}_median_building_nmae"] = _bar(
                    list(pbm.items()), "model", "median nMAE", f"Model 2 {meter} t+{h}h {split}: median per-building nMAE")
        ab = hm.get("ablation") or {}
        if ab:
            out[f"charts/h{h}_feature_ablation"] = _bar(
                [("current features", ab.get("test_median_nmae_base")), ("new features", ab.get("test_median_nmae_full"))],
                "feature set", "test median nMAE", f"Model 2 {meter} t+{h}h: feature ablation")
        if full.get("top_features"):
            out[f"charts/h{h}_top_features"] = _bar(list(full["top_features"].items())[:15], "feature", "gain share",
                                                    f"Model 2 {meter} t+{h}h top features (gain)")
        out.update(_prediction_plots(root / "data" / "outputs" / "prediction_meters" / meter / f"predictions_h{h}.parquet",
                                     None, f"h{h}", f"Model 2 {meter} t+{h}h", unit))
    return out


def anomaly_meter(meter: str, metrics: dict, root: Path) -> dict[str, Any]:
    return anomaly(metrics, root, root / "data" / "outputs" / "anomaly_meters" / meter, f"Model 3 {meter}", "native units")


BUILDERS: dict[str, Callable[[dict, Path], dict[str, Any]]] = {
    "prediction": prediction, "anomaly": anomaly, "performance": performance,
    "efficiency": efficiency, "recommendations": recommendations,
}


def build(component: str, metrics: dict, root: Path) -> dict[str, Any]:
    """Charts for a tracking component: one of BUILDERS, or prediction_<meter> / anomaly_<meter>."""
    if component in BUILDERS:
        return BUILDERS[component](metrics, root)
    kind, _, meter = component.partition("_")
    if kind == "prediction" and meter:
        return prediction_meter(meter, metrics, root)
    if kind == "anomaly" and meter:
        return anomaly_meter(meter, metrics, root)
    return {}


# ------------------------------------------------------------------ static images of the same charts
def _render(chart) -> Any:
    """Draw one wandb.plot chart with matplotlib (same table, same fields) and return a wandb.Image."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    wandb = _wb()
    spec, df = chart.spec, pd.DataFrame(chart.table.data, columns=chart.table.columns)
    f, s = spec.fields, spec.string_fields
    kind = spec.spec_name.split("/")[1]
    fig, ax = plt.subplots(figsize=(9, 4.8) if kind != "bar" or len(df) <= 8 else (9, 0.32 * len(df) + 1.5))
    if kind == "bar":
        ax.barh(df[f["label"]].astype(str), df[f["value"]], color="#3b6fb6")
        ax.invert_yaxis()
        ax.set_xlabel(f["value"])
        for y, v in enumerate(df[f["value"]]):
            ax.text(v, y, f" {v:.4g}", va="center", fontsize=8)
    elif kind == "histogram":
        ax.hist(df[f["value"]], bins=40, color="#3b6fb6")
        ax.set_xlabel(f["value"])
        ax.set_ylabel("count")
    elif kind == "scatter":
        ax.scatter(df[f["x"]], df[f["y"]], s=4, alpha=0.4, color="#3b6fb6")
        lo, hi = float(min(df[f["x"]].min(), df[f["y"]].min())), float(max(df[f["x"]].max(), df[f["y"]].max()))
        ax.plot([lo, hi], [lo, hi], color="#888", lw=1, ls="--", label="y = x")
        ax.set_xlabel(f["x"])
        ax.set_ylabel(f["y"])
        ax.legend()
    elif kind == "lineseries":
        for key, g in df.groupby(f["lineKey"], sort=False):
            ax.plot(g[f["step"]], g[f["lineVal"]], lw=1.2, label=str(key))
        ax.set_xlabel(s.get("xname", "step"))
        ax.legend()
    ax.set_title(s.get("title", ""), fontsize=10)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    img = wandb.Image(fig)
    plt.close(fig)
    return img


def as_images(built: dict[str, Any]) -> dict[str, Any]:
    """`plots/<name>` images of every chart in `built` (tables are left out; they are logged as they are).

    Images always appear as panels in the W&B workspace, also on runs that were resumed later, where the
    custom-chart panel settings are not stored."""
    out = {}
    for key, chart in built.items():
        if hasattr(chart, "spec"):
            out["plots/" + key.removeprefix("charts/")] = _render(chart)
    return out
