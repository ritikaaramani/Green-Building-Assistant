"""Log all four Phase 1 components (and backfill the pre-Phase-1 results) to Weights & Biases.

    python -m src.green_building.tracking.track_phase1            # log everything
    python -m src.green_building.tracking.track_phase1 --only prediction

Credentials come from WANDB_API_KEY or the `wandb login` netrc; WANDB_ENTITY is optional.
Writes reports/phase1/tracking.json (run ids / URLs / registry links), read by the dashboard, and
reports/phase1/tracking_log.txt, the console output of the run with credential-file paths and the home
directory replaced (`<netrc>`, `~`) so no personal path lands in the repo.
MLflow (mlruns/) and DVCLive (dvclive/) histories are left untouched and are no longer written to.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src.green_building.config import ROOT, load_config, path
from src.green_building.tracking.wandb_utils import git_sha, track, wandb_settings

UNIFIED = ["data/processed/unified"]
LOG_NAME = "tracking_log.txt"
_NETRC = re.compile(r"\S*[\\/][._]netrc\b")


def sanitize(text: str, home: str | None = None) -> str:
    """Console text with any netrc path replaced by `<netrc>` and the home directory by `~`."""
    text = _NETRC.sub("<netrc>", text)
    home = str(Path.home()) if home is None else home
    if home and home not in ("/", "\\"):
        text = text.replace(home, "~").replace(home.replace("\\", "/"), "~")
    return text


class _Tee:
    """Writes to the original stream unchanged and a sanitized copy to the log file."""

    def __init__(self, stream, fh):
        self.stream, self.fh = stream, fh

    def write(self, s):
        self.stream.write(s)
        self.fh.write(sanitize(s))
        return len(s)

    def flush(self):
        self.stream.flush()
        self.fh.flush()

    def __getattr__(self, name):  # isatty, encoding, fileno ... for libraries that inspect the stream
        return getattr(self.stream, name)


def _json(p: Path) -> dict:
    return json.loads(p.read_text()) if p.exists() else {}


def _existing(paths) -> list[Path]:
    return [Path(p) for p in paths if Path(p).exists()]


def components(cfg: dict) -> dict[str, dict]:
    rep, models, out = path("reports", cfg), path("models", cfg), path("outputs", cfg)
    fig = path("figures", cfg)
    c: dict[str, dict] = {}
    c["efficiency"] = dict(
        job_type="benchmark", config=cfg["efficiency"], metrics=_json(rep / "efficiency" / "metrics.json"),
        data_paths=UNIFIED, files=_existing([rep / "efficiency" / "metrics.json"]),
        model_files=_existing([models / "efficiency"]),
        tables={"efficiency_sample": pd.read_parquet(out / "efficiency" / "efficiency.parquet")}
        if (out / "efficiency" / "efficiency.parquet").exists() else {})
    pred_files = sorted((rep / "prediction").glob("*.csv")) + [rep / "prediction" / "metrics.json"]
    c["prediction"] = dict(
        job_type="train", config=cfg["prediction"], metrics=_json(rep / "prediction" / "metrics.json"),
        data_paths=UNIFIED, files=_existing(pred_files), model_files=_existing([models / "prediction"]),
        images=_existing(sorted((rep / "prediction").glob("*.png"))))
    c["anomaly"] = dict(
        job_type="train", config=cfg["anomaly"], metrics=_json(rep / "anomaly" / "metrics.json"),
        data_paths=UNIFIED + ["data/outputs/prediction"], files=_existing([rep / "anomaly" / "metrics.json"]),
        model_files=_existing([models / "anomaly"]))
    c["performance"] = dict(
        job_type="analysis", config=cfg["performance"], metrics=_json(rep / "performance" / "metrics.json"),
        data_paths=UNIFIED, files=_existing([rep / "performance" / "metrics.json",
                                             rep / "performance" / "rf_driver_importance.csv"]),
        model_files=_existing([models / "performance"]))
    rec = _json(rep / "recommendations" / "summary.json")
    c["recommendations"] = dict(
        job_type="recommend", config={"score_basis": "assumption"}, metrics=rec,
        data_paths=UNIFIED + ["data/outputs"], files=_existing([rep / "recommendations" / "summary.json"]))
    _ = fig
    return c


def backfill() -> dict[str, dict]:
    """Pre-Phase-1 results, logged once with their original numbers (no retraining)."""
    m1 = ROOT / "reports" / "model1" / "models"
    m2 = ROOT / "reports" / "model2_results.json"
    legacy_m2_model = ROOT / "models" / "energy_prediction"
    return {
        "efficiency": dict(
            job_type="backfill-cbecs", name="backfill-model1-cbecs",
            config={"dataset": "CBECS 2018", "source": "branch model1-building-efficiency",
                    **{k: v for k, v in _json(m1 / "final_metrics.json").items() if k in ("label", "model", "xgb_params")}},
            metrics=_json(m1 / "final_metrics.json"), files=_existing(sorted(m1.glob("*.json")) + sorted(m1.glob("*.csv"))),
            tags=["backfill", "cbecs", "separate-module"]),
        "prediction": dict(
            job_type="backfill-original", name="backfill-model2-original-1M-rows",
            config={"dataset": "BDG2 feature set A, first 1M rows (156 buildings)", **_json(m2).get("parameters", {})},
            metrics=_json(m2).get("models", {}), files=_existing([m2, ROOT / "reports" / "model2_evaluation_report.txt"]),
            model_files=_existing([legacy_m2_model]) if legacy_m2_model.exists() else [],
            tags=["backfill", "legacy"]),
    }


def main(argv=None) -> dict:
    """Run the tracking with stdout/stderr also written, sanitized, to reports/phase1/tracking_log.txt."""
    cfg = load_config()
    log_path = path("reports", cfg) / LOG_NAME
    log_path.parent.mkdir(parents=True, exist_ok=True)
    out, err = sys.stdout, sys.stderr
    with open(log_path, "w", encoding="utf-8", newline="\n") as fh:
        sys.stdout, sys.stderr = _Tee(out, fh), _Tee(err, fh)
        try:
            return _run(argv, cfg)
        finally:
            sys.stdout, sys.stderr = out, err


def _run(argv, cfg: dict) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["efficiency", "prediction", "anomaly", "performance", "recommendations", "backfill"])
    args = ap.parse_args(argv)
    out_path = path("reports", cfg) / "tracking.json"
    summary = _json(out_path) or {"runs": {}, "backfill": {}}
    wb = wandb_settings(cfg)
    summary.update(project=wb["project"], entity=wb["entity"], git_sha=git_sha(),
                   logged_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                   note="W&B is the only active tracker; MLflow mlruns/ and dvclive/ are preserved read-only history.")
    if args.only in (None, "backfill"):
        for comp, kw in backfill().items():
            # backfilled models are not linked as production: they are logged without model_files registry alias
            kw = dict(kw)
            mf = kw.pop("model_files", [])
            summary["backfill"][comp] = track(comp, kw.pop("job_type"), kw.pop("config"), kw.pop("metrics"),
                                              files=kw.pop("files", []), tags=kw.pop("tags", []), name=kw.pop("name"),
                                              model_files=[], **kw)
            summary["backfill"][comp]["legacy_model_dir_present"] = bool(mf)
    for comp, kw in components(cfg).items():
        if args.only not in (None, comp):
            continue
        if not kw["metrics"]:
            summary["runs"][comp] = {"status": "skipped: no metrics yet"}
            continue
        kw = dict(kw)
        summary["runs"][comp] = track(comp if comp != "recommendations" else "recommendations",
                                      kw.pop("job_type"), kw.pop("config"), kw.pop("metrics"), **kw,
                                      tags=["phase1"], name=f"phase1-{comp}")
        if comp != "recommendations":
            summary["runs"][comp].setdefault("registry", "")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    main()
