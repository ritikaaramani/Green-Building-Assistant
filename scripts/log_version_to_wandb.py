"""Log a registered Model 2 version (v1, v2, ...) to W&B and link it into its Registry collection, without any alias.

    python scripts/log_version_to_wandb.py --model gba-prediction --label v2 [--by NAME]

Needs a W&B login of your own (`wandb login`; never put a key in a file) and the version's model folder on disk
(`dvc pull artifacts/models/phase3/prediction/<label>.dvc`). Logged the same way as the Phase 1 models and the
train_variant.py versions: `tracking.wandb_utils.track()` (one run, the model folder as a `model` artifact, data
lineage from dvc.lock, the version's metrics in the summary), then `link_artifact` into
`wandb-registry-model/<model>` with NO alias: `production` moves only through scripts/promote.py (gates first).
W&B adds its own `latest` alias to the newest linked version; serving never uses it (docs/MODEL_VERSIONING.md §5).

Then the W&B version number of the linked artifact is read back (read-only API: the collection's version whose
source run is this run) and written into the committed history (reports/phase3/model_versions.json):
`wandb_version`, `wandb_run_id` (the "not logged yet: W&B access pending" nulls are removed) and a `log` event.

Refuses (exit 2, nothing logged or written): unknown label, a version already logged (wandb_version set), no model
folder, WANDB_MODE=disabled/offline. If the run is logged but the version cannot be read back, the run id is
recorded, wandb_version stays null with the reason, and the exit code is 1 (fill it from the W&B UI).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.green_building import versioning as V  # noqa: E402
from src.green_building.tracking import wandb_utils as wu  # noqa: E402

COMPONENT = {"gba-prediction": "prediction",                # electricity Model 2 versions (scripts/train_m2_version.py)
             "gba-efficiency": "efficiency",                # Model 1 versions (scripts/register_m1_version.py)
             "gba-anomaly": "anomaly"}                      # electricity Model 3 versions (scripts/train_m3_version.py)
M1_FILE = "phase1/efficiency/metrics.json"
PENDING = "not logged yet: W&B access pending"


def model_dir(label: str, model: str = "gba-prediction") -> Path:
    if model == "gba-efficiency":   # Model 1's version is the committed state of the efficiency stage
        return ROOT / "artifacts" / "models" / "phase1" / "efficiency"
    if model == "gba-anomaly":
        return ROOT / "artifacts" / "models" / "phase3" / "anomaly" / label
    return ROOT / "artifacts" / "models" / "phase3" / "prediction" / label


def report_dir(label: str, model: str = "gba-prediction") -> Path:
    if model in ("gba-efficiency", "gba-anomaly"):
        return ROOT / "reports" / "phase3" / "versions" / model / label
    return ROOT / "reports" / "phase3" / "versions" / label


def dir_md5(folder: Path) -> str:
    """DVC's md5 of a directory output (md5 of its sorted [{md5, relpath}] listing + '.dir')."""
    import hashlib
    entries = [{"md5": hashlib.md5(p.read_bytes()).hexdigest(), "relpath": p.relative_to(folder).as_posix()}
               for p in sorted(folder.rglob("*")) if p.is_file()]
    return hashlib.md5(json.dumps(sorted(entries, key=lambda e: e["relpath"]), sort_keys=True).encode()).hexdigest() + ".dir"


def _m1_metrics(label: str) -> dict[str, Any]:
    m = json.loads((report_dir(label, "gba-efficiency") / M1_FILE).read_text(encoding="utf-8"))
    e, x = m["meters"]["electricity"], m["external_validity_electricity"]["energystar_score_hog"]
    return {"electricity": {k: e[k] for k in ("stability_spearman_2016_vs_2017", "band_agreement_2017")},
            "energystar_hog": {k: x[k] for k in ("spearman_peer_percentile", "spearman_global_baseline")}}


def linked_version(model: str, run_id: str) -> str:
    """W&B version (e.g. "v3") of the Registry version of `model` logged by run `run_id`. Read-only."""
    import wandb
    api = wandb.Api(timeout=60)
    hits = []
    for art in api.artifacts("model", f"wandb-registry-model/{model}"):
        try:
            if art.logged_by() is not None and art.logged_by().id == run_id:
                hits.append(str(art.version))
        except Exception:  # an old version whose run is not readable
            continue
    if len(hits) != 1:
        raise LookupError(f"{len(hits)} versions of {model} were logged by run {run_id}")
    return hits[0]


def _m3_metrics(label: str) -> dict[str, Any]:
    r = json.loads((report_dir(label, "gba-anomaly") / "m3_electricity.json").read_text(encoding="utf-8"))
    return {"injection_hour_level_same_rows": r["comparison_same_rows"], "hours": r["scored_hours"], "detectors": r["detectors"]}


def _metrics(label: str) -> dict[str, Any]:
    out = {}
    for h in ("1", "24"):
        r = json.loads((report_dir(label) / f"m2_electricity_h{h}.json").read_text(encoding="utf-8"))
        cmp = r["splits"]["test"]["comparison_same_rows"]
        out[f"h{h}"] = {k: {m: cmp[k][m] for m in ("mae", "median_nmae", "mean_nmae")} for k in cmp}
        out[f"h{h}"]["best_iteration"] = r["best_iteration"]
    return out


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", required=True, choices=sorted(COMPONENT))
    ap.add_argument("--label", required=True, help="our label of a registered version, e.g. v1")
    ap.add_argument("--by", help="who logs it (written to the history event)")
    a = ap.parse_args(argv)
    data = V.load()
    try:
        rec = V.get(data, a.model, a.label)
    except V.VersionError as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 2
    if rec["wandb_version"] is not None:
        print(f"refused: {a.model} {a.label} is already logged as W&B {rec['wandb_version']} (run {rec['wandb_run_id']})",
              file=sys.stderr)
        return 2
    folder = model_dir(a.label, a.model)
    if a.model == "gba-efficiency":
        want = (rec.get("data_md5") or {}).get("model_files")
        if not folder.is_dir() or dir_md5(folder) != want:
            print(f"refused: {folder.relative_to(ROOT)} is not {a.model} {a.label}'s model files (md5 {want}); "
                  "run: dvc pull efficiency", file=sys.stderr)
            return 2
    elif a.model == "gba-anomaly":
        want = (rec.get("data_md5") or {}).get("model_files")
        if not (folder / "detectors" / "index.json").exists() or dir_md5(folder) != want:
            print(f"refused: {folder.relative_to(ROOT)} is not {a.model} {a.label}'s detector files (md5 {want})", file=sys.stderr)
            return 2
    elif not (folder / "xgb_h1.json").exists():
        print(f"refused: model folder of {a.label} not on disk; run: dvc pull artifacts/models/phase3/prediction/{a.label}.dvc",
              file=sys.stderr)
        return 2
    if os.environ.get("WANDB_MODE", "").lower() in ("disabled", "offline"):
        print("refused: WANDB_MODE is disabled/offline; a real W&B login is needed", file=sys.stderr)
        return 2
    scenario = (rec.get("trained_on") or {}).get("scenario")
    if a.model == "gba-efficiency":
        data_paths = ["data/processed/unified/building_daily.parquet", "data/processed/unified/buildings.parquet",
                      "data/processed/unified/meter_readings"]
        metrics, files, name = _m1_metrics(a.label), [report_dir(a.label, a.model) / M1_FILE,
                                                       report_dir(a.label, a.model) / "series.json"], f"efficiency-{a.label}"
    elif a.model == "gba-anomaly":
        data_paths = ["data/outputs/prediction/predictions_h1.parquet", "data/processed/unified/meter_readings"]
        metrics, files = _m3_metrics(a.label), [report_dir(a.label, a.model) / "m3_electricity.json"]
        name = f"anomaly-electricity-{a.label}"
    else:
        data_paths = ["data/processed/unified/meter_readings", "data/processed/unified/weather_hourly.parquet",
                      "data/processed/unified/buildings.parquet"] + (["data/monitoring/scenarios"] if scenario else [])
        metrics, files = _metrics(a.label), sorted(report_dir(a.label).glob("m2_electricity_h*.json"))
        name = f"prediction-electricity-{a.label}"
    status = wu.track(COMPONENT[a.model], "train",
                      {"label": a.label, "model": a.model, "scenario": scenario, "trained_on": rec["trained_on"],
                       "metrics_test_set": rec["metrics_test_set"], "reason": rec.get("notes")},
                      metrics, data_paths=data_paths, model_files=[folder], files=files,
                      tags=["version", a.label] + ([scenario] if scenario else []),
                      name=name, registry_aliases=(), charts=False)
    print(json.dumps(status, indent=2))
    if status.get("status") != "logged" or not str(status.get("registry", "")).startswith("wandb-registry-model/"):
        print(f"refused: not logged/linked ({status.get('status')}; {status.get('registry')}); history unchanged", file=sys.stderr)
        return 2
    run_id, code = status["run_id"], 0
    rec["wandb_run_id"] = run_id
    rec["nulls"].pop("wandb_run_id", None)
    try:
        rec["wandb_version"] = linked_version(a.model, run_id)
        rec["nulls"].pop("wandb_version", None)
    except Exception as exc:
        rec["nulls"]["wandb_version"] = f"logged as run {run_id}; version not read back ({type(exc).__name__}): fill it from W&B"
        code = 1
    rec.setdefault("sources", {}).update(wandb_version="scripts/log_version_to_wandb.py (W&B API, read-only)",
                                         wandb_run_id="scripts/log_version_to_wandb.py")
    V.add_event(data, "log", model=a.model, label=a.label, wandb_version=rec["wandb_version"], wandb_run_id=run_id,
                by=a.by, reason="logged to W&B and linked into the Registry without an alias", dry_run=False,
                registry=status.get("registry"), git_sha=V.git_sha())
    V.validate(data)
    print(f"history: {a.model} {a.label} -> W&B {rec['wandb_version']} (run {run_id}) in {V.save(data)}")
    return code


if __name__ == "__main__":
    sys.exit(main())
