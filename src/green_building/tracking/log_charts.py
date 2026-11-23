"""Add charts to the W&B runs that already exist (no retraining, no new runs, no new model versions).

    python -m src.green_building.tracking.log_charts [--only prediction] [--dry-run]

Resumes each run listed in reports/phase1/tracking.json (`runs`) and reports/phase1/tracking_meters.json by its run id
and logs the charts from tracking/charts.py, built from the committed metrics and the stored outputs: `charts/*`
interactive charts (their tables) plus `plots/*` images of the same charts. Only the images show as panels on a
resumed run, because W&B does not keep the custom-chart panel settings there. The run's
summary, artifacts and Registry links are not touched. `--dry-run` builds the charts and only counts them (no run is
opened, no network). Otherwise the chart counts are written back into the two tracking files.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from src.green_building.config import ROOT, load_config, path
from src.green_building.tracking import charts
from src.green_building.tracking.wandb_utils import log_charts, wandb_settings


def _metrics(component: str, rep: Path) -> dict:
    if component == "recommendations":
        f = rep / "recommendations" / "summary.json"
    elif component in charts.BUILDERS:
        f = rep / component / "metrics.json"
    else:
        kind, _, meter = component.partition("_")
        return json.loads((rep / f"{kind}_meters" / "metrics.json").read_text(encoding="utf-8"))["meters"][meter]
    return json.loads(f.read_text(encoding="utf-8"))


def targets(rep: Path) -> list[tuple[Path, str, str]]:
    """(tracking file, component, run id) for every logged run."""
    out = []
    main = rep / "tracking.json"
    if main.exists():
        for comp, st in json.loads(main.read_text(encoding="utf-8")).get("runs", {}).items():
            if st.get("run_id"):
                out.append((main, comp, st["run_id"]))
    meters = rep / "tracking_meters.json"
    if meters.exists():
        for comp, st in json.loads(meters.read_text(encoding="utf-8")).items():
            if st.get("run_id"):
                out.append((meters, comp, st["run_id"]))
    return out


def run(only: str | None = None, dry_run: bool = False, images_only: bool = False) -> dict[str, dict]:
    cfg = load_config()
    rep = path("reports", cfg)
    wb = wandb_settings(cfg)
    result: dict[str, dict] = {}
    for file, comp, run_id in targets(rep):
        if only and not (comp == only or comp.startswith(f"{only}_")):
            continue
        metrics = _metrics(comp, rep)
        if dry_run:
            built = charts.build(comp, metrics, Path(os.environ.get("GBA_ROOT", ROOT)))
            result[comp] = {"charts": len(built), "plots": len(charts.as_images(built))}
        else:
            import wandb
            r = wandb.init(project=wb["project"], entity=wb["entity"], id=run_id, resume="must", reinit=True)
            result[comp] = log_charts(r, comp, metrics, interactive=not images_only)
            r.finish()
        result[comp]["file"] = file.name
        print(comp, run_id, result[comp], flush=True)
    if not dry_run:
        for name in {v["file"] for v in result.values()}:
            f = rep / name
            data = json.loads(f.read_text(encoding="utf-8"))
            runs = data["runs"] if name == "tracking.json" else data
            for comp, v in result.items():
                if v["file"] == name:
                    runs[comp].update({k: v[k] for k in ("charts", "plots") if k in v})
            with open(f, "w", encoding="utf-8", newline="\n") as fh:
                fh.write(json.dumps(data, indent=2))
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", help="component (efficiency, prediction, anomaly, performance, recommendations) or a "
                                   "per-meter one such as prediction_steam; a kind also selects its per-meter runs")
    ap.add_argument("--dry-run", action="store_true", help="build and count the charts without contacting W&B")
    ap.add_argument("--images-only", action="store_true",
                    help="log only the plots/* images (for runs that already have the charts/* tables)")
    a = ap.parse_args()
    run(a.only, a.dry_run, a.images_only)
