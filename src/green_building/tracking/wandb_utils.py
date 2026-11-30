"""Single Weights & Biases entry point for Phase 1 (replaces MLflow/DVCLive for new runs).

* Credentials: WANDB_API_KEY or the netrc written by `wandb login` (never stored in the repo).
* WANDB_MODE=disabled (tests/CI) or offline is honoured; tracking failures never break a pipeline.
* Lineage: every run records the DVC md5 of its input data, read from dvc.lock, plus the git SHA.
* Models: logged as `model` artifacts and linked to the W&B Registry collection of the component.
* Charts: bar/line/scatter/histogram plots from the metrics and stored outputs (`charts.py`), so the run's
  workspace shows them; summaries alone appear only in the Runs table.
"""
from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Any, Iterable

import pandas as pd
import yaml

from src.green_building.config import ROOT, load_config

REGISTRY = {"efficiency": "gba-efficiency", "prediction": "gba-prediction",
            "anomaly": "gba-anomaly", "performance": "gba-performance"}


def registry_collection(component: str) -> str:
    """Registry collection of a component: the Phase 1 names, or gba-<kind>-<meter> for prediction_<meter> /
    anomaly_<meter> (the per-meter models; electricity keeps gba-prediction / gba-anomaly)."""
    if component in REGISTRY:
        return REGISTRY[component]
    kind, _, meter = component.partition("_")
    if kind in ("prediction", "anomaly") and meter:
        return f"gba-{kind}-{meter}"
    raise KeyError(component)


def wandb_settings(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """W&B entity + project from configs/phase1.yaml (tracking.wandb.*).

    WANDB_ENTITY overrides the configured entity. entity None = the logged-in account's default.
    """
    cfg = cfg or load_config()
    wb = (cfg.get("tracking") or {}).get("wandb") or {}
    entity = os.environ.get("WANDB_ENTITY") or wb.get("entity") or None
    return {"entity": entity, "project": wb.get("project", "green-building-assistant")}


def git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return "unknown"


def dvc_lineage(paths: Iterable[str]) -> dict[str, str]:
    """md5 of each tracked path as recorded in dvc.lock (outs of upstream stages)."""
    lock = ROOT / "dvc.lock"
    wanted = {str(Path(p).as_posix()) for p in paths}
    found: dict[str, str] = {}
    if lock.exists():
        data = yaml.safe_load(lock.read_text()) or {}
        for stage in (data.get("stages") or {}).values():
            for out in stage.get("outs", []) + stage.get("deps", []):
                p = out.get("path")
                if p in wanted and out.get("md5"):
                    found[p] = out["md5"]
    return {p: found.get(p, "not-in-dvc.lock") for p in sorted(wanted)}


def _flatten(d: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    out = {}
    for k, v in d.items():
        key = f"{prefix}/{k}" if prefix else str(k)
        if isinstance(v, dict):
            out.update(_flatten(v, key))
        elif isinstance(v, (int, float, bool, str)) or v is None:
            out[key] = v
    return out


def summary_bar_charts(run, flat: dict[str, Any]) -> int:
    """Bar charts of the run's own results: every group of numbers named <group>/<what>/<metric> (e.g. h24/v2/mae,
    h24/v0/mae, h24/persistence/mae) becomes one chart `compare/<group> <metric>` with one bar per <what>. The same
    numbers are also logged once as a step, so W&B's automatic line panels show them. Returns the number of charts."""
    import wandb
    groups: dict[tuple[str, str], list[tuple[str, float]]] = {}
    for k, v in flat.items():
        parts = k.split("/")
        if len(parts) == 3 and isinstance(v, (int, float)) and not isinstance(v, bool):
            groups.setdefault((parts[0], parts[2]), []).append((parts[1], float(v)))
    logged = {k: v for k, v in flat.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
    n = 0
    for (group, metric), bars in sorted(groups.items()):
        if len(bars) < 2:
            continue
        table = wandb.Table(data=[[w, v] for w, v in bars], columns=["version", metric])
        logged[f"compare/{group} {metric}"] = wandb.plot.bar(table, "version", metric, title=f"{group} {metric} (lower is better)"
                                                             if metric in ("mae", "mean_nmae", "median_nmae", "cvrmse") else f"{group} {metric}")
        n += 1
    if logged:
        run.log(logged)
    return n


def log_charts(run, component: str, metrics: dict[str, Any], interactive: bool = True) -> dict[str, Any]:
    """Log the charts of `component` (tracking/charts.py) into an open run. Never raises.

    `plots/*` images are always logged (they show as panels in every workspace). `interactive` also logs the
    `charts/*` wandb.plot charts; their panel settings are kept only for runs created in this process, not for
    runs resumed later."""
    from src.green_building.tracking import charts
    try:
        built = charts.build(component, metrics, Path(os.environ.get("GBA_ROOT", ROOT)))
        images = charts.as_images(built)
        if interactive and built:
            run.log(built)
        if images:
            run.log(images)
        return {"charts": len(built), "plots": len(images)}
    except Exception as exc:
        return {"charts": f"failed: {type(exc).__name__}: {exc}"[:300]}


def track(component: str, job_type: str, config: dict[str, Any], metrics: dict[str, Any],
          data_paths: Iterable[str] = (), tables: dict[str, pd.DataFrame] | None = None,
          files: Iterable[Path] = (), model_files: Iterable[Path] = (), images: Iterable[Path] = (),
          tags: Iterable[str] = (), name: str | None = None,
          registry_aliases: Iterable[str] = ("production",), charts: bool = True) -> dict[str, Any]:
    """Log one run. Returns a status dict that the caller writes into its report.

    ``registry_aliases``: aliases set when the model is linked into its Registry collection. The Phase 1
    models were linked as ``production``; the per-meter models are linked without it, and
    ``scripts/promote.py`` moves ``production`` only to versions whose quality gates pass.
    ``charts=False`` skips tracking/charts.py (used for variants, whose predictions are not the published outputs)."""
    if os.environ.get("WANDB_MODE") == "disabled":
        return {"status": "disabled"}
    try:
        import wandb
    except ImportError:
        return {"status": "wandb not installed"}
    wb = wandb_settings()
    lineage = dvc_lineage(data_paths)
    try:
        run = wandb.init(project=wb["project"], entity=wb["entity"],
                         group=component, job_type=job_type, name=name,
                         tags=[component, *tags], config={**config, "git_sha": git_sha(), "data_lineage": lineage},
                         reinit=True)
        run.summary.update(_flatten(metrics))
        try:
            summary_bar_charts(run, _flatten(metrics))   # charts of the results, not only numbers
        except Exception:  # noqa: BLE001 - charts never block logging
            pass
        for tname, df in (tables or {}).items():
            run.log({tname: wandb.Table(dataframe=df.head(10_000).reset_index(drop=True))})
        for img in images:
            run.log({f"figures/{Path(img).stem}": wandb.Image(str(img))})
        # charts read the component's published outputs, so a variant (charts=False) must not log them
        chart_status = log_charts(run, component, metrics) if charts else {}
        import json
        import tempfile
        data_art = wandb.Artifact(f"{component}-data-lineage", type="dataset", metadata={"dvc_md5": lineage})
        with tempfile.TemporaryDirectory() as tmp:
            lp = Path(tmp) / "dvc_lineage.json"
            lp.write_text(json.dumps(lineage, indent=2))
            data_art.add_file(str(lp))
            run.use_artifact(data_art)
        if files:
            rep = wandb.Artifact(f"{component}-{job_type}-reports", type="evaluation")
            for f in files:
                rep.add_file(str(f))
            run.log_artifact(rep)
        status: dict[str, Any] = {"status": "logged", "run_id": run.id, "url": run.url, **chart_status}
        model_files = list(model_files)
        if model_files:
            art = wandb.Artifact(f"{component}-model", type="model",
                                 metadata={"metrics": _flatten(metrics), "git_sha": git_sha(), "dvc_md5": lineage})
            for f in model_files:
                p = Path(f)
                art.add_dir(str(p)) if p.is_dir() else art.add_file(str(p))
            run.log_artifact(art, aliases=["latest", "candidate"])
            art.wait()
            try:
                coll = registry_collection(component)
                aliases = list(registry_aliases)
                run.link_artifact(art, f"wandb-registry-model/{coll}", aliases=aliases)
                status["registry"] = f"wandb-registry-model/{coll}" + (f":{aliases[0]}" if aliases else "")
            except Exception as exc:  # registry may be unavailable on some accounts
                status["registry"] = f"not linked: {type(exc).__name__}: {exc}"[:300]
            status["model_artifact"] = f"{art.name}"
        run.finish()
        return status
    except Exception as exc:
        return {"status": f"tracking failed: {type(exc).__name__}: {exc}"[:300]}
