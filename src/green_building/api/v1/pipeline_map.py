"""GET /api/v1/mlops/pipeline-map: the whole MLOps pipeline in detail, for the site's MLOps -> Pipeline page.

Every DVC stage with its command, parameters (values from configs/phase1.yaml), every input and output (size, file
count and md5 from dvc.lock, and which stage produces or reads it), the stage's results read from its report files and
the quality gates evaluated on its metrics; then the steps after the DVC pipeline (tracking, gates, registry and
promotion, serving, drift monitoring, retraining, CI, CD/deployment), each read from the files that implement it.
Read-only; nothing here writes, trains or calls W&B. A missing file leaves that part out instead of failing the page.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Callable, Optional

import yaml
from fastapi import APIRouter

from src.green_building import quality_gates, versioning
from src.green_building.config import ROOT
from src.green_building.runtime_files import repo_path

log = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1/mlops", tags=["v1 mlops dashboard"])

# group (lane in the diagram) and a one-paragraph description of what each DVC stage does
STAGES: dict[str, tuple[str, str]] = {
    "ingest": ("Data", "Reads the BDG2 raw meter, weather and metadata files and writes the unified tables: one row per "
               "building, meter availability, long-format meter readings and hourly weather."),
    "panel": ("Data", "Joins readings and weather into one building x hour table, meters side by side, with flags for "
              "which meters a building has and which hours were observed."),
    "daily": ("Data", "Daily totals per building and meter; a day counts only when at least 20 of its 24 hours were "
              "observed (missing readings are never treated as zero)."),
    "validate": ("Data", "Data contracts on the unified tables (unique buildings, complete weather grid, readings, "
                 "panel and daily totals); the models read only tables that passed."),
    "eda": ("Data", "Exploratory summary of the unified data: series per meter, coverage, seasonality, temperature "
            "correlation and figures."),
    "efficiency": ("Models", "Model 1: 2016 energy use per m2 ranked within peer groups (usage x size); percentile "
                   "and efficient / typical / inefficient band with a bootstrap; 'check data' for use above 5x the peer "
                   "median or no valid 2016 readings."),
    "prediction": ("Models", "Model 2 (electricity): XGBoost per horizon (t+1 h and t+24 h) from lags, rolling "
                   "statistics, weather and calendar, on every eligible building; compared with repeating the last "
                   "value (persistence)."),
    "prediction_meters": ("Models", "Model 2 for the other seven meters: one XGBoost per meter and horizon, with the "
                          "building's other meters, extra weather and building details as inputs."),
    "anomaly": ("Models", "Model 3 (electricity): Isolation Forest + z-score on Model 2's errors per building, grouped "
                "into typed episodes; tested by planting known anomalies into real readings."),
    "anomaly_meters": ("Models", "Model 3 per meter, on the per-meter Model 2 errors."),
    "performance": ("Models", "Model 4: daily change-point temperature models (1P, 3PC, 3PH, 5P) per building and meter, "
                    "operating KPIs against peers, and a random forest for the drivers of use."),
    "recommendations": ("Outputs", "Combines the evidence of all four models into ranked actions per building; every "
                        "reason names its meter."),
    "track": ("Outputs", "Logs each model's run (metrics, charts, model files) to Weights & Biases and links the "
              "models into the W&B Registry."),
    "drift_scenarios": ("Monitoring", "Builds four drifted copies of 2017 H2 (heatwave, sensor fault, new equipment, "
                        "schedule change) and re-runs Model 2 on every changed series."),
    "drift": ("Monitoring", "Calibrates every drift detector on normal 2017 H1 weeks (rule A) and runs them on the real "
              "2017 H2 data and on the four drifted copies."),
}


def _yaml(p: Path) -> dict:
    try:
        return yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError):
        return {}


def _json(rel: str) -> dict:
    try:
        return json.loads(repo_path(rel).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _producer(path: str, outs: dict[str, str]) -> Optional[str]:
    """The stage whose output is `path`, contains it, or is contained in it."""
    for out, stage in outs.items():
        if path == out or path.startswith(out + "/") or out.startswith(path + "/"):
            return stage
    return None


def _results(stage: str) -> list[list[str]]:
    """Headline results of a stage, read from the files it writes; [] when they are not available."""
    f = RESULTS.get(stage)
    if not f:
        return []
    try:
        return [[str(k), str(v)] for k, v in f()]
    except Exception as exc:  # a malformed report must not take the page down
        log.warning("pipeline-map: results of %s not readable: %s", stage, exc)
        return []


def _n(x: Any) -> str:
    return f"{x:,}" if isinstance(x, int) else str(x)


def _r_ingest():
    e = _json("reports/phase1/eda_summary.json")
    return [("Buildings", _n(sum(e["buildings_per_site"].values()))), ("Sites", _n(len(e["buildings_per_site"]))),
            ("Building-meter series", _n(sum(e["installed_series_by_meter"].values())))]


def _r_validate():
    v = _json("reports/phase1/data/validation.json")
    checks = v.get("checks", {})
    return [("Contracts passed", f"{sum(1 for c in checks.values() if c.get('passed'))} of {len(checks)}"),
            ("Checks", ", ".join(k.replace("_", " ") for k in checks))]


def _r_eda():
    e = _json("reports/phase1/eda_summary.json")
    return [(f"{m} series", f"{_n(n)} ({e['observed_pct_by_meter'].get(m)} % of hours observed)")
            for m, n in e["installed_series_by_meter"].items()]


def _r_recs():
    s = _json("reports/phase1/recommendations/summary.json")
    sev = s.get("by_severity", {})
    return [("Recommendations", _n(s["recommendations"])),
            ("Buildings with a recommendation", f"{_n(s['buildings_with_recommendations'])} of {_n(s['buildings'])}"),
            ("By priority", " / ".join(f"{k} {_n(v)}" for k, v in sev.items())),
            ("Combining 2 or more models", _n(s.get("recommendations_combining_2plus_models")))]


def _r_track():
    t, tm = _json("reports/phase1/tracking.json"), _json("reports/phase1/tracking_meters.json")
    runs = t.get("runs", {})
    out = [(f"W&B run: {k}", v.get("run_id", "—")) for k, v in runs.items()]
    if tm.get("runs"):
        out.append(("Per-meter runs", _n(len(tm["runs"]))))
    return out + [("W&B project", t.get("project", "—"))]


def _r_drift_scenarios():
    d = _json("reports/phase3/drift_summary.json")
    sc = d.get("rule_comparison", {}).get(d.get("rule", "A"), {}).get("electricity", {}).get("scenarios", {})
    return [("Scenarios", ", ".join(k.replace("_", " ") for k in sc))]


def _r_drift():
    d = _json("reports/phase3/drift_summary.json")
    rule = d.get("rule", "A")
    e = d.get("rule_comparison", {}).get(rule, {}).get("electricity", {})
    out = [("Threshold rule", f"{rule}: {d.get('rules', {}).get(rule, '')} (+{round(100 * d.get('margin', 0))} %)")]
    for k, v in e.get("scenarios", {}).items():
        out.append((f"Electricity, {k.replace('_', ' ')}", ("caught in the first week" if v["delay_days"] == 0 else f"caught after {v['delay_days']} days") if v.get("detected") else "not caught"))
    h2 = e.get("false_alarms", {}).get("H2_headline", {})
    if h2:
        out.append(("Real 2017 H2, pooled false alarms", f"input KS {h2.get('ks_weeks')} / prediction PSI "
                    f"{h2.get('prediction_psi_weeks')} / error ratio {h2.get('error_ratio_weeks')} of {h2.get('weeks')} weeks"))
    return out


RESULTS: dict[str, Callable[[], list]] = {"ingest": _r_ingest, "validate": _r_validate, "eda": _r_eda,
                                          "recommendations": _r_recs, "track": _r_track,
                                          "drift_scenarios": _r_drift_scenarios, "drift": _r_drift}


def _gates() -> list[dict]:
    try:
        cfg = quality_gates.load_config()
        res = quality_gates.evaluate_all()
    except Exception as exc:
        log.warning("pipeline-map: quality gates not evaluated: %s", exc)
        return []
    files = {g["id"]: g["file"] for g in cfg.get("gates", [])}
    return [{"id": r.id, "model": r.model, "meter": r.meter, "label": r.label, "value": r.value, "baseline": r.baseline,
             "baseline_label": r.baseline_label, "rule": r.rule, "passed": r.passed, "file": "reports/" + files.get(r.id, "")}
            for r in res]


def _workflow(name: str) -> dict:
    w = _yaml(ROOT / ".github" / "workflows" / name)
    on = w.get("on", w.get(True, {})) or {}   # YAML 1.1 reads the key `on` as True
    push = (on.get("push") or {}).get("branches", []) if isinstance(on, dict) else []
    steps = [s.get("name") or s.get("uses") for job in (w.get("jobs") or {}).values() for s in job.get("steps", [])]
    return {"file": f".github/workflows/{name}", "triggers": sorted(on) if isinstance(on, dict) else [],
            "push_branches": push, "steps": [s for s in steps if s]}


def _serving_routes() -> list[dict]:
    try:
        from src.green_building.api.app import app
    except Exception:
        return []
    out = []
    for r in app.routes:
        p = getattr(r, "path", "")
        if p.startswith("/api/v1/") and not p.startswith("/api/v1/mlops"):
            for m in sorted(getattr(r, "methods", []) or []):
                if m != "HEAD":
                    out.append({"method": m, "path": p, "summary": (getattr(r, "summary", None) or getattr(r, "name", "")).replace("_", " ")})
    return out


def _after_pipeline(gates: list[dict]) -> list[dict]:
    hist = versioning.load()
    cols = versioning.collections(hist)
    prod = {c: (versioning.production(hist, c) or {}).get("label") for c in cols}
    events = hist.get("events", [])
    gcfg = _yaml(ROOT / "configs" / "quality_gates.yaml")
    rcfg = _yaml(ROOT / "configs" / "retrain_gates.yaml")
    mon = _yaml(ROOT / "configs" / "monitoring.yaml")
    t = _json("reports/phase1/tracking.json")
    ci, cd = _workflow("ci.yml"), _workflow("cd.yml")
    deploy = [f for f in ("vercel.json", "render.yaml", "deployment/docker/Dockerfile.api", "docker-compose.yml") if (ROOT / f).exists()]
    return [
        {"id": "tracking", "name": "Experiment tracking", "tool": "Weights & Biases",
         "what": "Every training run is logged with its metrics, charts and model files; the models are linked into the W&B Registry.",
         "facts": [f"Project {t.get('project', '—')}, {len(t.get('runs', {}))} Phase 1 runs + per-meter runs",
                   "MLflow and DVCLive history kept read-only (not active)"],
         "files": ["src/green_building/tracking/", "reports/phase1/tracking.json", "docs/TRACKING.md"]},
        {"id": "gates", "name": "Quality gates", "tool": "pytest + configs/quality_gates.yaml",
         "what": "Each model must beat its simple baseline and may not regress more than the tolerance against the reference commit; "
                 "run by CI on every push and by promote.py before any alias moves.",
         "facts": [f"{sum(g['passed'] for g in gates)} of {len(gates)} gates pass on the committed metrics",
                   f"{len(gcfg.get('known_exceptions', []))} known exceptions, each with a written reason",
                   f"Regression tolerance {round(100 * float(gcfg.get('tolerance_relative', 0)))} % vs commit {str(gcfg.get('reference_commit', ''))[:7]}"],
         "files": ["configs/quality_gates.yaml", "src/green_building/quality_gates.py", "scripts/run_quality_checks.py"]},
        {"id": "registry", "name": "Registry, promotion and rollback", "tool": "W&B Registry + version history",
         "what": "A version reaches production only through scripts/promote.py: quality gates, champion vs challenger on the same rows, "
                 "and rule C for versions retrained on drift. scripts/rollback.py restores the previous version. Every move is an event in the history.",
         "facts": [f"{len(cols)} collections, {len(hist.get('versions', []))} versions, {len(events)} events",
                   "In production: " + ", ".join(f"{c} {v}" for c, v in prod.items() if v),
                   f"Retrain gate: {', '.join(g.get('id', '') for g in rcfg.get('gates', []))}" if rcfg.get("gates") else "No retrain gates configured"],
         "events": [{k: e.get(k) for k in ("at", "action", "model", "label", "from_label", "to_label", "by", "reason", "dry_run")} for e in events[-8:]],
         "files": ["reports/phase3/model_versions.json", "scripts/promote.py", "scripts/rollback.py", "configs/retrain_gates.yaml", "docs/MODEL_VERSIONING.md"]},
        {"id": "serving", "name": "Serving", "tool": "FastAPI /api/v1",
         "what": "The inference API loads the production model from the W&B Registry (local files as fallback) and answers forecasts, "
                 "anomaly scores, drift checks and version queries; inference routes need the X-API-Key header.",
         "routes": _serving_routes(),
         "files": ["src/green_building/api/v1/routes.py", "src/green_building/serving/registry.py", "src/green_building/serving/inference.py"]},
        {"id": "monitoring", "name": "Drift monitoring", "tool": "monitoring/ + configs/monitoring.yaml",
         "what": "Weekly checks per meter (input KS, prediction PSI, forecast error ratio), per building (data quality, dead meter, usage level, "
                 "weekend schedule, own error) and per site (weather), each with a recommended action; also a live one-week check.",
         "facts": [f"Threshold rule {mon.get('rule', '—')}: largest normal 2017 H1 week x (1 + {mon.get('margin', '—')}); reference = 2016, same calendar weeks +-2" if mon else "configs/monitoring.yaml not available",
                   "Live check: POST /api/v1/monitoring/check · batch results: GET /api/v1/monitoring"],
         "files": ["src/green_building/monitoring/", "configs/monitoring.yaml", "reports/phase3/drift_summary.json", "docs/DRIFT.md"]},
        {"id": "retraining", "name": "Retraining", "tool": "policy (docs/DRIFT.md section 12)",
         "what": "Retrain when (a) the meter's forecast error ratio alerts two weeks in a row (retrain_candidate), (b) an operator decides on "
                 "investigate_building alerts, or (c) at the quarterly review. Nothing retrains by itself: a new version is trained with "
                 "scripts/train_m2_version.py and goes back through gates and promotion.",
         "facts": ["Demo: gba-prediction v2 retrained on the new_equipment drift, promoted as a demo and rolled back to v0"],
         "files": ["docs/DRIFT.md", "scripts/train_m2_version.py", "configs/retrain_gates.yaml"]},
        {"id": "ci", "name": "Continuous integration", "tool": "GitHub Actions", "what": "Runs on every push and pull request of the listed branches.",
         "workflow": ci, "files": [ci["file"]]},
        {"id": "cd", "name": "Delivery and deployment", "tool": "GitHub Actions + Vercel / Render / Docker",
         "what": "The API image is built and pushed to GitHub Container Registry; the site and API deploy on Vercel (data, models and reports "
                 "downloaded at cold start), with Render and docker-compose as container options.",
         "workflow": cd, "files": [cd["file"], *deploy]},
    ]


@router.get("/pipeline-map")
def pipeline_map() -> dict:
    spec, lock = _yaml(ROOT / "dvc.yaml").get("stages", {}), _yaml(ROOT / "dvc.lock").get("stages", {})
    params_cfg = _yaml(ROOT / "configs" / "phase1.yaml")
    outs = {o["path"]: s for s, st in lock.items() for o in st.get("outs", [])}
    users: dict[str, set] = {}
    for s, st in lock.items():
        for d in st.get("deps", []):
            p = _producer(d["path"], outs)
            if p and p != s:
                users.setdefault(p, set()).add(s)
    gates = _gates()
    stages, edges = [], set()
    for s, st in spec.items():
        lk = lock.get(s, {})
        deps = []
        for d in lk.get("deps", []) or [{"path": x} for x in st.get("deps", [])]:
            p = _producer(d["path"], outs)
            if p and p != s:
                edges.add((p, s))
            deps.append({"path": d["path"], "size": d.get("size"), "nfiles": d.get("nfiles"), "from_stage": p if p != s else None,
                         "kind": "code" if d["path"].startswith("src/") else "data"})
        out_list = [{"path": o["path"], "size": o.get("size"), "nfiles": o.get("nfiles"), "md5": o.get("md5"),
                     "to_stages": sorted(t for t in users.get(s, set()) if any(_producer(dd["path"], {o["path"]: s}) for dd in lock.get(t, {}).get("deps", [])))}
                    for o in lk.get("outs", [])]
        params = {}
        for entry in st.get("params", []) or []:
            if isinstance(entry, dict):
                for file, keys in entry.items():
                    for k in keys:
                        params[k] = params_cfg.get(k) if file == "configs/phase1.yaml" else None
            else:
                params[entry] = params_cfg.get(entry)
        out_paths = [o["path"] for o in out_list]
        stage_gates = [g for g in gates if any(g["file"] == p or g["file"].startswith(p + "/") for p in out_paths)]
        group, what = STAGES.get(s, ("Other", ""))
        stages.append({"id": s, "group": group, "what": what, "cmd": st.get("cmd"), "deps": deps, "outs": out_list, "params": params,
                       "always_changed": bool(st.get("always_changed")), "locked": s in lock,
                       "results": _results(s), "gates": stage_gates})
    return {"source": "dvc.yaml, dvc.lock, configs/*.yaml, reports/, .github/workflows/ (read at request time)",
            "stages": stages, "edges": sorted(edges), "after_pipeline": _after_pipeline(gates)}
