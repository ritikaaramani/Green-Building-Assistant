"""Pipeline tabs (/api/v1/platform/*): one read-only summary per MLOps checkpoint, built from committed reports.
Owner: platform-pipeline session.

Every number comes from a committed file (reports/, configs/, the version history); the explanations of what a check
or a test group protects against are written from the code that implements it (data/contracts.py, the test files'
docstrings). Nothing here trains, writes or calls W&B. A missing file returns 503 for that page only.
"""
from __future__ import annotations

import csv
import json
import logging
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException
from fastapi.responses import PlainTextResponse

from src.green_building import quality_gates
from src.green_building.config import ROOT
from src.green_building.runtime_files import repo_path

log = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1/platform", tags=["platform"])
METERS = ["electricity", "chilledwater", "steam", "hotwater", "gas", "water", "irrigation", "solar"]


def _file(rel: str) -> Path:
    p = repo_path(rel)
    if not p.exists():
        raise HTTPException(503, f"{rel} is not available in this deployment")
    return p


def _json(rel: str) -> Any:
    return json.loads(_file(rel).read_text(encoding="utf-8"))


# ------------------------------------------------------------------ data validation
# What each data contract in src/green_building/data/contracts.py checks, and what it protects the models from.
CHECKS: dict[str, tuple[str, str, str]] = {
    "buildings_unique": ("Buildings", "One row per building, and as many buildings as in the BDG2 metadata file.",
                         "A building counted twice, or lost while building the tables."),
    "weather_grid": ("Weather", "Every site has a row for every hour, with no duplicates, and every building's site has weather.",
                     "Hours with no weather row, which would put temperatures on the wrong hours."),
    "availability_grid": ("Meters", "One row per building and meter type, saying whether that meter exists.",
                          "Treating a meter a building does not have as a meter that reads nothing."),
    "panel_grid": ("Hourly table", "The building x hour table has exactly one row per building per hour.",
                   "Missing or doubled hours in the table every model reads."),
    "panel_units_never_summed": ("Units", "The hourly table keeps one column per meter and has no 'total' or 'consumption' column.",
                                 "Adding kWh of electricity to the native units of water or steam."),
    "missing_not_zero_filled": ("Missing data", "The hourly table has exactly as many empty electricity hours as the raw readings.",
                                "Filling a broken meter's gaps with zeros, which would look like a building using no energy."),
    "daily_grid": ("Daily totals", "One row per building per day, and a daily total only where at least 20 of 24 hours were read.",
                   "Daily totals built from a few hours, which would look like very low use."),
    "matches_bdg2_integrated_reference": ("Reference copy", "Every reading equals the team's earlier integrated BDG2 file, row for row.",
                                          "A silent change in the data while it was rebuilt."),
}
READINGS = ("Readings", "Rows = buildings x hours, no duplicate building-hour, no negative values, status flags agree with values.",
            "Gaps, duplicates or impossible negative readings reaching the models.")
NUMBERS = ("rows", "buildings", "sites", "hours", "metadata_rows", "expected_rows", "duplicate_keys", "negative_values",
           "missing_pct", "installed_series", "days", "mismatches", "panel_electricity_nulls", "readings_electricity_nulls")


@router.get("/validation")
def validation() -> dict:
    v = _json("reports/phase1/data/validation.json")
    checks = []
    for k, c in v["checks"].items():
        if k.startswith("readings_"):
            name, what, protects = f"{READINGS[0]}: {k.split('_', 1)[1]}", READINGS[1], READINGS[2]
        else:
            name, what, protects = CHECKS.get(k, (k.replace("_", " "), "", ""))
        checks.append({"id": k, "name": name, "what": what, "protects": protects, "passed": bool(c.get("passed")),
                       "numbers": [[n.replace("_", " "), c[n]] for n in NUMBERS if n in c]})
    return {"generated": v.get("generated"), "passed": bool(v.get("passed")), "total": len(checks),
            "passed_count": sum(c["passed"] for c in checks), "checks": checks, "dead_meters": _dead_meters(),
            "source": "reports/phase1/data/validation.json"}


def _dead_meters() -> dict | None:
    try:
        p = _file("reports/phase3/dead_meters.csv")
    except HTTPException:
        return None
    by: dict[tuple[str, str], dict] = defaultdict(lambda: {"series": 0, "with_dead_week": 0, "dead_all_year": 0,
                                                           "no_reading_all_year": 0})
    with p.open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            d = by[(r["meter"], r["year"])]
            d["series"] += 1
            d["with_dead_week"] += int(r["dead_weeks"] or 0) > 0
            d["dead_all_year"] += r["dead_all_year"] == "True"
            d["no_reading_all_year"] += r["no_reading_all_year"] == "True"
    rows = [{"meter": m, "year": int(y), **d} for (m, y), d in by.items()]
    rows.sort(key=lambda r: (r["year"], METERS.index(r["meter"]) if r["meter"] in METERS else 99))
    totals = {str(y): {k: sum(r[k] for r in rows if r["year"] == y) for k in ("series", "with_dead_week", "dead_all_year")}
              for y in sorted({r["year"] for r in rows})}
    return {"rule": "a week is dead when at least 152 of its 168 hours are zero or missing", "rows": rows,
            "totals": totals, "source": "reports/phase3/dead_meters.csv"}


# ------------------------------------------------------------------ model testing
# Test groups: which files belong to each and what passing them proves (from the test files' docstrings).
# A pattern ending in ".py" matches that file only; any other pattern is a path prefix.
TEST_GROUPS: list[tuple[str, str, str, tuple[str, ...]]] = [
    ("data", "Data cleaning and features",
     "The cleaning, the feature code and the time splits do what they claim: no look-ahead into the future, "
     "train / validation / test kept apart, missing hours not filled with zeros.",
     ("tests/test_data.py", "tests/unit/test_bdg2_cleaning.py", "tests/unit/test_feature_engineering_bdg2.py",
      "tests/unit/test_anomaly_features.py", "tests/unit/test_phase1_core.py")),
    ("models", "Model level",
     "Each of the four models loads, reproduces its own stored outputs, gives values in a sensible range and beats its "
     "simple baseline, on a small synthetic copy of the data and on the real saved models.",
     ("tests/models/", "tests/integration/", "tests/unit/test_model_entry_points.py", "tests/unit/test_energy_analysis.py",
      "tests/unit/test_recommendations.py", "tests/unit/test_model2_", "tests/unit/test_prediction_nmbe.py")),
    ("parity", "Training-serving parity",
     "The live API gives the same forecasts and anomaly scores as the stored pipeline outputs, for electricity and "
     "every other meter, so what is served is what was evaluated.",
     ("tests/smoke/test_v1_inference.py", "tests/smoke/test_v1_meters.py", "tests/unit/test_monitoring_check.py")),
    ("gates", "Quality gates",
     "Every gate passes on the committed metrics, and every gate fails when a metric is made worse on a copy, so a "
     "weaker model cannot be promoted without the gate noticing.",
     ("tests/gates/",)),
    ("api", "API and requests",
     "Bad requests are refused with a clear message (wrong ranges, gaps, duplicates, readings from the future), "
     "protected routes need the key, and logs never carry request bodies or secrets.",
     ("tests/unit/test_v1_", "tests/unit/test_api_", "tests/unit/test_demo_auth.py", "tests/smoke/test_phase1_smoke.py",
      "tests/smoke/test_site_", "tests/unit/test_site_inventory.py", "tests/unit/test_mlops_api.py",
      "tests/unit/test_pipeline_map.py", "tests/unit/test_platform", "tests/smoke/test_platform")),
    ("versioning", "Registry, promotion and rollback",
     "A version is promoted only after its gates pass and only if it is not worse than production on the same rows; "
     "rollback goes back in one command; only the production alias is served; tests never touch the real registry.",
     ("tests/unit/test_promote", "tests/unit/test_versions.py", "tests/unit/test_registry",
      "tests/unit/test_retrain_gates.py", "tests/unit/test_champion_challenger.py", "tests/unit/test_log_version_to_wandb.py",
      "tests/unit/test_train_m2_version.py", "tests/unit/test_train_variant.py", "tests/unit/test_m1_versions.py",
      "tests/unit/test_versioning_demo_request.py")),
    ("monitoring", "Drift monitoring",
     "The drift measures react to a known, planted shift, the alert thresholds and actions follow their written "
     "rules, and dead meters are recognised.",
     ("tests/unit/test_drift", "tests/unit/test_monitoring_api.py", "tests/unit/test_energy_ranking.py",
      "tests/unit/test_simulate_drift.py")),
    ("live", "Live tabs",
     "Replaying 2017 hour by hour without drift gives back the real readings and the stored Model 2 forecasts; added "
     "drift is gradual and repeatable, missing readings stay missing, and the urgency verdict rises as drift grows; "
     "the API key is required, and a quick retrain is only ever a candidate, never production.",
     ("tests/unit/test_live", "tests/smoke/test_live")),
    ("tracking", "Tracking and documentation",
     "Charts reach W&B without breaking a run, the tracking log never carries a credential path, and every model "
     "card names the gates that really exist.",
     ("tests/unit/test_wandb_charts.py", "tests/unit/test_tracking_log.py", "tests/unit/test_mlflow_tracking.py",
      "tests/test_model_cards.py")),
    ("deploy", "Deployment",
     "The Vercel build fetches exactly the files dvc.lock names, data downloaded at start-up equals a local read, "
     "and a missing file gives a clear 503 instead of a crash.",
     ("tests/unit/test_deploy_vercel.py", "tests/unit/test_runtime_files.py", "tests/unit/test_remote_data.py",
      "tests/unit/test_app_missing_outputs.py")),
]


def group_of(file: str) -> str:
    for gid, _, _, pats in TEST_GROUPS:
        if any(file == p if p.endswith(".py") else file.startswith(p) for p in pats):
            return gid
    return "other"


@router.get("/tests")
def tests() -> dict:
    rel = "reports/phase1/tests/junit.xml"
    root = ET.parse(_file(rel)).getroot()
    suite = root if root.tag == "testsuite" else root.find("testsuite")
    groups = {g[0]: {"id": g[0], "title": g[1], "proves": g[2]} for g in TEST_GROUPS}
    groups["other"] = {"id": "other", "title": "Other", "proves": ""}
    for g in groups.values():
        g.update(tests=0, passed=0, failed=0, skipped=0, files=defaultdict(int))
    seen: set[str] = set()
    for t in suite.iter("testcase"):
        f = (t.get("file") or "").replace("\\", "/")
        seen.add(f)
        g = groups[group_of(f)]
        g["tests"] += 1
        g["files"][f] += 1
        if t.find("skipped") is not None:
            g["skipped"] += 1
        elif t.find("failure") is not None or t.find("error") is not None:
            g["failed"] += 1
        else:
            g["passed"] += 1
    out = []
    for g in groups.values():
        if g["tests"]:
            g["files"] = [{"file": k, "tests": v} for k, v in sorted(g["files"].items())]
            out.append(g)
    in_repo = sorted(p.relative_to(ROOT).as_posix() for p in (ROOT / "tests").rglob("test_*.py"))
    a = suite.attrib
    return {"run": {"tests": int(a.get("tests", 0)), "failures": int(a.get("failures", 0)), "errors": int(a.get("errors", 0)),
                    "skipped": int(a.get("skipped", 0)), "seconds": float(a.get("time", 0)), "timestamp": a.get("timestamp")},
            "groups": out, "not_in_this_run": [p for p in in_repo if p not in seen], "source": rel}


# ------------------------------------------------------------------ quality checks
MODEL_NAME = {"M1": "Model 1 · efficiency", "M2": "Model 2 · prediction", "M3": "Model 3 · anomalies",
              "M4": "Model 4 · performance", "M1_legacy": "Legacy CBECS Model 1"}


def _gate_row(r: quality_gates.GateResult, reason: str | None = None) -> dict:
    return {"id": r.id, "model": r.model, "meter": r.meter, "label": r.label, "value": r.value, "baseline": r.baseline,
            "baseline_label": r.baseline_label, "rule": r.rule, "passed": bool(r.passed),
            "beats_baseline": bool(r.beats_baseline), "within_tolerance": bool(r.within_tolerance), "reason": reason}


@router.get("/gates")
def gates() -> dict:
    try:
        cfg = quality_gates.load_config()
        res = quality_gates.evaluate_all()
        exc = quality_gates.evaluate_exceptions()
    except Exception as e:   # metric files missing in this deployment
        log.warning("platform gates: %s", e)
        raise HTTPException(503, "quality gate metrics are not available in this deployment")
    reasons = {k["id"]: k.get("reason") for k in cfg.get("known_exceptions", [])}
    return {"tolerance_relative": cfg.get("tolerance_relative"), "reference_commit": cfg.get("reference_commit"),
            "gates": [_gate_row(r) for r in res], "known_exceptions": [_gate_row(r, reasons.get(r.id)) for r in exc],
            "models": MODEL_NAME, "source": "configs/quality_gates.yaml"}


# ------------------------------------------------------------------ experiment tracking
@router.get("/tracking")
def tracking() -> dict:
    t = _json("reports/phase1/tracking.json")
    fields = ("run_id", "url", "registry", "model_artifact", "charts", "plots", "status")
    runs = [{"name": k, **{f: v.get(f) for f in fields}} for k, v in (t.get("runs") or {}).items()]
    try:
        tm = _json("reports/phase1/tracking_meters.json")
        meters = [{"name": k, **{f: v.get(f) for f in fields}} for k, v in tm.items() if isinstance(v, dict)]
    except HTTPException:
        meters = []
    project_url = next((r["url"].rsplit("/runs/", 1)[0] for r in (t.get("runs") or {}).values() if r.get("url")), None)
    return {"project": t.get("project"), "project_url": project_url, "logged_at": t.get("logged_at"), "runs": runs,
            "meter_runs": meters,
            "history": [{"tool": "MLflow", "where": "mlruns/ (local store) and tracking/track_model2_mlflow.py",
                         "what": "the original Model 2 runs"},
                        {"tool": "DVCLive", "where": "dvclive/ and legacy/dvclive/dvc.yaml", "what": "an earlier experiment"}],
            "source": "reports/phase1/tracking.json, reports/phase1/tracking_meters.json, docs/TRACKING.md"}


# ------------------------------------------------------------------ registry and versioning (the real retrains)
FOCUS = ("gba-prediction", "gba-anomaly", "gba-efficiency")
VERSION_FIELDS = ("label", "wandb_version", "aliases", "status", "trained_on", "wandb_run_id", "created_at", "promoted_at",
                  "promoted_by", "promotion_reason", "rollback_reason", "previous_version", "metrics")


def _fix(s: Any) -> Any:   # the history file carries one double-encoded section sign
    return s.replace("Â§", "§") if isinstance(s, str) else s


def _m3_tests() -> list[dict]:
    out = []
    base = repo_path("reports/phase3/versions/gba-anomaly")     # on Vercel: the runtime download, if it holds them
    for f in sorted(base.glob("v*/m3_electricity.json")):
        r = json.loads(f.read_text(encoding="utf-8"))
        same = r.get("comparison_same_rows") or {}
        out.append({"label": r.get("label"), "hours": r.get("scored_hours"),
                    "rows": [{"version": k, **{x: v.get(x) for x in ("precision", "recall", "f1", "flag_rate_clean_hours")}}
                             for k, v in same.items()],
                    "source": f"reports/phase3/versions/gba-anomaly/{f.parent.name}/m3_electricity.json"})
    return out


@router.get("/registry")
def registry() -> dict:
    h = _json("reports/phase3/model_versions.json")
    t = _json("reports/phase1/tracking.json")
    base = next((r["url"].rsplit("/runs/", 1)[0] for r in (t.get("runs") or {}).values() if r.get("url")), None)
    models = {}
    for m in FOCUS:
        vs = [{**{k: _fix(v.get(k)) for k in VERSION_FIELDS},
               "run_url": f"{base}/runs/{v['wandb_run_id']}" if base and v.get("wandb_run_id") else None}
              for v in h["versions"] if v.get("model") == m]
        ev = [{k: _fix(x) for k, x in e.items() if k != "git_sha"} for e in h["events"]
              if e.get("model") == m and e.get("action") != "backfill"]
        models[m] = {"versions": vs, "events": ev}
        if m == "gba-anomaly":   # injection test of each retrain: the version and v0 scored on the same hours
            models[m]["injection_tests"] = _m3_tests()
    prod = {v["model"]: v["label"] for v in h["versions"] if v.get("status") == "production"}
    return {"models": models, "production": prod, "collections": len({v["model"] for v in h["versions"]}),
            "records": len(h["versions"]), "wandb_project_url": base, "source": "reports/phase3/model_versions.json"}


# ------------------------------------------------------------------ linked documents (read-only, fixed allow-list)
# The pipeline pages link to the repo's docs and configs. Only these files are served, as plain text; no other path
# can be read through this route.
DOC_FILES = ("dvc.yaml", "dvc.lock", "docker-compose.yml", "deployment/docker/Dockerfile.api", "render.yaml", "vercel.json",
             ".github/workflows/ci.yml", ".github/workflows/cd.yml", "configs/quality_gates.yaml", "configs/retrain_gates.yaml")


def doc_allowed(rel: str) -> bool:
    if rel in DOC_FILES:
        return True
    parts = rel.split("/")
    return (".." not in parts and rel.endswith(".md") and len(parts) in (2, 3) and parts[0] == "docs"
            and (len(parts) == 2 or parts[1] == "model_cards"))


@router.get("/file", response_class=PlainTextResponse)
def doc_file(path: str) -> PlainTextResponse:
    rel = path.strip().lstrip("/")
    if not doc_allowed(rel):
        raise HTTPException(404, "not a linked document")
    f = ROOT / rel
    if not f.is_file():
        raise HTTPException(503, f"{rel} is not available in this deployment")
    return PlainTextResponse(f.read_text(encoding="utf-8"), media_type="text/plain; charset=utf-8")


# ------------------------------------------------------------------ building coverage (the Building dropdown)
@router.get("/coverage")
def coverage() -> dict:
    """Which buildings have all four model outputs on at least one meter, and which meters lack which output
    (reports/platform/building_coverage.json, written by scripts/building_coverage.py)."""
    return _json("reports/platform/building_coverage.json")
