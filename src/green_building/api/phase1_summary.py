"""Read-only Phase 1 summary for the /present page (served at /api/phase1/summary).

Every value is read from an existing artefact: reports/phase1/**, docs/*.md, dvc.yaml/dvc.lock,
configs/phase1.yaml, the unified tables (row counts from parquet metadata) and git. Nothing is computed
from models and nothing is written. A value that cannot be found is returned as None and its name is
added to `not_available`; a TODO field in a doc is returned as "Pending" and listed in `pending`.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from functools import lru_cache
from typing import Any

import yaml

from src.green_building.runtime_files import repo_path
from src.green_building.config import ROOT, load_config, path

SECTION_KEYS = ["header", "acquisition", "exploration", "features", "models", "git", "dvc", "tracking", "open_items"]
CHECKLIST = [  # (key, label, section anchor)
    ("acquisition", "Dataset acquisition / approval", "acquisition"),
    ("exploration", "Data exploration", "exploration"),
    ("features", "Feature engineering", "features"),
    ("baselines", "Baseline models", "models"),
    ("git", "Git repository", "git"),
    ("dvc", "DVC dataset versioning", "dvc"),
    ("tracking", "Experiment tracking", "tracking"),
    ("evaluation", "Initial model evaluation", "models"),
]
JUNIT = "reports/phase1/tests/junit.xml"


class _Ctx:
    """Collects not-available and pending values while the summary is built."""

    def __init__(self) -> None:
        self.not_available: list[str] = []
        self.pending: list[str] = []

    def na(self, name: str) -> None:
        if name not in self.not_available:
            self.not_available.append(name)

    def json(self, rel: str) -> dict:
        p = repo_path(rel)
        if not p.exists():
            self.na(rel)
            return {}
        return json.loads(p.read_text(encoding="utf-8"))

    def text(self, rel: str) -> str:
        p = repo_path(rel)
        if not p.exists():
            self.na(rel)
            return ""
        return p.read_text(encoding="utf-8")


# ------------------------------------------------------------------ markdown helpers
def md_section(md: str, heading: str) -> str:
    """Body under the first heading whose text starts with `heading`, up to the next heading of the same or higher level."""
    lines = md.splitlines()
    for i, line in enumerate(lines):
        m = re.match(r"^(#+)\s+(.*)$", line)
        if m and m.group(2).strip().lower().startswith(heading.lower()):
            level, body = len(m.group(1)), []
            for nxt in lines[i + 1:]:
                n = re.match(r"^(#+)\s", nxt)
                if n and len(n.group(1)) <= level:
                    break
                body.append(nxt)
            return "\n".join(body).strip()
    return ""


def md_tables(text: str) -> list[list[list[str]]]:
    """All pipe tables in `text` as lists of rows (header first, separator row dropped)."""
    tables, cur = [], []
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("|") and s.endswith("|"):
            cells = [c.strip() for c in s.strip("|").split("|")]
            if not all(re.fullmatch(r":?-{3,}:?", c) for c in cells):
                cur.append(cells)
        elif cur:
            tables.append(cur)
            cur = []
    if cur:
        tables.append(cur)
    return tables


def md_bullets(text: str) -> list[str]:
    """Top-level '- ' bullets, continuation lines joined."""
    items: list[str] = []
    for line in text.splitlines():
        if re.match(r"^- ", line):
            items.append(line[2:].strip())
        elif items and line.startswith("  ") and line.strip():
            items[-1] += " " + line.strip()
        elif not line.strip() and items:
            continue
    return items


def _pending(value: str) -> bool:
    return "TODO" in value


# ------------------------------------------------------------------ git / CI
def _git(*args: str) -> str | None:
    try:
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return None


def _repo_slug() -> str | None:
    url = _git("remote", "get-url", "origin") or ""
    m = re.search(r"github\.com[:/](.+?)(?:\.git)?$", url)
    return m.group(1) if m else None


def _github(api_path: str) -> Any:
    """GitHub API GET with GITHUB_TOKEN; None when no token or on any error (repo is private)."""
    token = os.environ.get("GITHUB_TOKEN")
    if not token:
        return None
    req = urllib.request.Request(f"https://api.github.com{api_path}",
                                 headers={"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"})
    try:
        with urllib.request.urlopen(req, timeout=8) as r:
            return json.loads(r.read().decode())
    except Exception:
        return None


# ------------------------------------------------------------------ sections
def _header(c: _Ctx) -> dict:
    sha = _git("rev-parse", "HEAD")
    branch = _git("rev-parse", "--abbrev-ref", "HEAD")
    if not sha:
        c.na("git commit SHA")
    if not branch:
        c.na("git branch")
    return {"project": "AI-Based Green Building Assistant", "phase": "Phase 1",
            "branch": branch, "commit": sha, "commit_short": sha[:7] if sha else None,
            "commit_subject": _git("log", "-1", "--format=%s"),
            "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}


def _acquisition(c: _Ctx, cfg: dict) -> dict:
    card = c.text("docs/DATA_CARD.md")
    approval = {}
    for t in md_tables(md_section(card, "Approval")):
        for row in t[1:]:
            if len(row) >= 2:
                val = row[1].replace("**", "")
                if _pending(val):
                    c.pending.append(f"DATA_CARD: {row[0]}")
                    val = "Pending"
                approval[row[0]] = val
    if not approval:
        c.na("DATA_CARD approval table")
    src = {}
    for b in md_bullets(md_section(card, "Source and citation")):
        m = re.match(r"\*\*(.+?):\*\*\s*(.*)", b)
        if m:
            src[m.group(1)] = m.group(2)
    lic = md_section(card, "License")
    lic_pending = _pending(lic)  # listed once, via the approval table's license row
    ingest = c.json("reports/phase1/data/ingest.json")
    el = next((m for m in ingest.get("meters", []) if m.get("meter") == "electricity"), {})
    scope = {"buildings": ingest.get("buildings"), "sites": ingest.get("sites"),
             "meter_series": ingest.get("series_installed"),
             "time_start": el.get("time_start"), "time_end": el.get("time_end"), "hours": el.get("hours")}
    for k, v in scope.items():
        if v is None:
            c.na(f"scope.{k}")
    acq = {}
    for t in md_tables(md_section(card, "Acquisition")):
        for row in t[1:]:
            if len(row) >= 2 and row[0] not in ("Folder",):
                acq[row[0]] = row[1]
    return {"source": src, "license": lic, "license_pending": lic_pending, "approval": approval,
            "acquisition": acq, "scope": scope,
            "split": {k: {"start": v[0], "end": v[1]} for k, v in cfg["splits"].items()},
            "units": md_section(card, "Units")}


def _exploration(c: _Ctx) -> dict:
    rep = c.text("reports/phase1/eda_report.md")
    figures, heading = [], None
    for line in rep.splitlines():
        h = re.match(r"^##\s+(?:\d+\.\s*)?(.*)$", line)
        if h:
            heading = h.group(1).strip()
        m = re.match(r"^!\[(.*?)\]\((.+?)\)", line.strip())
        if m:
            rel = f"reports/phase1/{m.group(2)}"
            exists = repo_path(rel).exists()
            if not exists:
                c.na(rel)
            figures.append({"caption": heading, "alt": m.group(1), "url": "/" + rel, "exists": exists})
    summ = c.json("reports/phase1/eda_summary.json")
    meters = list(summ.get("installed_series_by_meter", {}))
    by_meter = [{"meter": m, "series": summ["installed_series_by_meter"].get(m),
                 "sites": summ.get("sites_by_meter", {}).get(m),
                 "observed_pct": summ.get("observed_pct_by_meter", {}).get(m),
                 "removed_by_cleaning_pct": summ.get("removed_by_bdg2_cleaning_pct", {}).get(m)} for m in meters]
    by_site = _availability_by_site(c)
    return {"report": "reports/phase1/eda_report.md", "generated": summ.get("generated"), "figures": figures,
            "availability_by_meter": by_meter, "availability_by_site": by_site,
            "buildings_per_site": summ.get("buildings_per_site")}


@lru_cache(maxsize=1)
def _site_meter_counts() -> dict | None:
    import pandas as pd
    p = path("unified") / "buildings.parquet"
    if not p.exists():
        return None
    b = pd.read_parquet(p)
    has = [col for col in b.columns if col.startswith("has_")]
    g = b.groupby("site_id")[has].sum().astype(int)
    g.columns = [col[4:] for col in has]
    return {"meters": list(g.columns), "rows": [{"site": s, **{m: int(v) for m, v in r.items()}} for s, r in g.iterrows()]}


def _availability_by_site(c: _Ctx) -> dict | None:
    out = _site_meter_counts()
    if out is None:
        c.na("data/processed/unified/buildings.parquet (availability by site)")
    return out


@lru_cache(maxsize=1)
def _row_counts() -> dict[str, int | None]:
    import pyarrow.dataset as pads
    u = path("unified")
    counts: dict[str, int | None] = {}
    for name in ["buildings.parquet", "meter_readings", "weather_hourly.parquet", "meter_availability.parquet",
                 "panel_hourly", "building_daily.parquet"]:
        p = u / name
        try:
            counts[name] = pads.dataset(str(p), format="parquet", partitioning="hive").count_rows() if p.exists() else None
        except Exception:
            counts[name] = None
    return counts


def _features(c: _Ctx) -> dict:
    arch = c.text("docs/phase1_architecture.md")
    counts = _row_counts()
    tables = []
    for b in md_bullets(md_section(arch, "Unified tables")):
        m = re.match(r"`([^`]+)`:\s*(.*)", b)
        if not m:
            continue
        name = m.group(1).split("/")[0]
        key = next((k for k in counts if k.split(".")[0] == name.split(".")[0]), None)
        rows = counts.get(key) if key else None
        if rows is None:
            c.na(f"row count {name}")
        tables.append({"table": m.group(1), "grain": m.group(2), "rows": rows})
    val = c.json("reports/phase1/data/validation.json")
    checks = val.get("checks", {})
    ingest = c.json("reports/phase1/data/ingest.json")
    removed_zero = {m["meter"]: m.get("removed_zero_readings") for m in ingest.get("meters", [])}
    card = c.text("docs/DATA_CARD.md")
    rules = md_bullets(md_section(card, "Hard rules"))
    dvc_yaml = yaml.safe_load((ROOT / "dvc.yaml").read_text()) if (ROOT / "dvc.yaml").exists() else {}
    param_stages = [s for s, d in (dvc_yaml.get("stages") or {}).items() if d.get("params")]
    names = _junit_names()
    leak_tests = [(n, ok) for n, ok in names if "never_uses_current_hour" in n or "excludes_target_hour" in n]
    missing_tests = [(n, ok) for n, ok in names if "missing_not_filled" in n]

    def chk(name):
        v = checks.get(name)
        if v is None:
            c.na(f"validation check {name}")
        return {"name": name, "passed": v.get("passed") if v else None}

    evidence = [
        {"rule": "Units are never summed", "evidence": [chk("panel_units_never_summed")]},
        {"rule": "Missing is never zero", "evidence": [chk("missing_not_zero_filled")] + [{"name": t, "passed": r} for t, r in missing_tests],
         "detail": {"zero_readings_removed_by_bdg2_cleaning": removed_zero}},
        {"rule": "No leakage", "evidence": [{"name": t, "passed": r} for t, r in leak_tests]
         or [{"name": "leakage unit tests (junit)", "passed": None}]},
        {"rule": "One config", "evidence": [{"name": "configs/phase1.yaml", "passed": (ROOT / "configs/phase1.yaml").exists()}],
         "detail": {"dvc_stages_reading_params": param_stages}},
    ]
    if not leak_tests:
        c.na("leakage test results (run pytest with --junitxml)")
    pred = c.json("reports/phase1/prediction/metrics.json")
    groups, top = {}, {}
    try:
        from src.green_building.models.prediction.train import CALENDAR, STATIC, WEATHER
    except Exception:
        CALENDAR, STATIC, WEATHER = [], [], []
        c.na("M2 feature group definitions")
    for h, hv in (pred.get("horizons") or {}).items():
        names = hv.get("feature_names", [])
        grp = {"target lags": [n for n in names if n.startswith("lag_")],
               "past rolling statistics": [n for n in names if n.startswith("roll_")],
               "weather (target hour)": [n for n in names if n in WEATHER or n.startswith("temp_")],
               "calendar": [n for n in names if n in CALENDAR],
               "static building metadata": [n for n in names if n in STATIC],
               "scale": [n for n in names if n == "log_scale"]}
        groups[h] = grp
        tf = hv.get("top_features")
        top[h] = (list(tf.items()) if isinstance(tf, dict) else tf)[:8] if tf else []
    return {"tables": tables, "validation_passed": val.get("passed"), "contracts": checks,
            "hard_rules": rules, "rule_evidence": evidence, "m2_feature_groups": groups, "m2_top_features": top}


def _limitations(c: _Ctx) -> dict[str, list[str]]:
    md = c.text("docs/MODEL_LIMITATIONS.md")
    return {k: md_bullets(md_section(md, k)) for k in ["efficiency", "prediction", "anomaly", "performance", "recommendations"]}


def _models(c: _Ctx) -> dict:
    lim = _limitations(c)
    eff = c.json("reports/phase1/efficiency/metrics.json")
    pred = c.json("reports/phase1/prediction/metrics.json")
    ano = c.json("reports/phase1/anomaly/metrics.json")
    perf = c.json("reports/phase1/performance/metrics.json")
    rec = c.json("reports/phase1/recommendations/summary.json")
    sens = c.json("reports/phase1/sensitivity/coverage_m1.json")
    m2 = {}
    for h, hv in (pred.get("horizons") or {}).items():
        t = (hv.get("splits") or {}).get("test", {})
        m2[h] = {k: t.get(k) for k in ("xgboost", "persistence", "seasonal_naive", "dummy", "buildings")}
        m2[h]["per_building"] = t.get("per_building")
        m2[h]["train_buildings"] = hv.get("train_buildings")
    return {
        "efficiency": {"meters": eff.get("meters"), "external": eff.get("external_validity_electricity"),
                       "note": eff.get("note"), "sensitivity": sens or None, "limitations": lim["efficiency"]},
        "prediction": {"horizons": m2, "rows_per_building": pred.get("rows_per_building"), "limitations": lim["prediction"]},
        "anomaly": {"detectors": ano.get("detectors"), "injection": ano.get("injection"),
                    "real_data": ano.get("real_data"), "method_note": ano.get("method_note"), "limitations": lim["anomaly"]},
        "performance": {"changepoint": perf.get("changepoint"), "rf": perf.get("random_forest_drivers"),
                        "limitations": lim["performance"]},
        "recommendations": {**rec, "limitations": lim["recommendations"]} if rec else {"limitations": lim["recommendations"]},
    }


def _junit_raw() -> dict | None:
    p = repo_path(str(JUNIT))
    if not p.exists():
        return None
    root = ET.parse(p).getroot()
    suite = root if root.tag == "testsuite" else root.find("testsuite")
    a = suite.attrib
    tests, fail, err, skip = (int(a.get(k, 0)) for k in ("tests", "failures", "errors", "skipped"))
    names = []
    for tc in suite.iter("testcase"):
        ok = tc.find("failure") is None and tc.find("error") is None and tc.find("skipped") is None
        names.append((f"{tc.get('classname')}::{tc.get('name')}", ok))
    return {"tests": tests, "passed": tests - fail - err - skip, "failed": fail, "errors": err, "skipped": skip,
            "timestamp": a.get("timestamp"), "seconds": float(a.get("time", 0)), "names": names}


def _junit_names() -> list[tuple[str, bool]]:
    j = _junit_raw()
    return j["names"] if j else []


def _git_section(c: _Ctx) -> dict:
    branch = _git("rev-parse", "--abbrev-ref", "HEAD")
    log = _git("log", "-10", "--format=%h%x09%ad%x09%s", "--date=short") or ""
    commits = [dict(zip(("sha", "date", "subject"), l.split("\t"))) for l in log.splitlines() if l]
    upstream = _git("rev-parse", "--abbrev-ref", "@{u}")
    ahead = behind = None
    if upstream:
        lr = _git("rev-list", "--left-right", "--count", f"{upstream}...HEAD")
        if lr:
            behind, ahead = (int(x) for x in lr.split())
    else:
        c.na("git upstream branch")
    dirty = len([l for l in (_git("status", "--porcelain", "--untracked-files=no") or "").splitlines() if l])
    j = _junit_raw()
    if j is None:
        c.na(f"test results ({JUNIT})")
    tests = {k: v for k, v in j.items() if k != "names"} if j else None
    ci_file = (ROOT / ".github/workflows/ci.yml").exists()
    slug, sha = _repo_slug(), _git("rev-parse", "HEAD")
    ci = {"configured": ci_file, "file": ".github/workflows/ci.yml" if ci_file else None, "run": None}
    pr = {"draft_file": "docs/PR_phase1_into_main.md" if (ROOT / "docs/PR_phase1_into_main.md").exists() else None, "github": None}
    if slug and sha:
        runs = _github(f"/repos/{slug}/actions/runs?head_sha={sha}&per_page=5")
        if runs and runs.get("workflow_runs"):
            r = runs["workflow_runs"][0]
            ci["run"] = {"status": r.get("status"), "conclusion": r.get("conclusion"), "url": r.get("html_url")}
        owner = slug.split("/")[0]
        prs = _github(f"/repos/{slug}/pulls?head={owner}:{branch}&state=all")
        if isinstance(prs, list):
            pr["github"] = [{"number": p["number"], "state": p["state"], "url": p["html_url"], "title": p["title"]} for p in prs] or []
    if ci_file and ci["run"] is None:
        c.na("CI run status (needs GITHUB_TOKEN; repository is private)")
    if pr["github"] is None:
        c.na("PR status on GitHub (needs GITHUB_TOKEN; repository is private)")
    return {"branch": branch, "upstream": upstream, "ahead": ahead, "behind": behind, "uncommitted_tracked_files": dirty,
            "remote": slug, "commits": commits, "tests": tests, "ci": ci, "pr": pr}


def _dvc(c: _Ctx) -> dict:
    y = yaml.safe_load((ROOT / "dvc.yaml").read_text()) if (ROOT / "dvc.yaml").exists() else {}
    lock = yaml.safe_load((ROOT / "dvc.lock").read_text()) if (ROOT / "dvc.lock").exists() else {}
    if not y:
        c.na("dvc.yaml")
    if not lock:
        c.na("dvc.lock")

    def paths(items):
        out = []
        for it in items or []:
            out.append(next(iter(it)) if isinstance(it, dict) else it)
        return out

    stages = []
    for name, d in (y.get("stages") or {}).items():
        stages.append({"name": name, "cmd": d.get("cmd"), "deps": paths(d.get("deps")),
                       "outs": paths(d.get("outs")) + paths(d.get("metrics")),
                       "locked": name in (lock.get("stages") or {})})
    edges = []
    for a in stages:
        for b in stages:
            if a is b:
                continue
            if any(dep == o or dep.startswith(o.rstrip("/") + "/") for o in a["outs"] for dep in b["deps"]):
                edges.append([a["name"], b["name"]])
    # transitive reduction: keep a->b only if b is not reachable from a through another stage
    succ: dict[str, set] = {}
    for a, b in edges:
        succ.setdefault(a, set()).add(b)

    def reach(start: str, skip: str) -> bool:
        seen, todo = set(), [n for n in succ.get(start, ()) if n != skip]
        while todo:
            n = todo.pop()
            if n == skip:
                return True
            if n not in seen:
                seen.add(n)
                todo += list(succ.get(n, ()))
        return False

    edges = [[a, b] for a, b in edges if not reach(a, b)]
    status_md = c.text("docs/DVC_STATUS.md")
    phase1 = md_section(status_md, "Phase 1 pipeline")
    legacy_txt = md_section(status_md, "Legacy")
    legacy = []
    for t in md_tables(legacy_txt):
        hdr = t[0]
        legacy += [dict(zip(hdr, r)) for r in t[1:]]
    if not phase1:
        c.na("docs/DVC_STATUS.md: Phase 1 pipeline section")
    return {"stages": stages, "edges": edges, "phase1_status": phase1, "legacy_pending": legacy,
            "remote": _dvc_remote_url()}


def _tracking(c: _Ctx) -> dict:
    tr = c.json("reports/phase1/tracking.json")
    try:
        from src.green_building.tracking.wandb_utils import REGISTRY, wandb_settings
        wb, reg = wandb_settings(), REGISTRY
    except Exception:
        wb, reg = {}, {}
        c.na("W&B settings")
    doc = c.text("docs/TRACKING.md")
    first = next((p.strip() for p in doc.split("\n\n")[1:] if p.strip() and not p.startswith("#")), "")
    if wb.get("entity") is None:
        c.pending.append("W&B team entity (tracking.wandb.entity)")
    return {"project": wb.get("project"), "entity": wb.get("entity"), "logged_project": tr.get("project"),
            "logged_at": tr.get("logged_at"), "logged_git_sha": tr.get("git_sha"),
            "runs": tr.get("runs"), "backfill": tr.get("backfill"),
            "registry": {k: f"wandb-registry-model/{v}:production" for k, v in reg.items()},
            "approval_note": first, "history": md_bullets(md_section(doc, "History"))}


def _open_items(c: _Ctx) -> dict:
    pr = c.text("docs/PR_phase1_into_main.md")
    oq = md_section(pr, "Open questions")
    questions, cur = [], None
    for line in oq.splitlines():
        m = re.match(r"^(\d+)\.\s+(.*)$", line)
        if m:
            cur = {"n": int(m.group(1)), "markdown": m.group(2)}
            questions.append(cur)
        elif cur is not None:
            cur["markdown"] += "\n" + line[3:] if line.startswith("   ") else "\n" + line
    checklist = []
    for line in md_section(pr, "Before merging").splitlines():
        m = re.match(r"^- \[( |x|X)\]\s+(.*)$", line)
        if m:
            checklist.append({"done": m.group(1).lower() == "x", "item": m.group(2)})
    if not questions:
        c.na("open questions (docs/PR_phase1_into_main.md)")
    if not checklist:
        c.na("before-merge checklist (docs/PR_phase1_into_main.md)")
    return {"source": "docs/PR_phase1_into_main.md", "open_questions": questions, "before_merge": checklist}


def _dvc_remote_url() -> str | None:
    """URL of the default DVC remote from the committed .dvc/config (never config.local, which holds credentials)."""
    import configparser
    cp = configparser.ConfigParser()
    try:
        cp.read(ROOT / ".dvc" / "config", encoding="utf-8")
        name = cp.get("core", "remote")
        return cp.get(f"'remote \"{name}\"'", "url")
    except (configparser.Error, OSError):
        return None


def _dvc_status(dvc: dict) -> tuple[str, str]:
    if not dvc["stages"]:
        return "Open", "no stages in dvc.yaml"
    unlocked = [st["name"] for st in dvc["stages"] if not st["locked"]]
    if unlocked:
        return "Open", "not in dvc.lock: " + ", ".join(unlocked)
    if "in sync" not in (dvc["phase1_status"] or "").lower():
        return "Open", f"all {len(dvc['stages'])} stages locked; remote status not recorded in DVC_STATUS.md"
    return "Done", "Phase 1 pipeline on DagsHub; legacy objects pending owners"


def _checklist(s: dict) -> list[dict]:
    acq, feat, models, git, dvc, tr = s["acquisition"], s["features"], s["models"], s["git"], s["dvc"], s["tracking"]
    ex = s["exploration"]
    status = {
        "acquisition": ("Open", "approval / license pending")
        if any(v == "Pending" for v in acq["approval"].values()) or acq["license_pending"] or not acq["approval"]
        else ("Done", "documented and approved"),
        "exploration": ("Done", f"{len(ex['figures'])} figures") if ex["figures"] and all(f["exists"] for f in ex["figures"])
        else ("Open", "EDA report or figures missing"),
        "features": ("Done", "all data contracts pass") if feat["validation_passed"] else ("Open", "data contracts not all passing"),
        "baselines": ("Done", "every model compared with a baseline")
        if all([(models["prediction"]["horizons"] or {}).get("1", {}).get("persistence"), (models["anomaly"]["injection"] or {}).get("hour_level"),
                models["performance"]["changepoint"], models["efficiency"]["external"]]) else ("Open", "baseline results missing"),
        "git": ("Done", f"{git['branch']} pushed") if git["upstream"] and git["ahead"] == 0
        else ("Open", "branch not pushed or ahead of remote"),
        "dvc": _dvc_status(dvc),
        "tracking": ("Done", "all runs logged to W&B; team entity pending")
        if tr["runs"] and all((r or {}).get("status") == "logged" for r in tr["runs"].values()) else ("Open", "runs not logged"),
        "evaluation": ("Done", "metrics for all four models + recommendations")
        if all([models["efficiency"]["meters"], models["prediction"]["horizons"], models["anomaly"]["injection"],
                models["performance"]["changepoint"], models["recommendations"].get("recommendations")]) else ("Open", "metrics missing"),
    }
    return [{"key": k, "label": label, "section": sec, "status": status[k][0], "detail": status[k][1]} for k, label, sec in CHECKLIST]


def build_summary() -> dict:
    c = _Ctx()
    cfg = load_config()
    s: dict[str, Any] = {"header": _header(c), "acquisition": _acquisition(c, cfg), "exploration": _exploration(c),
                         "features": _features(c), "models": _models(c), "git": _git_section(c), "dvc": _dvc(c),
                         "tracking": _tracking(c), "open_items": _open_items(c)}
    s["header"]["checklist"] = _checklist(s)
    s["not_available"] = c.not_available
    s["pending"] = sorted(set(c.pending))
    return s
