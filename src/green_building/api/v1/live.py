"""Live model tabs (/api/v1/live/*): replay 2017 data hour by hour as if live, with simulated drift, detection, verdict
and quick retrain. Owner: platform-live session. Stateless: the browser holds the clock and the drift settings and asks
for the next few hours; every response is recomputed from the request (src/green_building/live/)."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Optional, Literal

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from src.green_building.api.auth import require_api_key
from src.green_building.api.metrics import Gauge, record_ml_error, record_ml_prediction

router = APIRouter(prefix="/api/v1/live", tags=["live"])
LIVE_MODELS = ("m1", "m2", "m3", "m4")

DEFAULT = {"building_id": "Fox_assembly_Dixie", "meter": "electricity", "start": "2017-07-03T00:00",
           "drift": {"factors": [{"key": "equipment_added", "intensity": 40, "onset": "2017-07-06T00:00", "ramp_hours": 48,
                                  "mode": "timer"}]},
           "why": "A building with a reliable Model 4 weather card and a clear daily pattern. With this default drift (a pump "
                  "on a timer, phased in over 2 days) the verdict goes from OK to Medium to High within about 8 simulated "
                  "days, and a quick retrain learns the new pattern."}


class FactorIn(BaseModel):
    key: str = Field(..., description="drift factor, see GET /api/v1/live/factors")
    intensity: Optional[float] = Field(None, description="in the factor's unit; default from the catalogue")
    onset: Optional[str] = Field(None, description="local hour the drift starts, e.g. 2017-07-06T00:00")
    ramp_hours: int = Field(0, ge=0, description="hours to reach full strength; 0 = sudden")
    mode: Optional[str] = None


class DriftIn(BaseModel):
    factors: list[FactorIn] = Field(default_factory=list, max_length=6)
    seed: Optional[int] = Field(None, description="same seed + same settings = the same simulated drift")


class StepIn(BaseModel):
    model: str = Field("m2", description="m2 (prediction); m1, m3, m4 follow")
    building_id: str
    meter: str = "electricity"
    sim_time: str = Field(..., description="first hour to return, local time, e.g. 2017-07-03T00:00")
    hours: int = Field(6, ge=1, le=168)
    drift: Optional[DriftIn] = None
    candidate: Optional[str] = Field(None, description="a quick-retrain candidate id: forecasts from candidate_from on use it")
    candidate_from: Optional[str] = Field(None, description="first hour forecast by the candidate, e.g. 2017-07-12T05:00")


class RetrainIn(BaseModel):
    model: str = "m2"
    building_id: str
    meter: str = "electricity"
    latest: str = Field(..., description="the replay's current hour; the last 48 hours up to it are held out")
    drift: Optional[DriftIn] = None
    wait: bool = Field(False, description="true = run in this process and return the result (no job); always so on Vercel")


class FullRetrainIn(BaseModel):
    model: Literal["m2", "m3"] = Field("m2", description="m2: scripts/full_retrain.py (Prediction); m3: scripts/full_retrain_m3.py (Anomalies)")
    until: str = Field("2017-06-01", pattern=r"^2017-0[1-6]-\d{2}$", description="last day boundary included in the real-data training window")
    by: str = Field("live Prediction tab", min_length=1, max_length=120)
    dry_run: bool = Field(False, description="GitHub Actions worker only: --no-wandb trial; no W&B run, alias move or commit")


def _run(fn, *a):
    from src.green_building.live import step as S
    try:
        return fn(*a)
    except S.StepError as exc:
        raise HTTPException(exc.status, str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(503, f"{exc.filename or 'a data file'} is not available in this deployment".split("/")[-1]) from exc


@router.get("/factors")
def factors() -> dict:
    """The drift factor catalogue: group, data vs concept drift vs data quality, unit, range, default, modes."""
    from src.green_building.live import factors as F
    return {**F.catalog(), "default": DEFAULT,
            "urgency": [{"level": "OK", "when": "no alert"},
                        {"level": "Watch", "when": "inputs or behaviour changed, forecasts still within normal"},
                        {"level": "Medium", "when": "forecast error above this building's calibrated threshold now"},
                        {"level": "High", "when": "that for 72 hours (all four daily checkpoints), or error at least 2x the threshold"},
                        {"level": "Critical", "when": "the meter itself is failing (stuck, zeros, missing, dead), or error at least 3x the threshold"}]}


URGENCY = ["OK", "Watch", "Medium", "High", "Critical"]
METRIC_NAME = {"m1": "m1_efficiency", "m2": "m2_prediction", "m3": "m3_anomaly", "m4": "m4_performance"}   # Grafana board labels
# The latest verdict each live tab has seen, for Prometheus/Grafana alerts (deployment/monitoring/grafana/provisioning/alerting)
LIVE_DRIFT_LEVEL = Gauge("gba_live_drift_level", "Latest live-tab verdict: 0 OK, 1 Watch, 2 Medium, 3 High, 4 Critical",
                         ["model", "building_id", "meter", "simulated"])


def _publish_verdict(body: "StepIn", out: dict) -> None:
    v = out.get("verdict") or {}
    level = v.get("level")
    if level is None and v.get("urgency") in URGENCY:
        level = URGENCY.index(v["urgency"])
    if level is not None:
        sim = "yes" if body.drift and body.drift.factors else "no"
        LIVE_DRIFT_LEVEL.labels(body.model, body.building_id, body.meter, sim).set(level)


@router.post("/step", dependencies=[Depends(require_api_key)])
def live_step(body: StepIn) -> dict:
    """The next replay window for one of the four models, including its model-specific inference and verdict."""
    from src.green_building.live import step as S
    if body.model not in LIVE_MODELS:
        raise HTTPException(422, f"model must be one of {', '.join(LIVE_MODELS)}")
    t0 = time.perf_counter()
    name = METRIC_NAME[body.model]
    try:   # every live-tab model run counts on the Grafana "ML Application & Model Inference" board (horizon "live")
        out = _run(S.step, body.building_id, body.meter, body.sim_time, body.hours, body.drift.model_dump() if body.drift else None,
                   body.model, body.candidate, body.candidate_from)
    except Exception as exc:
        record_ml_prediction(name, "live", time.perf_counter() - t0, success=False)
        record_ml_error(name, type(exc).__name__)
        raise
    record_ml_prediction(name, "live", time.perf_counter() - t0, success=True)
    out["seconds"] = round(time.perf_counter() - t0, 2)
    _publish_verdict(body, out)
    return out


# ------------------------------------------------------------------ quick retrain: a real script, its progress visible
ROOT = Path(__file__).resolve().parents[4]
SCRIPT = "scripts/quick_retrain.py"
JOBS: dict[str, dict] = {}            # job id -> {status, command, log, result, error}; this server process only
MAX_JOBS = 20
FULL_JOB_LOCK = threading.Lock()


def _command(body: RetrainIn, drift_file: Optional[Path], out_file: Path) -> list[str]:
    cmd = [sys.executable, "-u", SCRIPT, "--model", body.model, "--building", body.building_id, "--meter", body.meter,
           "--latest", body.latest, "--out", str(out_file)]
    return cmd + (["--drift", str(drift_file)] if drift_file else [])


def _shown(cmd: list[str]) -> str:
    """The command as typed in a terminal (python, not the full interpreter path; temp files by name only)."""
    shown = ["python", *cmd[2:]]
    return " ".join(Path(x).name if x.startswith(tempfile.gettempdir()) else x for x in shown)


def _watch(job_id: str, proc: subprocess.Popen, out_file: Path, tmp: Path) -> None:
    job = JOBS[job_id]
    for line in proc.stdout:                       # each line: to the server terminal and to the page
        line = line.rstrip("\n")
        print(line, flush=True)
        job["log"].append(line)
    proc.wait()
    try:
        res = json.loads(out_file.read_text(encoding="utf-8")) if out_file.exists() else None
    except ValueError:
        res = None
    if proc.returncode == 0 and res and "error" not in res:
        job.update(status="done", result=res)
        if job.get("kind") == "full" and res.get("promoted"):
            # The just-promoted files are local version-history artifacts. Clear any v0 cache and
            # use the production history for this running app process; never load a candidate alias.
            try:
                from src.green_building.serving import registry
                os.environ["GBA_MODEL_SOURCE"] = "history"
                registry.reset()
                job["serving"] = "The running app now serves the promoted production version from model history."
            except Exception as exc:  # noqa: BLE001 - the promotion stands; surface the serving refresh separately
                job["serving_error"] = f"The alias moved, but model cache refresh failed: {type(exc).__name__}: {exc}"
    else:
        job.update(status="failed", error=(res or {}).get("error") or (job["log"][-1] if job["log"] else f"exit code {proc.returncode}"),
                   error_status=(res or {}).get("status", 500))
    for f in tmp.glob("*"):
        f.unlink(missing_ok=True)
    tmp.rmdir()


@router.post("/retrain", dependencies=[Depends(require_api_key)])
def live_retrain(body: RetrainIn) -> dict:
    """Quick retrain of Model 2 or Model 3 for this building and meter on its recent (drifted) data; a candidate only.

    Starts `python scripts/quick_retrain.py ...` as a separate process and returns a job id at once; the script's lines
    are printed in the server terminal and returned by GET /retrain/{job_id}. With wait=true (and always on Vercel,
    where a function cannot keep a process running after it answers) it runs here and returns the result."""
    if body.model not in ("m2", "m3"):
        raise HTTPException(422, "quick retrain is available for m2 and m3 only")
    drift = body.drift.model_dump() if body.drift else None
    if body.wait or os.environ.get("VERCEL"):
        from src.green_building.live import anomaly as A
        from src.green_building.live import retrain as R
        lines: list[str] = []

        def log(msg: str) -> None:
            line = f"[quick_retrain {time.strftime('%H:%M:%S')}] {msg}"
            print(line, flush=True)
            lines.append(line)
        log(f"in-process quick retrain --model {body.model} --building {body.building_id} --meter {body.meter} --latest {body.latest}")
        fn = (lambda *a: R.quick_retrain(*a, log=log)) if body.model == "m2" else A.quick_retrain
        res = _run(fn, body.building_id, body.meter, body.latest, drift)
        return {"job_id": None, "status": "done", "command": "in-process (no separate script on this deployment)", "log": lines, "result": res}
    tmp = Path(tempfile.mkdtemp(prefix="gba_retrain_"))
    drift_file = None
    if drift:
        drift_file = tmp / "drift.json"
        drift_file.write_text(json.dumps(drift), encoding="utf-8")
    out_file = tmp / "result.json"
    cmd = _command(body, drift_file, out_file)
    job_id = uuid.uuid4().hex
    shown = _shown(cmd)
    print(f"\n$ {shown}", flush=True)
    env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}
    proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                            errors="replace", env=env)
    JOBS[job_id] = {"job_id": job_id, "status": "running", "command": shown, "started": time.time(), "log": [], "result": None, "error": None}
    for old in sorted(JOBS, key=lambda k: JOBS[k]["started"])[:-MAX_JOBS]:
        if JOBS[old]["status"] != "running":
            del JOBS[old]
    threading.Thread(target=_watch, args=(job_id, proc, out_file, tmp), daemon=True, name=f"retrain-{job_id[:8]}").start()
    return {"job_id": job_id, "status": "running", "command": shown, "log": [], "result": None}


@router.get("/retrain/{job_id}")
def live_retrain_job(job_id: str, since: int = 0) -> dict:
    """A quick-retrain job: status (running/done/failed), the script's output lines from `since`, and the result."""
    job = JOBS.get(job_id)
    if job is None:
        raise HTTPException(404, "no such retrain job on this server (jobs live in the server process only)")
    return {**{k: v for k, v in job.items() if k != "log"}, "log": job["log"][max(0, since):], "lines": len(job["log"]),
            "seconds": round(time.time() - job["started"], 1)}


@router.post("/full-retrain", dependencies=[Depends(require_api_key)])
def live_full_retrain(body: FullRetrainIn) -> dict:
    """Retrain Model 2 or Model 3 on real recent data, log a candidate to W&B, and promote only after gates pass.
    Locally: a separate process on this server. On Vercel: a GitHub Actions run (live/remote_retrain.py)."""
    from src.green_building.live import remote_retrain as RR
    if RR.enabled():
        try:
            return RR.start(body.model, dry_run=body.dry_run)
        except RR.RemoteError as exc:
            raise HTTPException(exc.status, exc.detail) from None
    with FULL_JOB_LOCK:
        if any(j.get("kind") == "full" and j["status"] == "running" for j in JOBS.values()):
            raise HTTPException(409, "A full retrain is already running on this server.")
        tmp = Path(tempfile.mkdtemp(prefix="gba_full_retrain_"))
        out_file = tmp / "result.json"
        cmd = ([sys.executable, "-u", "scripts/full_retrain_m3.py", "--by", body.by, "--out", str(out_file)] if body.model == "m3" else
               [sys.executable, "-u", "scripts/full_retrain.py", "--until", body.until, "--by", body.by, "--out", str(out_file)])
        shown = _shown(cmd)
        print(f"\n$ {shown}", flush=True)
        env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}
        try:
            proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                                    errors="replace", env=env)
        except OSError as exc:
            tmp.rmdir()
            raise HTTPException(503, f"Could not start the full-retrain worker: {exc}") from exc
        job_id = uuid.uuid4().hex
        JOBS[job_id] = {"job_id": job_id, "kind": "full", "status": "running", "command": shown,
                        "started": time.time(), "log": [], "result": None, "error": None}
    threading.Thread(target=_watch, args=(job_id, proc, out_file, tmp), daemon=True,
                     name=f"full-retrain-{job_id[:8]}").start()
    return {"job_id": job_id, "status": "running", "command": shown, "log": [], "result": None}


@router.get("/full-retrain/{job_id}")
def live_full_retrain_job(job_id: str, since: int = 0) -> dict:
    from src.green_building.live import remote_retrain as RR
    if job_id.startswith("gh-"):                   # a GitHub Actions run started from the deployed site
        try:
            return RR.status(job_id)
        except RR.RemoteError as exc:
            raise HTTPException(exc.status, exc.detail) from None
    job = JOBS.get(job_id)
    if job is None or job.get("kind") != "full":
        raise HTTPException(404, "no such full-retrain job on this server")
    return {**{k: v for k, v in job.items() if k != "log"}, "log": job["log"][max(0, since):],
            "lines": len(job["log"]), "seconds": round(time.time() - job["started"], 1)}


# ------------------------------------------------------------------ Recommendations tab (read-only, stored results)
REC_FIELDS = ["building_id", "action_id", "action", "description", "reason", "evidence", "triggered_by", "models", "priority_score",
              "severity", "energy_by_meter", "energy_share_of_meter_use", "evidence_count", "confidence", "score_basis",
              "requires_capability_check", "rank"]


@router.get("/recommendations")
def recommendations(building_id: Optional[str] = None, meter: Optional[str] = None, severity: Optional[str] = None,
                    action: Optional[str] = None, model: Optional[str] = None, limit: int = 25) -> dict:
    """The stored recommendations (data/outputs/recommendations), ordered by priority, then by the energy at stake as a
    share of that meter's own annual use (unit-free), then by how many models agree. With a meter filter the second key
    is that meter's figure instead (ranked within the meter). Energy is per meter, in that meter's unit, never added or
    compared across meters. 479 recommendations share the top priority score; the portfolio list also shows the best
    one per action so one action cannot fill it."""
    import numpy as np

    from src.green_building.api import site
    app = site._app()
    r = app.recommendations().copy()
    total_all = len(r)
    if building_id:
        r = r[r["building_id"] == building_id]
    if severity:
        r = r[r["severity"] == severity]
    if action:
        r = r[r["action_id"] == action]
    if model:
        r = r[r["models"].apply(lambda ms: any(model in m for m in ms))]
    if meter:
        r = r[r["triggered_by"].apply(lambda ts: any((t or {}).get("meter") == meter for t in ts))]
    import json
    if "energy_by_meter" not in r:
        raise HTTPException(503, "the stored recommendations predate per-meter energy figures; re-run the recommendations stage")
    ebm = r["energy_by_meter"].apply(lambda v: json.loads(v) if isinstance(v, str) else (v if isinstance(v, list) else []))
    r = r.assign(energy_by_meter=ebm)
    if meter:   # rank within the meter: that meter's own figure, never another meter's
        key = ebm.apply(lambda xs: next((x["value"] for x in xs if x["meter"] == meter), -1.0))
        order = f"priority score, then the {meter} energy at stake (ranked within {meter} only), then number of models agreeing"
    else:
        key = r["energy_share_of_meter_use"].fillna(-1.0)
        order = ("priority score, then energy at stake as a share of that meter's own annual use (unit-free), "
                 "then number of models agreeing")
    r = r.assign(_e=key, _n=r["models"].apply(len)).sort_values(["priority_score", "_e", "_n"], ascending=False)
    top_priority = float(app.recommendations()["priority_score"].max())
    tied = int((app.recommendations()["priority_score"] == top_priority).sum())
    per_action = r.drop_duplicates("action_id") if not building_id else r.iloc[0:0]
    cols = [c for c in REC_FIELDS if c in r.columns]
    rows = r.head(int(np.clip(limit, 1, 200)))[cols]
    return app.clean({"total": len(r), "total_all": total_all, "rows": app.records(rows), "best_per_action": app.records(per_action[cols]),
                      "order": order,
                      "energy_note": ("Energy at stake is shown per meter, in that meter's own unit: kWh for electricity, kWh (converted) "
                                      "for chilled and hot water at the sites whose conversion was checked, and BDG2 native units "
                                      "otherwise. Different meters are never added or compared; each figure is ranked only "
                                      "against the same meter. It is the use above the expected level, not a savings estimate."),
                      "tie": {"top_priority": top_priority, "recommendations_at_top_priority": tied},
                      "facets": {"severity": r["severity"].value_counts().to_dict(),
                                 "action": r.drop_duplicates("action_id").set_index("action_id")["action"].to_dict()},
                      "summary": app._json(app.REPORTS / "recommendations" / "summary.json")})
