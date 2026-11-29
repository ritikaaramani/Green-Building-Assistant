"""Full retrain from the deployed site: the Vercel function hands the job to GitHub Actions.

A Vercel function cannot run a 7-30 minute training job, keep a process alive after it answers, or hold the
training data and 1 GB of detectors. So on Vercel, POST /api/v1/live/full-retrain creates a git tag

    full-retrain/<m2|m3>/<real|dry>/<job id>/<branch>

on the head of the deployed branch (GitHub REST API, token GBA_GITHUB_TOKEN). The tag starts
.github/workflows/full-retrain.yml on a GitHub-hosted runner, which pulls the data from DagsHub, runs the same
scripts/full_retrain.py or scripts/full_retrain_m3.py as the laptop button (W&B logging, quality gates, champion vs
challenger, promotion), commits the version record to the branch and deletes the tag. Vercel redeploys on that
commit. GET /api/v1/live/full-retrain/<job id> reads the run's progress from the GitHub API, and its result file
(the run's `full-retrain-result` artifact) when it has finished. Nothing is stored in the function: the job id names
the tag, and the tag names the run.

Env (Vercel project settings; never in the repository):
  GBA_GITHUB_TOKEN   fine-grained token for this repository: Contents read/write (create the tag), Actions read
  GBA_GITHUB_REPO    owner/name; default VERCEL_GIT_REPO_OWNER/VERCEL_GIT_REPO_SLUG (set by Vercel)
  GBA_RETRAIN_BRANCH branch to retrain from and commit to; default VERCEL_GIT_COMMIT_REF, else platform-live
"""
from __future__ import annotations

import calendar
import io
import json
import os
import re
import time
import urllib.error
import urllib.request
import uuid
import zipfile
from typing import Optional

API = "https://api.github.com"
WORKFLOW = "full-retrain.yml"
TAG_PREFIX = "full-retrain"
ARTIFACT = "full-retrain-result"
POLL_SECONDS = 10           # the page polls this often (GitHub API: 5,000 requests per hour per token)
TIMEOUT_S = 20
JOB_RE = re.compile(r"^gh-(m2|m3)-(real|dry)-([0-9a-f]{12})-([A-Za-z0-9._-]{1,100})$")


class RemoteError(Exception):
    def __init__(self, status: int, detail: str):
        super().__init__(detail)
        self.status, self.detail = status, detail


def enabled() -> bool:
    """True on Vercel (or with GBA_REMOTE_RETRAIN=1): full retrains go to GitHub Actions instead of a local process."""
    return bool(os.environ.get("VERCEL")) or os.environ.get("GBA_REMOTE_RETRAIN") == "1"


def repo() -> str:
    r = os.environ.get("GBA_GITHUB_REPO", "").strip()
    if not r and os.environ.get("VERCEL_GIT_REPO_OWNER") and os.environ.get("VERCEL_GIT_REPO_SLUG"):
        r = f"{os.environ['VERCEL_GIT_REPO_OWNER']}/{os.environ['VERCEL_GIT_REPO_SLUG']}"
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", r):
        raise RemoteError(503, "The GitHub repository is not known: set GBA_GITHUB_REPO (owner/name) in the Vercel project.")
    return r


def branch() -> str:
    b = (os.environ.get("GBA_RETRAIN_BRANCH") or os.environ.get("VERCEL_GIT_COMMIT_REF") or "platform-live").strip()
    if not re.fullmatch(r"[A-Za-z0-9._-]{1,100}", b):
        raise RemoteError(503, f"branch {b!r} cannot be named in a retrain tag (letters, digits, '.', '_', '-' only)")
    return b


def _token() -> str:
    t = os.environ.get("GBA_GITHUB_TOKEN", "").strip()
    if not t:
        raise RemoteError(503, "Full retraining on the deployed site needs GBA_GITHUB_TOKEN (a GitHub token for this repository, "
                               "Contents read/write and Actions read) in the Vercel project settings.")
    return t


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *a, **k):   # artifact downloads redirect to storage that must not get the token
        return None


def _call(method: str, url: str, body: Optional[dict] = None, raw: bool = False):
    req = urllib.request.Request(url, method=method, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Authorization": f"Bearer {_token()}", "Accept": "application/vnd.github+json",
                                          "X-GitHub-Api-Version": "2022-11-28", "User-Agent": "gba-full-retrain"})
    opener = urllib.request.build_opener(_NoRedirect) if raw else urllib.request.build_opener()
    try:
        with opener.open(req, timeout=TIMEOUT_S) as r:
            data = r.read()
    except urllib.error.HTTPError as e:
        if raw and e.code in (301, 302, 303, 307, 308) and e.headers.get("Location"):
            with urllib.request.urlopen(e.headers["Location"], timeout=TIMEOUT_S) as r2:   # no token sent here
                return r2.read()
        detail = e.read().decode("utf-8", "replace")[:300]
        status = 503 if e.code in (401, 403) else (404 if e.code == 404 else 502)
        raise RemoteError(status, f"GitHub API {method} {url.replace(API, '')}: HTTP {e.code} {detail}") from None
    except (urllib.error.URLError, TimeoutError) as e:
        raise RemoteError(502, f"GitHub API not reachable: {e}") from None
    return data if raw else (json.loads(data) if data else {})


def tag_name(model: str, mode: str, job: str, br: str) -> str:
    return f"{TAG_PREFIX}/{model}/{mode}/{job}/{br}"


def parse_job(job_id: str) -> tuple[str, str, str, str]:
    m = JOB_RE.match(job_id)
    if not m:
        raise RemoteError(404, "not a full-retrain job id of the deployed site")
    return m.group(1), m.group(2), m.group(3), m.group(4)


def _runs(r: str) -> list[dict]:
    return _call("GET", f"{API}/repos/{r}/actions/workflows/{WORKFLOW}/runs?event=push&per_page=30").get("workflow_runs", [])


def start(model: str, dry_run: bool = False) -> dict:
    """Create the tag that starts the workflow; 409 when a full retrain is already queued or running."""
    r, br = repo(), branch()
    busy = [x for x in _runs(r) if x.get("status") in ("queued", "in_progress", "waiting", "pending", "requested")]
    if busy:
        raise RemoteError(409, f"A full retrain is already running on GitHub Actions: {busy[0].get('html_url')}")
    head = _call("GET", f"{API}/repos/{r}/git/ref/heads/{br}")["object"]["sha"]
    mode, job = ("dry" if dry_run else "real"), uuid.uuid4().hex[:12]
    tag = tag_name(model, mode, job, br)
    _call("POST", f"{API}/repos/{r}/git/refs", {"ref": f"refs/tags/{tag}", "sha": head})
    script = "scripts/full_retrain_m3.py" if model == "m3" else "scripts/full_retrain.py --until 2017-06-01"
    return {"job_id": f"gh-{model}-{mode}-{job}-{br}", "status": "running", "worker": "github-actions",
            "command": f"python {script}{' --no-wandb' if dry_run else ''}   (GitHub Actions, branch {br} at {head[:7]})",
            "log": [f"Started on GitHub Actions: tag {tag} on {br} ({head[:7]}). The runner starts in about a minute, pulls the "
                    "data from DagsHub and then trains; the page checks every few seconds."],
            "replace_log": True, "poll_seconds": POLL_SECONDS, "result": None}


def _result(r: str, run_id: int) -> Optional[dict]:
    arts = _call("GET", f"{API}/repos/{r}/actions/runs/{run_id}/artifacts").get("artifacts", [])
    art = next((a for a in arts if a.get("name") == ARTIFACT and not a.get("expired")), None)
    if art is None:
        return None
    blob = _call("GET", f"{API}/repos/{r}/actions/artifacts/{art['id']}/zip", raw=True)
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        return json.loads(z.read("result.json")) if "result.json" in z.namelist() else None


def status(job_id: str) -> dict:
    """The run behind a job id: steps so far while it runs; the result (or the error) once it has finished."""
    model, mode, job, br = parse_job(job_id)
    r, tag = repo(), tag_name(model, mode, job, br)
    run = next((x for x in _runs(r) if x.get("head_branch") == tag), None)
    base = {"job_id": job_id, "kind": "full", "worker": "github-actions", "replace_log": True, "poll_seconds": POLL_SECONDS}
    if run is None:
        return {**base, "status": "running", "log": ["Waiting for GitHub Actions to pick up the run (usually under a minute)."]}
    lines = [f"GitHub Actions run: {run.get('html_url')}"]
    jobs = _call("GET", f"{API}/repos/{r}/actions/runs/{run['id']}/jobs").get("jobs", [])
    for j in jobs:
        for s in j.get("steps", []):
            mark = {"completed": "done" if s.get("conclusion") in ("success", "skipped") else s.get("conclusion")}.get(s.get("status"), s.get("status"))
            lines.append(f"  [{mark}] {s.get('name')}")
    started = run.get("run_started_at") or run.get("created_at")
    secs = None
    if started:
        secs = round(time.time() - calendar.timegm(time.strptime(started, "%Y-%m-%dT%H:%M:%SZ")), 0)
    base.update(run_url=run.get("html_url"), seconds=secs, log=lines)
    if run.get("status") != "completed":
        return {**base, "status": "running"}
    res = None
    try:
        res = _result(r, run["id"])
    except (RemoteError, ValueError, zipfile.BadZipFile, KeyError) as exc:
        lines.append(f"  (result file not readable: {exc})")
    if run.get("conclusion") == "success" and res and "error" not in res:
        res["worker"] = "GitHub Actions"
        res["run_url"] = run.get("html_url")
        return {**base, "status": "done", "result": res,
                "serving": ("The version record was committed to the branch; Vercel redeploys on that commit and then serves the "
                            "production version." if res.get("promoted") and not res.get("dry_run") else None)}
    err = (res or {}).get("error") or f"The GitHub Actions run ended with '{run.get('conclusion')}'. Open the run for its log: {run.get('html_url')}"
    return {**base, "status": "failed", "error": err, "error_status": (res or {}).get("status", 500)}
