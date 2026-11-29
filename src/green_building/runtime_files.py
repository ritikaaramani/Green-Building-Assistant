"""Files the app reads, fetched at runtime instead of shipped in the Vercel function bundle.

A Vercel function is capped at 500 MB in total (code + dependencies + files). The data tables, models and reports
the API reads are therefore not in the bundle: the build step (deployment/vercel/fetch_data.py) writes
deployment/vercel/runtime_manifest.json and leaves the files out, and this module downloads them once per cold
start into a temp directory (RUNTIME_ROOT), checking every hash:

* DVC outputs (data/..., artifacts/...): the exact objects named in dvc.lock, from the DagsHub DVC remote (md5).
* Git files (reports/...): from DagsHub's mirror of this repo at the deployed commit (sha256 recorded at build).

Only active when the manifest exists (i.e. in a Vercel deployment) and GBA_ROOT is not set; everywhere else
(local, Docker, Render, tests) nothing changes and the repo files are read as before. While active, config.path()
and repo_path() point at RUNTIME_ROOT, so code reads the downloaded copies. The large tables stay remote and are
read per building by remote_data.py, as before.

Env: DAGSHUB_USER, DAGSHUB_TOKEN   credentials (same as remote_data.py)
     GBA_RUNTIME_FILES=0           ignore the manifest (read the bundle only)
     GBA_RUNTIME_ROOT              download directory (default: <tmp>/gba_runtime)
"""
from __future__ import annotations

import base64
import configparser
import gzip
import hashlib
import json
import logging
import os
import re
import tempfile
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from typing import Callable, Optional

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "deployment" / "vercel" / "runtime_manifest.json"
MOVED = ("data/", "artifacts/", "reports/")   # repo prefixes whose files come from the manifest when active
WORKERS = 16        # parallel DVC object downloads
GIT_WORKERS = 64    # parallel report-file downloads
TIMEOUT_S = 120
log = logging.getLogger("gba.runtime_files")


def active() -> bool:
    return MANIFEST.exists() and os.environ.get("GBA_RUNTIME_FILES", "").strip() != "0" and not os.environ.get("GBA_ROOT")


def runtime_root() -> Path:
    return Path(os.environ.get("GBA_RUNTIME_ROOT") or Path(tempfile.gettempdir()) / "gba_runtime")


def data_root() -> Path:
    """Base directory for the configured pipeline paths (config.path): RUNTIME_ROOT when active, else the repo."""
    return runtime_root() if active() else ROOT


def repo_path(rel: str) -> Path:
    """A repo-relative file that may have been moved out of the bundle (data/, artifacts/, reports/)."""
    rel = rel.replace("\\", "/").strip("/")
    if active() and (rel + "/").startswith(MOVED):
        return runtime_root() / rel
    return ROOT / rel


@lru_cache(maxsize=1)
def manifest() -> dict:
    return json.loads(MANIFEST.read_text(encoding="utf-8"))


# ------------------------------------------------------------------ fetching
def _auth() -> str:
    user, token = os.environ.get("DAGSHUB_USER"), os.environ.get("DAGSHUB_TOKEN")
    if not (user and token):
        raise RuntimeError("DAGSHUB_USER and DAGSHUB_TOKEN are needed to fetch the deployment's data files")
    return "Basic " + base64.b64encode(f"{user}:{token}".encode()).decode()


@lru_cache(maxsize=1)
def _repo_web() -> str:
    """https://dagshub.com/<owner>/<repo> from the DVC remote URL in .dvc/config."""
    cfg = configparser.ConfigParser()
    cfg.read(ROOT / ".dvc" / "config", encoding="utf-8")
    url = cfg.get(f"'remote \"{cfg.get('core', 'remote')}\"'", "url").rstrip("/")
    if not re.match(r"^https://dagshub\.com/[^/]+/[^/]+\.dvc$", url):
        raise RuntimeError("runtime files need a DagsHub DVC remote (https://dagshub.com/<owner>/<repo>.dvc)")
    return url[: -len(".dvc")]


def _http_get(url: str) -> bytes:
    """GET with gzip transfer encoding (DagsHub honours it: drift_results.json 15.1 -> 1.35 MB on the wire)."""
    req = urllib.request.Request(url, headers={"Authorization": _auth(), "Accept-Encoding": "gzip"})
    with urllib.request.urlopen(req, timeout=TIMEOUT_S) as r:
        body = r.read()
        return gzip.decompress(body) if (r.headers.get("Content-Encoding") or "").lower() == "gzip" else body


def fetch_dvc(md5: str) -> bytes:
    return _http_get(f"{_repo_web()}.dvc/files/md5/{md5[:2]}/{md5[2:]}")


def fetch_git(path: str, refs: list[str]) -> bytes:
    last: Optional[Exception] = None
    for ref in refs:
        try:
            return _http_get(f"{_repo_web()}/raw/{ref}/{urllib.request.quote(path)}")
        except urllib.error.HTTPError as exc:  # commit not mirrored yet -> try the branch
            last = exc
    raise FileNotFoundError(f"{path} not found on the DagsHub mirror at {refs}: {last}")


def _one(entry: dict, refs: list[str], root: Path, get_dvc: Callable, get_git: Callable) -> int:
    target = root / entry["path"]
    if target.exists():
        return 0
    if "md5" in entry:
        body = get_dvc(entry["md5"])
        if hashlib.md5(body).hexdigest() != entry["md5"]:
            raise OSError(f"md5 mismatch for {entry['path']}")
    else:
        body = get_git(entry["path"], refs)
        if hashlib.sha256(body).hexdigest() != entry["sha256"]:
            raise OSError(f"sha256 mismatch for {entry['path']} (the mirror does not have the deployed version yet)")
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f"{target.name}.{os.getpid()}.{threading.get_ident()}.part")
    try:
        tmp.write_bytes(body)
        tmp.replace(target)
    finally:
        tmp.unlink(missing_ok=True)       # a failed write (e.g. a full disk) leaves no partial file behind
    return len(body)


def disk_report(base: Optional[Path] = None) -> str:
    """Free space of the temp disk and its largest top-level entries (logged when a download fails)."""
    import shutil
    base = base or Path(tempfile.gettempdir())
    try:
        u = shutil.disk_usage(base)
        sizes = []
        for e in base.iterdir():
            try:
                n = e.stat().st_size if e.is_file() else sum(f.stat().st_size for f in e.rglob("*") if f.is_file())
            except OSError:
                n = -1
            sizes.append((n, e.name))
        top = ", ".join(f"{name} {n / 1e6:.0f} MB" for n, name in sorted(sizes, reverse=True)[:8])
        return f"{base}: {u.free / 1e6:.0f} MB free of {u.total / 1e6:.0f} MB; largest: {top or 'empty'}"
    except OSError as exc:
        return f"{base}: disk report failed: {exc}"


def download_all(man: Optional[dict] = None, root: Optional[Path] = None, get_dvc: Callable = fetch_dvc,
                 get_git: Callable = fetch_git) -> dict:
    """Download every manifest file that is not in `root` yet (hash-checked, atomic). Returns counts and timing."""
    man, root = man or manifest(), root or runtime_root()
    refs = [r for r in (man.get("commit"), man.get("ref")) if r]
    entries = list(man.get("dvc", [])) + list(man.get("git", []))
    t0 = time.time()

    def one(e: dict):
        try:
            return _one(e, refs, root, get_dvc, get_git), None
        except Exception as exc:  # collected: a git (report) file is optional, a DVC file is not
            return 0, (e, exc)

    # two pools at once: few large DVC objects (bandwidth-bound), many small report files (latency-bound: DagsHub's
    # raw endpoint takes ~3 s per file, so 159 files need many requests in flight)
    dvc = [e for e in entries if "md5" in e]
    git = [e for e in entries if "md5" not in e]
    with ThreadPoolExecutor(WORKERS) as ex_d, ThreadPoolExecutor(GIT_WORKERS) as ex_g:
        fd, fg = ex_d.map(one, dvc), ex_g.map(one, git)
        done = list(fd) + list(fg)
    sizes = [n for n, _ in done]
    failed = [f for _, f in done if f is not None]
    bad_dvc = [(e, exc) for e, exc in failed if "md5" in e]
    if bad_dvc:
        raise bad_dvc[0][1]
    for e, exc in failed:
        log.error("report file not fetched (endpoints that read it say 'not available'): %s: %s", e["path"], exc)
    return {"files": len(entries), "downloaded": sum(s > 0 for s in sizes), "bytes": sum(sizes),
            "seconds": round(time.time() - t0, 2), "git_files_missing": [e["path"] for e, _ in failed]}


# ------------------------------------------------------------------ once per process
_lock = threading.Lock()
_thread: Optional[threading.Thread] = None
_done = threading.Event()
_error: list[BaseException] = []
_result: dict = {}


VC_DEPS = "_vc_deps"                 # where Vercel's Python runtime installs the dependencies, inside /tmp
PRUNE_PACKAGES = ("pandas", "numpy", "scipy", "sklearn", "pyarrow")


def free_dependency_space(base: Optional[Path] = None) -> int:
    """Vercel installs the dependencies into /tmp/_vc_deps at cold start (529 MB of the 537 MB disk, measured
    2026-11-29), which leaves no room for the 85 MB of runtime files. Remove what is never imported while serving: the
    libraries' own test suites (`tests` folders) and pyarrow's C headers (about 79 MB). Only there, never elsewhere.
    Returns the bytes freed."""
    import shutil
    deps = (base or Path(tempfile.gettempdir())) / VC_DEPS
    if not deps.is_dir():
        return 0
    freed = 0
    roots = []                            # each package's folder, wherever the installer nests it (site-packages ...)
    for dirpath, dirnames, filenames in os.walk(deps):
        name = os.path.basename(dirpath)
        if name in PRUNE_PACKAGES and "__init__.py" in filenames:
            roots.append(Path(dirpath))
            dirnames[:] = []              # do not descend: tests folders are collected below
        elif dirpath.count(os.sep) - str(deps).count(os.sep) >= 6:
            dirnames[:] = []
    targets = [d for r in roots for d in r.rglob("tests") if d.is_dir()]
    targets += [r / "include" for r in roots if r.name == "pyarrow"]
    if not roots:
        layout = sorted(str(x.relative_to(deps)) for x in deps.glob("*/*"))[:15] + sorted(x.name for x in deps.iterdir())[:15]
        log.warning("no %s package folders found in %s; layout: %s", PRUNE_PACKAGES, deps, layout)
    for d in targets:
        if not d.is_dir():
            continue
        n = sum(f.stat().st_size for f in d.rglob("*") if f.is_file())
        shutil.rmtree(d, ignore_errors=True)
        freed += n if not d.exists() else 0
    log.warning("freed %.0f MB of library test suites in %s for the runtime files (%d packages found)", freed / 1e6, deps,
                len(roots))
    return freed


def _run() -> None:
    try:
        free_dependency_space()
        _result.update(download_all())
        log.info("runtime files ready: %s", _result)
    except BaseException as exc:  # reported to the request that waits; the next one retries
        _error.append(exc)
        log.error("runtime files failed: %s (%s)", exc, disk_report())
    finally:
        _done.set()


def start() -> None:
    """Start the download in the background (no-op when inactive or already running/done)."""
    global _thread
    if not active():
        return
    with _lock:
        if _thread is None or (_done.is_set() and _error):
            _error.clear()
            _done.clear()
            _thread = threading.Thread(target=_run, name="gba-runtime-files", daemon=True)
            _thread.start()


def wait(timeout: Optional[float] = None) -> None:
    """Block until the files are there; raise RuntimeError if the download failed (a later call retries)."""
    if not active():
        return
    start()
    if not _done.wait(timeout):
        raise RuntimeError("the deployment's data files are still downloading")
    if _error:
        err = _error[0]
        start()  # retry in the background for the next request
        raise RuntimeError(f"the deployment's data files could not be fetched: {err}")


def status() -> dict:
    return {"active": active(), "ready": _done.is_set() and not _error, **({"error": str(_error[0])} if _error else {}), **_result}
