"""Vercel build step: list the files the API reads, so they are fetched at runtime instead of bundled.

Vercel functions are capped at 500 MB in total (code + dependencies + files). Since 2026-11-27 nothing is
downloaded at build: this writes deployment/vercel/runtime_manifest.json (the small DVC outputs below, md5 from
dvc.lock, and every git file under reports/ with its sha256) and removes the reports from the build directory.
The API downloads the listed files once per cold start (src/green_building/runtime_files.py); the large tables
are read per building from DagsHub as before (remote_data.py). Rule (README section 10): nothing new goes into
the function bundle. GBA_BUNDLE_DATA=1 restores the old behaviour (download the ~55 MB into the bundle).
Standard library only, no dvc needed.

Env: DAGSHUB_USER, DAGSHUB_TOKEN  (DagsHub access token; the DVC remote is private)
     DVC_REMOTE_URL               (optional; default: the `dagshub` remote in .dvc/config)
     GBA_SKIP_DATA_FETCH=1        (build without data)
     GBA_BUNDLE_DATA=1            (old mode: download the files into the bundle)
     VERCEL_GIT_COMMIT_SHA/_REF   (set by Vercel; the commit whose reports the runtime fetches)
"""
from __future__ import annotations

import base64
import configparser
import hashlib
import json
import os
import re
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# (path in dvc.lock, files to keep inside a directory output or None for all)
OUTPUTS = [
    ("data/processed/unified/buildings.parquet", None),
    ("data/processed/unified/meter_availability.parquet", None),
    ("data/processed/unified/weather_hourly.parquet", None),
    ("data/processed/unified/building_daily.parquet", None),
    ("data/outputs/efficiency", None),
    ("data/outputs/performance", None),
    ("data/outputs/recommendations", None),
    ("data/outputs/anomaly", ["episodes.parquet"]),          # not anomaly_scores.parquet (322 MB)
    ("artifacts/models/phase1/efficiency", None),
    ("artifacts/models/phase1/prediction", None),            # xgb_h1.json + xgb_h24.json, 14 MB
    ("data/monitoring/drift_results.json", None),            # Phase 3 drift results for /api/v1/monitoring
]
# Git files read by the API, fetched at runtime from DagsHub's mirror of the repo (runtime mode).
GIT_PREFIXES = ["reports"]
MANIFEST = ROOT / "deployment" / "vercel" / "runtime_manifest.json"
# Not fetched (too large): unified/meter_readings (255 MB), unified/panel_hourly (132 MB),
# outputs/prediction (735 MB), outputs/anomaly/anomaly_scores.parquet (322 MB),
# models/phase1/anomaly (1.1 GB), models/phase1/performance/rf_drivers.joblib (59 MB).


def lock_md5s() -> dict[str, str]:
    """path -> md5 of every stage *output* in dvc.lock. Outputs are authoritative: a stage that was not re-run (e.g.
    `track`) can still list an older md5 of the same file among its deps."""
    found: dict[str, str] = {}
    section = None
    lines = (ROOT / "dvc.lock").read_text(encoding="utf-8").splitlines()
    for i, line in enumerate(lines):
        m = re.match(r"^    (deps|outs|params|metrics):\s*$", line)
        if m:
            section = m.group(1)
            continue
        m = re.match(r"^    - path: (\S+)$", line)
        if m and section == "outs":
            md5 = next((re.match(r"^\s+md5: (\S+)$", x).group(1) for x in lines[i + 1:i + 4] if re.match(r"^\s+md5: ", x)), None)
            if md5 and found.setdefault(m.group(1), md5) != md5:
                sys.exit(f"[fetch] dvc.lock has two outputs {m.group(1)} with different md5s")
    return found


def remote_url() -> str:
    if os.environ.get("DVC_REMOTE_URL"):
        return os.environ["DVC_REMOTE_URL"].rstrip("/")
    cfg = configparser.ConfigParser()
    cfg.read(ROOT / ".dvc" / "config")
    name = cfg.get("core", "remote")
    return cfg.get(f"'remote \"{name}\"'", "url").rstrip("/")


class Remote:
    def __init__(self, url: str, user: str, token: str):
        self.url = url
        self.auth = "Basic " + base64.b64encode(f"{user}:{token}".encode()).decode()

    def get(self, md5: str) -> bytes:
        req = urllib.request.Request(f"{self.url}/files/md5/{md5[:2]}/{md5[2:]}", headers={"Authorization": self.auth})
        with urllib.request.urlopen(req, timeout=300) as r:
            return r.read()

    def file(self, md5: str, target: Path) -> int:
        if target.exists() and hashlib.md5(target.read_bytes()).hexdigest() == md5:
            return target.stat().st_size
        body = self.get(md5)
        if hashlib.md5(body).hexdigest() != md5:
            sys.exit(f"[fetch] md5 mismatch for {target.relative_to(ROOT)}")
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(target.name + ".part")
        tmp.write_bytes(body)
        tmp.replace(target)
        return len(body)


# Fetched files stored gzipped in the bundle (the API reads <file>.gz when <file> is absent). drift_results.json is
# 15 MB of JSON and compresses about 10x; the md5 is checked on the fetched bytes before compressing.
GZIP = {"data/monitoring/drift_results.json"}


def gzip_in_place(target: Path) -> int:
    import gzip
    gz = target.with_name(target.name + ".gz")
    with open(target, "rb") as src, gzip.open(gz, "wb", compresslevel=9) as dst:
        dst.write(src.read())
    target.unlink()
    return gz.stat().st_size


VERSIONS_DIR = "artifacts/models/phase3/prediction"   # Model 2 vN folders; a DVC-tracked one has vN.dvc next to it


def served_version() -> tuple[str, str, str] | None:
    """(label, folder, md5) of the production gba-prediction version in the committed history when it is a DVC-tracked
    vN (artifacts/models/phase3/prediction/vN.dvc, e.g. a Full retrain run on GitHub Actions); None for v0 or a version
    without a .dvc file (then the API serves v0, artifacts/models/phase1/prediction, as before)."""
    hist_file = ROOT / "reports" / "phase3" / "model_versions.json"
    if not hist_file.exists():
        return None
    hist = json.loads(hist_file.read_text(encoding="utf-8"))
    rec = next((r for r in hist["versions"] if r["model"] == "gba-prediction" and r["status"] == "production"), None)
    label = (rec or {}).get("label", "v0")
    pointer = ROOT / VERSIONS_DIR / f"{label}.dvc"
    if label == "v0" or not re.fullmatch(r"v\d+", label) or not pointer.exists():
        return None
    m = re.search(r"md5:\s*([0-9a-f]{32}\.dir)", pointer.read_text(encoding="utf-8"))
    if not m:
        sys.exit(f"[fetch] {pointer.relative_to(ROOT)}: no directory md5")
    return label, f"{VERSIONS_DIR}/{label}", m.group(1)


def manifest_dvc(remote: "Remote", md5s: dict[str, str], extra: list[tuple[str, None]] = ()) -> list[dict]:
    """Every file of OUTPUTS (+ `extra`) with its md5 (directory outputs expanded through their .dir listing)."""
    files = []
    for out, keep in list(OUTPUTS) + list(extra):
        md5 = md5s.get(out)
        if md5 is None:
            sys.exit(f"[fetch] {out} not found in dvc.lock")
        if md5.endswith(".dir"):
            entries = json.loads(remote.get(md5))
            if keep is not None:
                entries = [e for e in entries if e["relpath"] in keep]
                if len(entries) != len(keep):
                    sys.exit(f"[fetch] {out}: expected files {keep} in the DVC directory listing")
            files += [{"path": f"{out}/{e['relpath']}", "md5": e["md5"]} for e in entries]
        else:
            files.append({"path": out, "md5": md5})
    return files


def manifest_git(prefixes=GIT_PREFIXES) -> list[dict]:
    """Git files under `prefixes` present in the build directory, with sha256 and size."""
    files = []
    for pre in prefixes:
        for f in sorted((ROOT / pre).rglob("*")):
            if f.is_file():
                body = f.read_bytes()
                files.append({"path": f.relative_to(ROOT).as_posix(), "sha256": hashlib.sha256(body).hexdigest(), "size": len(body)})
    return files


def write_runtime_manifest(remote: "Remote", md5s: dict[str, str], commit: str | None, ref: str | None) -> dict:
    """Runtime mode (default on Vercel): nothing is downloaded at build; the API fetches the files at cold start
    (src/green_building/runtime_files.py). The git files are removed from the build directory, so they are not
    bundled, only when the deployed commit is known (the runtime fetches them from DagsHub's mirror at that commit)."""
    sv = served_version()
    extra = []
    if sv:
        md5s = {**md5s, sv[1]: sv[2]}
        extra = [(sv[1], None)]
    man = {"commit": commit, "ref": ref, "dvc": manifest_dvc(remote, md5s, extra), "git": manifest_git() if commit else [],
           "served_versions": {"gba-prediction": sv[0]} if sv else {}}
    print(f"[fetch] Model 2 served: {sv[0] + ' (' + sv[1] + ', DVC)' if sv else 'v0 (artifacts/models/phase1/prediction)'}")
    with open(MANIFEST, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(man, indent=1) + "\n")
    for e in man["git"]:
        (ROOT / e["path"]).unlink()
    print(f"[fetch] runtime manifest: {len(man['dvc'])} DVC files, {len(man['git'])} git files "
          f"({sum(e['size'] for e in man['git']) / 1e6:.1f} MB removed from the bundle)"
          + ("" if commit else "; VERCEL_GIT_COMMIT_SHA not set, so the reports stay in the bundle"))
    return man


def main() -> None:
    if os.environ.get("GBA_SKIP_DATA_FETCH") == "1":
        print("[fetch] GBA_SKIP_DATA_FETCH=1: building without data")
        return
    user, token = os.environ.get("DAGSHUB_USER"), os.environ.get("DAGSHUB_TOKEN")
    if not (user and token):
        sys.exit("[fetch] set DAGSHUB_USER and DAGSHUB_TOKEN (DagsHub access token) in the Vercel project "
                 "environment variables, or GBA_SKIP_DATA_FETCH=1 to build without data")
    remote, md5s, total = Remote(remote_url(), user, token), lock_md5s(), 0
    if os.environ.get("GBA_BUNDLE_DATA") != "1":
        write_runtime_manifest(remote, md5s, os.environ.get("VERCEL_GIT_COMMIT_SHA"), os.environ.get("VERCEL_GIT_COMMIT_REF"))
        return
    # GBA_BUNDLE_DATA=1: the old behaviour, files downloaded into the bundle (about 55 MB)
    for out, keep in OUTPUTS:
        md5 = md5s.get(out)
        if md5 is None:
            sys.exit(f"[fetch] {out} not found in dvc.lock")
        if md5.endswith(".dir"):
            entries = json.loads(remote.get(md5))
            if keep is not None:
                entries = [e for e in entries if e["relpath"] in keep]
                if len(entries) != len(keep):
                    sys.exit(f"[fetch] {out}: expected files {keep} in the DVC directory listing")
            n = sum(remote.file(e["md5"], ROOT / out / e["relpath"]) for e in entries)
        else:
            n = remote.file(md5, ROOT / out)
            if out in GZIP:
                n = gzip_in_place(ROOT / out)
        total += n
        print(f"[fetch] {out}: {n / 1e6:.1f} MB")
    print(f"[fetch] total {total / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
