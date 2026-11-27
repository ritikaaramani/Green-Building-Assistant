"""Vercel build step: download the Phase 1 outputs that fit in a serverless function from DagsHub.

Vercel functions are capped at 500 MB, and the full pipeline output is about 2.7 GB. So only the small
tables and models are fetched (about 55 MB). They are the exact DVC objects named in dvc.lock (md5
checked). Everything else is left out, and the endpoints that need it answer 503 (see README
"Deploying on Vercel"). Nothing is computed or changed. Standard library only, no dvc needed.

Env: DAGSHUB_USER, DAGSHUB_TOKEN  (DagsHub access token; the DVC remote is private)
     DVC_REMOTE_URL               (optional; default: the `dagshub` remote in .dvc/config)
     GBA_SKIP_DATA_FETCH=1        (build without data)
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


def main() -> None:
    if os.environ.get("GBA_SKIP_DATA_FETCH") == "1":
        print("[fetch] GBA_SKIP_DATA_FETCH=1: building without data")
        return
    user, token = os.environ.get("DAGSHUB_USER"), os.environ.get("DAGSHUB_TOKEN")
    if not (user and token):
        sys.exit("[fetch] set DAGSHUB_USER and DAGSHUB_TOKEN (DagsHub access token) in the Vercel project "
                 "environment variables, or GBA_SKIP_DATA_FETCH=1 to build without data")
    remote, md5s, total = Remote(remote_url(), user, token), lock_md5s(), 0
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
