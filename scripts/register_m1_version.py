"""Register a new Model 1 (gba-efficiency) version in the version history, with metrics folders for it and for v0.

    python scripts/register_m1_version.py --label v1 --reason "..." [--by NAME] [--v0-commit 90823a3]

Model 1 has no separate training script; its version is the committed state of the `efficiency` DVC stage. This
script writes, read-only for everything else:

* reports/phase3/versions/gba-efficiency/<label>/: byte copies of the committed gate files (laid out like reports/,
  so `promote.py --metrics-root` runs the unchanged quality gates) and `series.json`, the electricity building-meters
  Model 1 ranks (the rows of its three promotion gates), from data/outputs/efficiency/efficiency.parquet.
* reports/phase3/versions/gba-efficiency/v0/ (once, if missing): the same, taken from `--v0-commit` (the last commit
  before the 2026-11-27 Model 1 change): its metrics file from Git and its efficiency.parquet from the DVC cache by the
  md5 in that commit's dvc.lock; that commit's `efficiency` stage entry is saved as `dvc_lock_efficiency.json` (so the
  backfill needs no Git history, e.g. in CI's shallow clone). v0 is the version in the W&B Registry (gba-efficiency:v0, logged 2026-11-10; its
  peer_distributions.parquet has the md5 of the model files in that dvc.lock).
* a `candidate` record for <label> (data md5s from dvc.lock, gates on the new folder, metrics_test_set with the
  series hash) and a `register` event. The W&B logging is scripts/log_version_to_wandb.py, promotion scripts/promote.py.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Optional

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import backfill_versions as B  # noqa: E402
from src.green_building import quality_gates as qg  # noqa: E402
from src.green_building import versioning as V  # noqa: E402

MODEL = "gba-efficiency"
DIR = ROOT / "reports" / "phase3" / "versions" / MODEL
EFF_METRICS = "phase1/efficiency/metrics.json"
EFF_OUT = "data/outputs/efficiency"
V0_COMMIT = "90823a3e9bae63728538a973e38266eccce3b449"   # last commit before 576b9ac (Model 1 dead-meter fix)


def gate_files() -> list[str]:
    cfg = qg.load_config()
    return sorted({g["file"] for g in cfg["gates"] + cfg.get("known_exceptions", [])})


def series(eff: pd.DataFrame) -> dict[str, Any]:
    """The electricity building-meters Model 1 ranks (percentile set): the rows of its promotion gates."""
    e = eff[(eff["meter_type"].astype(str) == "electricity") & eff["efficiency_percentile"].notna()]
    ids = sorted(e["building_id"].astype(str))
    return {"meter": "electricity", "series": len(ids), "sha256": hashlib.sha256("\n".join(ids).encode()).hexdigest(),
            "building_ids": ids}


def _git(commit: str, rel: str) -> bytes:
    return subprocess.run(["git", "show", f"{commit}:{rel}"], cwd=ROOT, capture_output=True, check=True).stdout


def _write(p: Path, body: bytes) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(body)


def write_folder(label: str, commit: Optional[str]) -> dict[str, Any]:
    """Gate files + series.json for `label`; from the working tree (commit None) or from `commit` (Git + DVC cache)."""
    out = DIR / label
    for f in gate_files():
        _write(out / f, _git(commit, f"reports/{f}") if commit else (ROOT / "reports" / f).read_bytes())
    if commit:
        lock = yaml.safe_load(_git(commit, "dvc.lock"))["stages"]["efficiency"]
        with open(out / "dvc_lock_efficiency.json", "w", encoding="utf-8", newline="\n") as fh:   # read by backfill_versions.py
            fh.write(json.dumps({"commit": commit, "stage": lock}, indent=1) + "\n")
        d = next(o["md5"] for o in lock["outs"] if o["path"] == EFF_OUT)
        listing = json.loads((ROOT / ".dvc" / "cache" / "files" / "md5" / d[:2] / d[2:]).read_text())
        m = next(e["md5"] for e in listing if e["relpath"] == "efficiency.parquet")
        eff = pd.read_parquet(ROOT / ".dvc" / "cache" / "files" / "md5" / m[:2] / m[2:])
    else:
        eff = pd.read_parquet(ROOT / EFF_OUT / "efficiency.parquet")
    s = series(eff)
    with open(out / "series.json", "w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(s, indent=0) + "\n")
    src = f"commit {commit} (metrics from Git, efficiency.parquet from the DVC cache)" if commit else "the committed reports/ and DVC outputs"
    with open(out / "README.md", "w", encoding="utf-8", newline="\n") as fh:
        fh.write(f"# {MODEL} {label}\n\nWritten by `scripts/register_m1_version.py` from {src}. Laid out like `reports/` so "
                 f"`scripts/promote.py --metrics-root reports/phase3/versions/{MODEL}/{label}` runs the unchanged quality gates. "
                 "`series.json`: the electricity building-meters Model 1 ranks (the rows of its three promotion gates).\n")
    return s


def test_set(s: dict[str, Any], cfg: dict) -> dict[str, Any]:
    """metrics_test_set of a Model 1 version: its promotion gates' rows (stability 2016 vs 2017, ENERGY STAR check)."""
    return {"split": "M1 electricity peer benchmark", "date_range": [B.split_range(cfg, "train")[0], B.split_range(cfg, "validation")[1]],
            "rows": {"electricity": s["series"]}, "series_sha256": s["sha256"], "scenario": None,
            "description": "electricity building-meters with a 2016 peer percentile (the rows of the M1 gates: 2016-vs-2017 "
                           "rank stability, 2017 band agreement, ENERGY STAR external check); series_sha256 = sha256 of their "
                           "sorted building ids (series.json of the version folder)"}


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--label", required=True)
    ap.add_argument("--reason", required=True)
    ap.add_argument("--by")
    ap.add_argument("--v0-commit", default=V0_COMMIT)
    a = ap.parse_args(argv)
    data = V.load()
    if a.label in {r["label"] for r in V.records(data, MODEL)}:
        print(f"refused: {MODEL} {a.label} is already registered", file=sys.stderr)
        return 2
    if not (DIR / "v0" / "series.json").exists():
        write_folder("v0", a.v0_commit)
    s = write_folder(a.label, None)
    cfg = B.load_config()
    v0 = V.get(data, MODEL, "v0")
    rec = {f: None for f in V.FIELDS}
    rec.update(model=MODEL, component="efficiency", meter="electricity", label=a.label, aliases=[], status="candidate",
               dry_run=False, origin="register", nulls={}, sources={})
    rec["trained_on"] = dict(v0["trained_on"])
    rec["data_md5"] = B.stage_md5("efficiency")
    rec["git_sha"] = V.git_sha()
    rec["created_at"] = V.now()
    rec["gates"] = V.gate_summary([r for r in qg.evaluate_all(root=DIR / a.label) if r.model == "M1" and r.meter is None])
    rec["metrics_test_set"] = test_set(s, cfg)
    rec["notes"] = a.reason
    rec["sources"].update(trained_on="configs/phase1.yaml splits.train (as v0)", data_md5="dvc.lock stage efficiency",
                          git_sha="git rev-parse HEAD", created_at="scripts/register_m1_version.py",
                          gates=f"configs/quality_gates.yaml (M1 gates) on reports/phase3/versions/{MODEL}/{a.label}",
                          metrics_test_set=f"reports/phase3/versions/{MODEL}/{a.label}/series.json", notes="--reason")
    for f, why in (("wandb_version", "not logged yet: run scripts/log_version_to_wandb.py"),
                   ("wandb_run_id", "not logged yet: run scripts/log_version_to_wandb.py"),
                   ("metrics", "the version metrics field is defined for Model 2 (MAE / median nMAE vs persistence); this "
                               "model's quality checks are in `gates`")):
        rec["nulls"][f] = why
    for f in ("promoted_at", "promoted_by", "promotion_reason", "rollback_reason", "previous_version"):
        rec[f] = None
    V.upsert(data, rec)
    V.add_event(data, "register", model=MODEL, label=a.label, wandb_version=None, by=a.by, reason=a.reason, dry_run=False,
                git_sha=rec["git_sha"])
    V.validate(data)
    print(f"history: {MODEL} {a.label} registered (candidate; gates {rec['gates']['passed']}/{rec['gates']['total']}; "
          f"{s['series']} electricity series, sha256 {s['sha256'][:12]}) in {V.save(data)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
