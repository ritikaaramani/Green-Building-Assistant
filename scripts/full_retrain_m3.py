"""Full retrain of Model 3 (gba-anomaly, electricity, all buildings with a detector), logged to W&B and promoted only if
the gates pass and it is not worse than production on the same injected hours.

The live Anomalies tab's "Full retrain" button starts this script as a separate process (POST
/api/v1/live/full-retrain with model m3); every line it prints appears in the server terminal and on the page. Steps:

1. train     `train_m3_version.train`: each building's detector refitted with the Phase 1 recipe on REAL data (Model 2
             residuals of 2016 + 2017 H1); v0 and the new version scored on the same injected 2017 H2 hours.
2. register  `train_m3_version.finalize`: candidate record + quality gates on reports/phase3/versions/gba-anomaly/vN.
3. log       `log_version_to_wandb.py --model gba-anomaly`: a W&B run with the detector files, linked into
             wandb-registry-model/gba-anomaly without an alias (your own `wandb login`; never a key in a file).
4. promote   `promote.py`: quality gates, then champion vs challenger (hour F1 on the same injected hours). Pass: the
             `production` alias moves. Fail: production stays. `scripts/rollback.py --model gba-anomaly` undoes a promotion.

    python scripts/full_retrain_m3.py [--by NAME] [--out result.json] [--no-wandb]

`--no-wandb`: isolated local trial in a temporary workspace and dry-run promotion; W&B, the committed history and the
production alias are not touched. Exit code 0 = finished (promoted or not; see the result), 2 = a step failed.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

MODEL = "gba-anomaly"
T0 = time.time()


def log(msg: str) -> None:
    print(f"[full_retrain_m3 {time.strftime('%H:%M:%S')} +{time.time() - T0:4.0f}s] {msg}", flush=True)


def next_label(history: dict) -> str:
    """The next free vN of gba-anomaly in the history (and not already a folder on disk)."""
    from scripts import train_m3_version as T
    used = [int(m.group(1)) for r in history.get("versions", []) if r.get("model") == MODEL
            for m in [re.fullmatch(r"v(\d+)", str(r.get("label")))] if m]
    n = max(used, default=0) + 1
    while any(p.exists() for p in T.dirs(f"v{n}")):
        n += 1
    return f"v{n}"


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--by", default="live tab Full retrain (Model 3)", help="who started it (written to the version history)")
    ap.add_argument("--out", type=Path, help="write the result JSON here")
    ap.add_argument("--no-wandb", action="store_true", help="isolated temporary trial; no W&B, committed history or alias changes")
    a = ap.parse_args(argv)
    from scripts import promote
    from scripts import train_m3_version as T
    from src.green_building import versioning as V

    def fail(step: str, msg: str, status: int = 500) -> int:
        log(f"FAILED at {step}: {msg}")
        if a.out:
            a.out.write_text(json.dumps({"error": f"{step}: {msg}", "status": status}), encoding="utf-8")
        return 2

    dry = None
    if a.no_wandb:
        dry = tempfile.TemporaryDirectory(prefix="gba_full_retrain_m3_dry_")
        scratch = Path(dry.name)
        shutil.copyfile(V.history_file(), scratch / "model_versions.json")
        os.environ[V.ENV_FILE] = str(scratch / "model_versions.json")
        T.dirs = lambda label: (scratch / "artifacts" / label, scratch / "reports" / label)
    else:
        os.environ.pop("WANDB_MODE", None)          # this process only: the button asked for a real W&B run
        log("checking W&B credentials before starting the training run")
        try:
            import wandb
            if not wandb.Api(timeout=15).viewer:
                raise RuntimeError("W&B did not return an authenticated user")
        except Exception as exc:  # noqa: BLE001 - fail before the expensive training starts
            return fail("W&B preflight", f"{type(exc).__name__}: {exc}", 503)

    history = V.load()
    champ = V.production(history, MODEL)
    label = next_label(history)
    log(f"python scripts/full_retrain_m3.py{' --no-wandb' if a.no_wandb else ''}")
    log(f"Model 3 (gba-anomaly), electricity detectors; new version {label}; production now {champ['label'] if champ else 'none'}")
    log("step 1/4  refit every building's detector on real data (2016 + 2017 H1); test on injected 2017 H2 hours")
    try:
        r3 = T.train(label, log=lambda m: log("  " + m))
    except Exception as exc:  # noqa: BLE001 - reported to the page
        return fail("train", f"{type(exc).__name__}: {exc}")
    log("step 2/4  register the candidate and run its quality gates")
    notes = ("Full retrain from the live Anomalies tab: Phase 1 detector recipe on real Model 2 residuals of 2016 + 2017 H1; "
             "tested on the Phase 1 injected 2017 H2 hours (v0 scored on the same hours)")
    try:
        T.finalize(label, notes, by=a.by)
    except Exception as exc:  # noqa: BLE001
        return fail("register", f"{type(exc).__name__}: {exc}")
    if not a.no_wandb:
        log("step 3/4  log to W&B and link into wandb-registry-model/gba-anomaly (no alias yet; about 1 GB of detector files)")
        from scripts import log_version_to_wandb as LW
        try:
            rc = LW.main(["--model", MODEL, "--label", label, "--by", a.by])
        except Exception as exc:  # noqa: BLE001
            return fail("W&B log", f"{type(exc).__name__}: {exc}")
        if rc != 0:
            return fail("W&B log", f"logging/linking did not fully verify (exit {rc}); the version stays a local candidate")
        log(f"logged: W&B gba-anomaly {V.get(V.load(), MODEL, label).get('wandb_version')}")
    else:
        log("step 3/4  skipped (--no-wandb)")
    log("step 4/4  promotion: quality gates, then champion vs challenger on the same injected hours")
    root = T.dirs(label)[1]
    args = ["--model", MODEL, "--label", label, "--metrics-root", str(root), "--by", a.by,
            "--reason", "full retrain on newer real data (2016 + 2017 H1); passed the gates and champion vs challenger"]
    try:
        results = promote.check_gates(MODEL, root)
        gate_rows = [{"gate": r.id, "passed": bool(r.passed), "value": r.value} for r in results]
        cc = promote.champion_challenger(V.load(), V.get(V.load(), MODEL, label), results, root)
    except Exception as exc:  # noqa: BLE001 - promote.py below refuses and prints why
        gate_rows, cc = None, {"status": "not_comparable", "reason": f"{type(exc).__name__}: {exc}"}
    rc = promote.main(args + (["--dry-run"] if a.no_wandb else []))
    rec = V.get(V.load(V.read_file(a.no_wandb)), MODEL, label)
    promoted = rc == 0 and rec.get("status") == "production"
    if promoted:
        log(f"PROMOTED: production of gba-anomaly is now {label}" + (" [dry run: demo copy of the history]" if a.no_wandb else ""))
    else:
        log(f"NOT PROMOTED: production stays {champ['label'] if champ else 'none'}; {label} remains a candidate")
    c = r3["comparison_same_rows"]
    out = {"model": MODEL, "label": label, "wandb_version": rec.get("wandb_version"), "promoted": promoted, "dry_run": a.no_wandb,
           "champion": champ["label"] if champ else None, "status": rec.get("status"), "gates": rec.get("gates"),
           "injection_same_rows": {k: {m: c[k][m] for m in ("f1", "precision", "recall")} for k in c},
           "baselines": {k: r3["injection"]["hour_level"][k]["f1"] for k in r3["injection"]["hour_level"] if "baseline" in k},
           "hours": r3["scored_hours"], "buildings": r3["test_set"]["buildings"], "detectors": r3["detectors"],
           "trained_on": rec.get("trained_on"), "train_seconds": r3["seconds"], "seconds": round(time.time() - T0, 1),
           "gate_results": gate_rows, "champion_challenger": cc, "rollback": "python scripts/rollback.py --model gba-anomaly"}
    log(f"done in {out['seconds']:.0f} s")
    text = json.dumps(out, default=str)
    if a.out:
        a.out.write_text(text, encoding="utf-8")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
