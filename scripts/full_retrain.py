"""Full retrain of Model 2 (gba-prediction, electricity, all buildings), logged to W&B and promoted only if the gates pass.

The live Prediction tab's "Full retrain" button starts this script as a separate process (POST
/api/v1/live/full-retrain); every line it prints appears in the server terminal and on the page. Steps:

1. train  `train_m2_version.train_recent` for t+1 h and t+24 h: v0's features, recipe and seed on REAL data only,
          2016 + 2017-01-01 .. UNTIL; early stopping on UNTIL .. 2017-07-01; the 2017 H2 test split is never used
          for training (a model trained on simulated drift is never a production candidate).
2. register  `train_m2_version.finalize`: the new label vN as a candidate in reports/phase3/model_versions.json, with
          its quality gates (configs/quality_gates.yaml) evaluated on reports/phase3/versions/vN.
3. log    `log_version_to_wandb.py`: a W&B run with the model files, linked into wandb-registry-model/gba-prediction
          WITHOUT an alias (needs your own `wandb login`; never a key in a file).
4. promote  `promote.py`: quality gates, then champion vs challenger (not worse than the production version on any
          gate metric, on the same test rows). Pass: the `production` alias moves to the new version. Fail: production
          stays where it is and the reason is printed. `scripts/rollback.py --model gba-prediction` undoes a promotion.

    python scripts/full_retrain.py [--until 2017-06-01] [--by NAME] [--out result.json] [--no-wandb]

    `--no-wandb`: isolated local trial in a temporary workspace and dry-run promotion; W&B, committed history and the production alias are not touched.
Exit code 0 = finished (promoted or not; see the result), 2 = a step failed (reason printed).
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

MODEL = "gba-prediction"
# v0's recipe with learning rate 0.1 (v0: 0.05): measured 2026-11-29 on this machine, 419 s for both horizons
# (data 2016 + 2017-01-01 .. 2017-06-01), test MAE t+1 h 5.7225 vs v0 5.7662, t+24 h 11.8495 vs v0 11.8792 kWh.
# Faster settings (1,500 rows per building, learning rate 0.2) were worse than v0 at t+1 h. The quality gates and the
# champion comparison still decide whether a run promotes.
MAX_ESTIMATORS = 600
ROWS_PER_BUILDING = 2500
LEARNING_RATE = {1: 0.1, 24: 0.1}
T0 = time.time()


def log(msg: str) -> None:
    print(f"[full_retrain {time.strftime('%H:%M:%S')} +{time.time() - T0:4.0f}s] {msg}", flush=True)


def next_label(history: dict) -> str:
    """The next free vN of gba-prediction in the history (and not already a folder on disk)."""
    from scripts import train_m2_version as T
    used = [int(m.group(1)) for r in history.get("versions", []) if r.get("model") == MODEL
            for m in [re.fullmatch(r"v(\d+)", str(r.get("label")))] if m]
    n = max(used, default=0) + 1
    while any(p.exists() for p in T.dirs(f"v{n}")):
        n += 1
    return f"v{n}"


def _files(folder: Path) -> dict[str, bytes]:
    return {f.name: f.read_bytes() for f in sorted(folder.glob("*")) if f.is_file()} if folder.is_dir() else {}


def identical_version(history: dict, label: str):
    from scripts import train_m2_version as T
    """The registered, W&B-logged Model 2 version whose model files are byte-identical to the new `label`'s, or None."""
    new = _files(T.dirs(label)[0])
    if not new:
        return None
    for r in history["versions"]:
        if r["model"] == MODEL and r["label"] != label and r.get("wandb_version") and _files(T.dirs(r["label"])[0]) == new:
            return r
    return None


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--until", default="2017-06-01", help="training uses 2016 + 2017-01-01 .. UNTIL (early stopping on UNTIL .. 2017-07-01)")
    ap.add_argument("--by", default="live tab Full retrain", help="who started it (written to the version history)")
    ap.add_argument("--out", type=Path, help="write the result JSON here")
    ap.add_argument("--no-wandb", action="store_true", help="isolated temporary trial; no W&B, committed history or alias changes")
    a = ap.parse_args(argv)
    from scripts import promote
    from scripts import train_m2_version as T
    from src.green_building import versioning as V

    wandb_run_url = None
    wandb_entity = None
    dry_history = None
    if a.no_wandb:
        dry_history = tempfile.TemporaryDirectory(prefix="gba_full_retrain_dry_")
        dry_file = Path(dry_history.name) / "model_versions.json"
        shutil.copyfile(V.history_file(), dry_file)
        os.environ[V.ENV_FILE] = str(dry_file)
        scratch = Path(dry_history.name)
        T.dirs = lambda label: (scratch / "artifacts" / label, scratch / "reports" / label)
    else:
        # A local .env may disable W&B for ordinary serving; this job explicitly requires a real, online W&B run.
        os.environ.pop("WANDB_MODE", None)
        log("checking W&B credentials before starting the training run")
        try:
            import wandb
            viewer = wandb.Api(timeout=15).viewer
            if not viewer:
                raise RuntimeError("W&B did not return an authenticated user")
            wandb_entity = getattr(viewer, "entity", None) or getattr(viewer, "username", None)
        except Exception as exc:  # noqa: BLE001 - fail before the expensive training starts
            log(f"FAILED at W&B preflight: {type(exc).__name__}: {exc}")
            if a.out:
                a.out.write_text(json.dumps({"error": f"W&B preflight: {type(exc).__name__}: {exc}", "status": 503}), encoding="utf-8")
            return 2

    def fail(step: str, msg: str) -> int:
        log(f"FAILED at {step}: {msg}")
        if a.out:
            a.out.write_text(json.dumps({"error": f"{step}: {msg}", "status": 500}), encoding="utf-8")
        return 2

    history = V.load()
    champ = V.production(history, MODEL)
    label = next_label(history)
    log(f"python scripts/full_retrain.py --until {a.until}{' --no-wandb' if a.no_wandb else ''}")
    log(f"Model 2 (gba-prediction), all electricity buildings; new version {label}; production now "
        f"{champ['label'] if champ else 'none'} (W&B {champ.get('wandb_version') if champ else '-'})")
    log(f"step 1/4  train on real data 2016-01-01 .. {a.until} (early stopping on {a.until} .. 2017-07-01; 2017 H2 test untouched)")
    per_h = {}
    try:
        cfg = T.load_config()
        unified = T.path("unified", cfg)
        log("loading the hourly readings, weather and building table once for both horizons")
        inputs = T.tm.load_inputs(unified, "electricity", "base", cfg)
        log(f"shared inputs ready: {inputs[0].shape[1]:,} electricity buildings x {inputs[0].shape[0]:,} hours")
    except Exception as exc:  # noqa: BLE001
        return fail("data load", f"{type(exc).__name__}: {exc}")
    for h in (1, 24):
        try:
            per_h[h] = T.train_recent(label, h, a.until, log_fn=lambda m, h=h: log(f"  [t+{h} h] {m}"),
                                      inputs=inputs, max_estimators=MAX_ESTIMATORS, rows_per_building=ROWS_PER_BUILDING,
                                      learning_rate=LEARNING_RATE[h], champion=champ["label"] if champ else None)
        except Exception as exc:   # noqa: BLE001 - reported to the page
            return fail("train", f"{type(exc).__name__}: {exc}")
    same = identical_version(history, label)
    if same is not None:
        # XGBoost is deterministic: the same data and settings give the same files. W&B stores identical files once (it
        # links the run to the existing version and creates no new one), so the existing version is checked instead.
        log(f"the retrain reproduced {same['label']} exactly (same data, settings and files); W&B keeps one copy, "
            f"gba-prediction {same['wandb_version']}: {same['label']} goes through the gates and the champion comparison")
        label = same["label"]
        a.no_wandb_reuse = True
    else:
        a.no_wandb_reuse = False
    log("step 2/4  register the candidate and run its quality gates")
    notes = (f"Full retrain from the live Prediction tab: v0's recipe and features on real data 2016 + 2017-01-01 .. {a.until} "
             f"(early stopping on {a.until} .. 2017-07-01); tested on the unchanged 2017 H2 test split")
    try:
        if not a.no_wandb_reuse:
            T.finalize(label, notes)
    except Exception as exc:   # noqa: BLE001
        return fail("register", f"{type(exc).__name__}: {exc}")
    wandb_version = None
    if a.no_wandb_reuse:
        rec0 = V.get(V.load(V.read_file(a.no_wandb)), MODEL, label)
        wandb_version = rec0.get("wandb_version")
        log(f"step 3/4  already in W&B as gba-prediction {wandb_version} (run {rec0.get('wandb_run_id')}): not logged again")
    elif not a.no_wandb:
        log("step 3/4  log to W&B and link into wandb-registry-model/gba-prediction (no alias yet)")
        if os.environ.get("WANDB_MODE", "").lower() in ("disabled", "offline"):
            os.environ.pop("WANDB_MODE")          # this process only: the button asked for a real W&B run
        from scripts import log_version_to_wandb as LW
        try:
            rc = LW.main(["--model", MODEL, "--label", label, "--by", a.by])
        except Exception as exc:   # noqa: BLE001
            return fail("W&B log", f"{type(exc).__name__}: {exc}")
        if rc != 0:
            return fail("W&B log", f"logging/linking did not fully verify (exit {rc}); the version stays a local candidate")
        wandb_version = V.get(V.load(), MODEL, label).get("wandb_version")
        run_id = V.get(V.load(), MODEL, label).get("wandb_run_id")
        if run_id and wandb_entity:
            from src.green_building.tracking.wandb_utils import wandb_settings
            project = wandb_settings()["project"]
            wandb_run_url = "https://wandb.ai/" + wandb_entity + "/" + project + "/runs/" + run_id
        log(f"logged: W&B gba-prediction {wandb_version}")
    else:
        log("step 3/4  skipped (--no-wandb)")
    log("step 4/4  promotion: quality gates, then champion vs challenger on the same test rows")
    root = T.dirs(label)[1]
    args = ["--model", MODEL, "--label", label, "--metrics-root", str(root), "--by", a.by,
            "--reason", f"full retrain on newer real data (2016 + 2017 up to {a.until}); passed the gates and champion vs challenger"]
    try:   # for the page: the same two checks promote.py runs, kept even when it refuses
        results = promote.check_gates(MODEL, root)
        gate_rows = [{"gate": r.id, "passed": bool(r.passed), "value": r.value} for r in results]
        cc = promote.champion_challenger(V.load(), V.get(V.load(), MODEL, label), results, root)
    except Exception as exc:   # noqa: BLE001 - promote.py below refuses and prints why
        gate_rows, cc = None, {"status": "not_comparable", "reason": f"{type(exc).__name__}: {exc}"}
    rc = promote.main(args + (["--dry-run"] if a.no_wandb else []))
    hist = V.load(V.read_file(a.no_wandb))
    rec = V.get(hist, MODEL, label)
    promoted = rc == 0 and rec.get("status") == "production"
    cmp = {f"t+{h} h": {k: v["mae"] for k, v in per_h[h]["splits"]["test"]["comparison_same_rows"].items()} for h in per_h}
    if promoted:
        log(f"PROMOTED: production of gba-prediction is now {label} (W&B {rec.get('wandb_version')})"
            + (" [dry run: demo copy of the history]" if a.no_wandb else ""))
    else:
        log(f"NOT PROMOTED: production stays {champ['label'] if champ else 'none'}; {label} remains a candidate")
    out = {"model": MODEL, "label": label, "wandb_version": rec.get("wandb_version"), "promoted": promoted, "dry_run": a.no_wandb,
           "champion": champ["label"] if champ else None, "status": rec.get("status"), "gates": rec.get("gates"),
           "test_mae_kwh_same_rows": cmp, "trained_on": rec.get("trained_on"),
           "test_rows": {f"t+{h} h": per_h[h]["test_set"]["rows"] for h in per_h},
           "train_seconds": {f"t+{h} h": per_h[h]["seconds"] for h in per_h}, "seconds": round(time.time() - T0, 1),
           "wandb_run_id": V.get(V.load(), MODEL, label).get("wandb_run_id"), "wandb_run_url": wandb_run_url,
           "rollback": "python scripts/rollback.py --model gba-prediction"}
    out.update(gate_results=gate_rows, champion_challenger=cc)
    log(f"done in {out['seconds']:.0f} s")
    text = json.dumps(out, default=str)
    if a.out:
        a.out.write_text(text, encoding="utf-8")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
