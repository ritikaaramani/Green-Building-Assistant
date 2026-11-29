"""Quick retrain of one building's model on its recent (possibly drifted) replay data, with progress on the terminal.

The live tabs' Quick retrain button starts this script as a separate process (POST /api/v1/live/retrain); each line
it prints appears in the server terminal and on the page. The result is a candidate in temporary storage only: never
the W&B Registry, never the production alias.

Usage (from the repository root):
    python scripts/quick_retrain.py --model m2 --building Fox_assembly_Dixie --meter electricity \
        --latest 2017-07-20T12:00 [--drift drift.json] [--out result.json]

Exit code 0 = done (result JSON in --out, or printed), 2 = the request cannot be served (reason printed).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def log(msg: str) -> None:
    print(f"[quick_retrain {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", choices=["m2", "m3"], default="m2")
    ap.add_argument("--building", required=True)
    ap.add_argument("--meter", default="electricity")
    ap.add_argument("--latest", required=True, help="the replay's current hour; the 48 hours up to it are held out")
    ap.add_argument("--drift", type=Path, help="JSON file with the simulated drift ({factors: [...], seed})")
    ap.add_argument("--out", type=Path, help="write the result JSON here")
    a = ap.parse_args(argv)
    log(f"python scripts/quick_retrain.py --model {a.model} --building {a.building} --meter {a.meter} --latest {a.latest}")
    log("importing the model code")
    from src.green_building.live import step as S
    drift = json.loads(a.drift.read_text(encoding="utf-8")) if a.drift else None
    try:
        if a.model == "m2":
            from src.green_building.live import retrain as R
            out = R.quick_retrain(a.building, a.meter, a.latest, drift, log=log)
        else:
            from src.green_building.live import anomaly as A
            log(f"Model 3 (anomaly detector) refit for {a.building} / {a.meter} on its last weeks")
            out = A.quick_retrain(a.building, a.meter, a.latest, drift)
            log(f"{out.get('summary', '')}")
            log(f"saved candidate {out.get('candidate_id')} (temporary storage; production unchanged)")
    except S.StepError as exc:
        log(f"cannot retrain: {exc}")
        if a.out:
            a.out.write_text(json.dumps({"error": str(exc), "status": exc.status}), encoding="utf-8")
        return 2
    text = json.dumps(out, default=str)
    if a.out:
        a.out.write_text(text, encoding="utf-8")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
