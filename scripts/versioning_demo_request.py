"""Write the /api/v1/predict/energy request body used by the versioning demo (docs/MODEL_VERSIONING.md §9).

    python scripts/versioning_demo_request.py predict_body.json

Bear_assembly_Angel, t+1 h for 2017-07-01 13:00: 401 hourly readings and 48 weather hours from the committed parity
fixture tests/fixtures/v1_parity (no DVC data needed). v0 answers 490.6877 kWh (its stored prediction), v2 494.0355 kWh.
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

TARGET = "2017-07-01 13:00"


def body() -> dict:
    import pandas as pd
    from tests.smoke import test_v1_inference as T   # the parity test's own fixture reader and request builders
    with tempfile.TemporaryDirectory() as tmp:
        src = T.FixtureSource(Path(tmp))
        target = pd.Timestamp(TARGET)
        issue = target - T.H
        return {"building_id": src.building, "horizon_hours": 1, "target_timestamp": target.isoformat(),
                "readings": T._readings(src.readings, issue - 400 * T.H, issue),
                "weather": T._weather(src.weather, target - 47 * T.H, target)}


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        print(__doc__.strip().splitlines()[2].strip(), file=sys.stderr)
        return 2
    Path(argv[0]).write_text(json.dumps(body()), encoding="utf-8")
    print(f"wrote {argv[0]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
