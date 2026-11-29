"""Log the per-meter Model 2 / Model 3 runs to W&B and link their models into separate Registry collections.

    python -m src.green_building.tracking.track_meters --kind prediction [--kind anomaly]

One run per meter: the meter's metrics (reports/phase1/{prediction,anomaly}_meters/metrics.json) and its model folder
(artifacts/models/phase1/{prediction,anomaly}_meters/<meter>). Each model is linked to gba-<kind>-<meter> WITHOUT the
production alias; scripts/promote.py moves production only to versions whose quality gates pass. Electricity's
gba-prediction / gba-anomaly are not touched. Writes reports/phase1/tracking_meters.json (run ids, registry status).
"""
from __future__ import annotations

import argparse
import json

from src.green_building.config import load_config, path
from src.green_building.tracking.wandb_utils import track


def run(kinds: list[str]) -> dict:
    cfg = load_config()
    out_file = path("reports", cfg) / "tracking_meters.json"
    status = json.loads(out_file.read_text(encoding="utf-8")) if out_file.exists() else {}
    for kind in kinds:
        rel = f"{kind}_meters"
        metrics = json.loads((path("reports", cfg) / rel / "metrics.json").read_text(encoding="utf-8"))["meters"]
        for meter, m in sorted(metrics.items()):
            if meter == "electricity" or not m.get("published", True):
                continue
            model_dir = path("models", cfg) / rel / meter
            comp = f"{kind}_{meter}"
            res = track(comp, "train", {kind: cfg[kind], "meter": meter}, m,
                        data_paths=[str(path("outputs", cfg) / rel / meter)], model_files=[model_dir],
                        tags=["per-meter", meter], name=f"{kind}-{meter}", registry_aliases=())
            status[comp] = res
            print(comp, res.get("status"), res.get("registry"), flush=True)
    with open(out_file, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(dict(sorted(status.items())), indent=2))
    return status


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", action="append", choices=["prediction", "anomaly"], required=True)
    run(ap.parse_args().kind)
