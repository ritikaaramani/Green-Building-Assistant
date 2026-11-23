"""Train a hyperparameter variant of a per-meter Model 2 and (optionally) log it as a new Registry version.

    python scripts/train_variant.py --meter water --name depth6-lr0.1 --set max_depth=6 --set learning_rate=0.1 \
        --out <folder> [--log]

Same features, data, splits, sampling and seed as the published model (train_meters.py, "full" feature set); only the
given XGBoost settings change. Both horizons are trained and evaluated on validation and test (median per-building
nMAE vs persistence / seasonal-naive). The model files and metrics.json go to --out only: the published models,
outputs and reports are never touched, and no cross-fit predictions are made (those feed Model 3).

--log links the variant into gba-prediction-<meter> WITHOUT any alias; `production` stays where it is and moves only
through scripts/promote.py.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.green_building.config import load_config, path, splits  # noqa: E402
from src.green_building.models.prediction import train as m2  # noqa: E402
from src.green_building.models.prediction import train_meters as tm  # noqa: E402


def train(meter: str, overrides: dict, out: Path) -> dict:
    cfg = load_config()
    pc = copy.deepcopy(cfg["prediction"])
    pc["xgb"].update(overrides)
    unified, sp, kwh = path("unified", cfg), splits(cfg), tm.kwh_sites(meter)
    out.mkdir(parents=True, exist_ok=True)
    res = {"meter": meter, "variant_of": f"gba-prediction-{meter}", "xgb": pc["xgb"], "changed": overrides, "horizons": {}}
    for h in pc["horizons"]:
        t0 = time.time()
        rng = np.random.default_rng(pc["seed"] + h)  # same stream as train_meters.py -> same sampled rows
        y_wide, weather, static, others, sites = tm.load_inputs(unified, meter, "full", cfg)
        d = tm.build_design_x(h, meter, "full", y_wide, weather, static, others)
        ts = d.index
        m_train, m_val, m_test = (sp[s].mask(pd.Series(ts)).to_numpy() for s in ("train", "validation", "test"))
        ok_tr, ok_va, ok_te = m2.eligible(d, m_train), m2.eligible(d, m_val), m2.eligible(d, m_test)
        tr = m2.stratified_sample(ok_tr, pc["rows_per_building"], rng)
        va = m2.stratified_sample(ok_va, max(200, pc["rows_per_building"] // 5), rng)
        model = m2.fit_xgb(d, tr, va, pc["xgb"], pc["seed"])
        r = {"n_features": len(d.feature_names), "train_sample_rows": int(len(tr[0])), "best_iteration": int(model.best_iteration),
             "splits": {}}
        for name, ok in (("validation", ok_va), ("test", ok_te)):
            ti, bi = np.nonzero(ok)
            ev = tm.evaluate(m2._frame(d, model, ti, bi, name, float(d.y[tr].mean())), kwh, sites)
            ev.pop("_per_building_frame")
            r["splits"][name] = ev
        model.save_model(out / f"xgb_h{h}.json")
        (out / f"features_h{h}.json").write_text(json.dumps(d.feature_names), encoding="utf-8")
        r["seconds"] = round(time.time() - t0, 1)
        res["horizons"][str(h)] = {"full": r}
        te = r["splits"]["test"]["per_building"]["median_nmae"]
        print(f"{meter} h={h} {overrides}: test median nMAE xgb {te['xgboost']:.4f} | persistence {te['persistence']:.4f} "
              f"({r['seconds']:.0f}s)", flush=True)
    (out / "metrics.json").write_text(json.dumps(res, indent=2, default=str), encoding="utf-8")
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--meter", required=True)
    ap.add_argument("--name", required=True, help="short run name, e.g. depth6-lr0.1")
    ap.add_argument("--set", action="append", default=[], help="xgb setting, e.g. max_depth=6 (repeatable)")
    ap.add_argument("--out", type=Path, required=True, help="folder for the variant's model files and metrics.json")
    ap.add_argument("--log", action="store_true", help="log to W&B and link into gba-prediction-<meter> (no alias)")
    a = ap.parse_args(argv)
    if a.meter == "electricity":
        ap.error("electricity's Model 2 is train.py; this script trains the per-meter models")
    overrides = {k: yaml.safe_load(v) for k, v in (s.split("=", 1) for s in a.set)}
    res = train(a.meter, overrides, a.out)
    if a.log:
        from src.green_building.tracking.wandb_utils import track
        cfg = load_config()
        st = track(f"prediction_{a.meter}", "train", {"prediction": {**cfg["prediction"], "xgb": res["xgb"]}, "meter": a.meter,
                                                       "variant": a.name, "changed": res["changed"]},
                   res, data_paths=[str(path("unified", cfg))], model_files=[a.out], tags=["per-meter", a.meter, "variant"],
                   name=f"prediction-{a.meter}-{a.name}", registry_aliases=(), charts=False)
        print(json.dumps(st, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
