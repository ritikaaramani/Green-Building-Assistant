"""Backfill reports/phase3/model_versions.json with the model versions that already exist (read-only).

    python scripts/backfill_versions.py [--check]

Sources, all committed files (nothing is read from W&B, nothing is written to W&B):
* reports/phase1/tracking.json        - the four Phase 1 collections (run ids, logged_at, git_sha, `:production`)
* reports/phase1/tracking_meters.json - the 14 per-meter collections (run ids, promotion or refusal)
* reports/phase1/{prediction,prediction_meters}/metrics.json - Model 2 test metrics (v0 = the committed metrics)
* configs/phase1.yaml (splits), dvc.lock (md5 of each stage's data inputs and model files)
* configs/quality_gates.yaml via serving.registry.gate_status (gates on the committed metrics = v0's metrics)
* CLAUDE.md change log: the W&B facts recorded there and nowhere else (copied below in RECORDED, with the date):
  gba-prediction production = v0 (dry-run of scripts/promote.py, 2026-11-10) and the four train_variant.py versions of
  gba-prediction-gas / -water (W&B Registry read-only check, 2026-11-23).

Only records written by this script (`origin: "backfill"`) are replaced on a re-run; records and events added by
promote.py / rollback.py are kept. --check builds the records and compares them with the file without writing
(exit 1 if they differ). Unknown values are null with the reason in `nulls`; `sources` names where each value came from.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Optional

import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.green_building import versioning as V  # noqa: E402
from src.green_building.config import load_config  # noqa: E402
from src.green_building.serving import registry  # noqa: E402

TRACKING = "reports/phase1/tracking.json"
TRACKING_M = "reports/phase1/tracking_meters.json"
M2_METRICS = "reports/phase1/prediction/metrics.json"
M2M_METRICS = "reports/phase1/prediction_meters/metrics.json"
PHASE1 = {"efficiency": "efficiency", "prediction": "prediction", "anomaly": "anomaly", "performance": "performance"}
STAGE = {"efficiency": "efficiency", "prediction": "prediction", "anomaly": "anomaly", "performance": "performance",
         "prediction_m": "prediction_meters", "anomaly_m": "anomaly_meters"}

# W&B facts that exist only in CLAUDE.md's change log (read from W&B by a teammate on the date given).
RECORDED = {
    ("gba-prediction", "v0"): {"wandb_version": "v0", "source": "CLAUDE.md change log 2026-11-10: live dry-run of "
                               "scripts/promote.py 'gba-prediction v0 -> 2/2 PASS, alias already v0'"},
    ("gba-efficiency", "v0"): {"wandb_version": "v0", "source": "CLAUDE.md change log 2026-11-27: W&B Registry read-only "
                               "check, gba-efficiency has one version v0 (run krintimk), its peer_distributions.parquet md5 = "
                               "the model files of dvc.lock at V0_COMMIT"},
    ("gba-anomaly", "v0"): {"wandb_version": "v0", "source": "W&B API, read-only (2026-11-29): the wandb-registry-model/gba-anomaly version logged by run vnlnaz5s"},
}
# Models whose committed state moved on to a registered later version: their v0 record is built from the commit before
# that change (dvc.lock md5s, metrics folder reports/phase3/versions/<model>/v0 written by scripts/register_m1_version.py).
V0_COMMIT = {"gba-efficiency": "90823a3e9bae63728538a973e38266eccce3b449"}   # before 576b9ac, Model 1 dead-meter fix
VERSIONS = REPO / "reports" / "phase3" / "versions"
VARIANTS = [  # CLAUDE.md change log, entry "2026-11-13 (committed 2026-11-23) scripts/train_variant.py"
    {"model": "gba-prediction-water", "meter": "water", "label": "v1", "wandb_version": "v1", "variant": "depth6-lr0.1", "run": "ik5nkv8i"},
    {"model": "gba-prediction-water", "meter": "water", "label": "v2", "wandb_version": "v2", "variant": "depth10-lr0.03", "run": "ve1rrjs6"},
    {"model": "gba-prediction-gas", "meter": "gas", "label": "v1", "wandb_version": "v1", "variant": "depth6-lr0.1", "run": "55q0e7wl"},
    {"model": "gba-prediction-gas", "meter": "gas", "label": "v2", "wandb_version": "v2", "variant": "depth10-lr0.03", "run": "r2cavlgo"},
]
VARIANT_SRC = ("CLAUDE.md change log 2026-11-13 (committed 2026-11-23): scripts/train_variant.py --log, W&B Registry "
               "checked read-only 2026-11-23")


def _json(rel: str) -> dict:
    return json.loads((REPO / rel).read_text(encoding="utf-8"))


def _lock() -> dict:
    return yaml.safe_load((REPO / "dvc.lock").read_text(encoding="utf-8"))["stages"]


def data_name(p: str) -> str:
    """A dataset name without a file path: data/processed/unified/panel_hourly -> unified.panel_hourly."""
    p = p.removeprefix("data/processed/").removeprefix("data/").removesuffix(".parquet").removesuffix(".csv")
    return p.replace("reports/phase1/", "reports.").replace("/", ".")


def stage_md5(stage: str, lock_entry: Optional[dict] = None) -> dict[str, str]:
    """md5 of the stage's data inputs (deps under data/ or reports/*.csv) and of its model files (dvc.lock, or the
    given stage entry of an older dvc.lock)."""
    st = lock_entry or _lock()[stage]
    out = {data_name(d["path"]): d["md5"] for d in st["deps"]
           if d["path"].startswith(("data/", "artifacts/")) or d["path"].endswith(".csv")}
    for o in st["outs"]:
        if o["path"].startswith("artifacts/models/"):
            out["model_files"] = o["md5"]
    return out


def split_range(cfg: dict, name: str) -> list[str]:
    s, e = cfg["splits"][name]
    return [s, e]


def m2_metrics(test: dict, electricity: bool) -> dict[str, Any]:
    pb = (test.get("per_building") or {}).get("median_nmae") or {}
    if electricity:
        mae, pmae, unit = test["xgboost"]["mae"], test["persistence"]["mae"], "kWh"
    else:
        k = test.get("kwh_confirmed") or {}
        mae = (k.get("xgboost") or {}).get("mae")
        pmae = (k.get("persistence") or {}).get("mae")
        unit = "kWh" if mae is not None else None
    return {"mae": mae, "persistence_mae": pmae, "mae_unit": unit,
            "median_nmae": pb.get("xgboost"), "persistence_median_nmae": pb.get("persistence")}


def m2_test_set(cfg: dict, tests: dict[str, dict], electricity: bool) -> dict[str, Any]:
    rows = {h: (t["xgboost"]["rows"] if electricity else t.get("rows")) for h, t in tests.items()}
    return {"split": "test", "date_range": split_range(cfg, "test"), "rows": rows,
            "buildings": {h: t.get("buildings") for h, t in tests.items()},
            "description": "Phase 1 test split, eligible rows only (models.prediction.train.eligible); mae over all rows "
                           + ("(kWh)" if electricity else "of the series at the sites checked as kWh, when there are any")
                           + "; median_nmae = median over buildings of MAE / the building's mean use"}


def base_record(model: str, component: str, meter: str, label: str) -> dict[str, Any]:
    r = {f: None for f in V.FIELDS}
    r.update(model=model, component=component, meter=meter, label=label, aliases=[], dry_run=False,
             origin="backfill", nulls={}, sources={})
    return r


def null(r: dict, field: str, why: str) -> None:
    r[field] = None
    r["nulls"][field] = why


def phase1_record(comp: str, cfg: dict, tr: dict) -> dict[str, Any]:
    run = tr["runs"][comp]
    model = registry.registry_name(comp)
    r = base_record(model, comp, "electricity", "v0")
    rec = RECORDED.get((model, "v0"))
    if rec:
        r["wandb_version"] = rec["wandb_version"]
        r["sources"]["wandb_version"] = rec["source"]
    else:
        null(r, "wandb_version", f"not recorded in the repo: {TRACKING} records only the alias ({run['registry']}); "
                                 "to be filled from a read-only W&B API call once W&B access works")
    pinned = V0_COMMIT.get(model)
    entry = None
    if pinned:   # the stage entry of dvc.lock at that commit, saved by scripts/register_m1_version.py
        saved = json.loads((VERSIONS / model / "v0" / "dvc_lock_efficiency.json").read_text(encoding="utf-8"))
        assert saved["commit"] == pinned, saved["commit"]
        entry = saved["stage"]
    r.update(aliases=["production"], status="production", wandb_run_id=run["run_id"], git_sha=tr.get("git_sha"),
             created_at=tr.get("logged_at"), data_md5=stage_md5(STAGE[comp], entry), gates=registry.gate_status(comp))
    r["sources"].update(aliases=f"{TRACKING} runs.{comp}.registry", status=f"{TRACKING} runs.{comp}.registry",
                        wandb_run_id=f"{TRACKING} runs.{comp}.run_id", git_sha=f"{TRACKING} git_sha",
                        created_at=f"{TRACKING} logged_at (time the Phase 1 runs were logged)",
                        data_md5=f"dvc.lock stage {STAGE[comp]}", gates="configs/quality_gates.yaml on the committed metrics")
    r["trained_on"] = {"dataset": "BDG2 unified tables (real data)", "scenario": None,
                       "date_range": split_range(cfg, "train"), "buildings": None}
    r["sources"]["trained_on"] = "configs/phase1.yaml splits.train"
    for f, why in (("promoted_at", "time of the first promotion is not recorded in the repo"),
                   ("promoted_by", "not recorded in the repo"),
                   ("promotion_reason", f"not recorded; {TRACKING} records the run linked at :production"),
                   ("previous_version", "first version of the collection")):
        null(r, f, why)
    if comp == "prediction":
        m = _json(M2_METRICS)
        tests = {h: v["splits"]["test"] for h, v in m["horizons"].items()}
        r["trained_on"]["buildings"] = {h: v.get("train_buildings") for h, v in m["horizons"].items()}
        r["sources"]["trained_on"] += f"; buildings: {M2_METRICS} horizons.<h>.train_buildings"
        r["metrics"] = {h: m2_metrics(t, True) for h, t in tests.items()}
        r["metrics_test_set"] = m2_test_set(cfg, tests, True)
        r["sources"].update(metrics=f"{M2_METRICS} horizons.<h>.splits.test", metrics_test_set=f"{M2_METRICS}, configs/phase1.yaml")
    else:
        r["trained_on"]["buildings"] = None
        r["nulls"]["trained_on.buildings"] = "no single training-building count in this model's committed metrics"
        why = "the version metrics field is defined for Model 2 (MAE / median nMAE vs persistence); this model's quality " \
              "checks are in `gates`"
        null(r, "metrics", why)
        null(r, "metrics_test_set", why)
    r["notes"] = "Phase 1 model, trained on real data; the committed metrics and DVC outputs are this version's."
    if pinned:
        folder = VERSIONS / model / "v0"
        r["sources"]["data_md5"] = (f"dvc.lock stage {STAGE[comp]} at {pinned[:7]} (before the later version; "
                                    f"reports/phase3/versions/{model}/v0/dvc_lock_efficiency.json)")
        r["notes"] = (f"Phase 1 model, trained on real data. The committed metrics and DVC outputs are a later version's; this "
                      f"version's are at commit {pinned[:7]} and in reports/phase3/versions/{model}/v0.")
        if (folder / "series.json").exists():
            from src.green_building import quality_gates as qg
            from scripts.register_m1_version import test_set
            s = json.loads((folder / "series.json").read_text(encoding="utf-8"))
            r["metrics_test_set"] = test_set(s, cfg)
            r["nulls"].pop("metrics_test_set", None)
            r["sources"]["metrics_test_set"] = f"reports/phase3/versions/{model}/v0/series.json"
            res = [x for x in qg.evaluate_all(root=folder) if x.model == "M1" and x.meter is None]
            r["gates"] = V.gate_summary(res)
            r["sources"]["gates"] = f"configs/quality_gates.yaml (M1 gates) on reports/phase3/versions/{model}/v0"
    return r


def meter_record(key: str, cfg: dict, tm: dict) -> dict[str, Any]:
    kind, meter = key.split("_", 1)
    rec_t = tm[key]
    model = registry.registry_name(key)
    r = base_record(model, key, meter, "v0")
    promo = rec_t.get("promotion") or ""
    promoted = promo.startswith("production -> ")
    if promoted:
        r["wandb_version"] = promo.split("->")[1].split()[0]
        r["sources"]["wandb_version"] = f"{TRACKING_M} {key}.promotion"
        r["aliases"], r["status"] = ["production"], "production"
        r["promotion_reason"] = promo
        r["sources"]["promotion_reason"] = f"{TRACKING_M} {key}.promotion"
        null(r, "promoted_at", "not recorded in the repo (CLAUDE.md change log dates the per-meter promotions 2026-11-12)")
        null(r, "promoted_by", "not recorded in the repo")
    else:
        null(r, "wandb_version", f"linked to {rec_t.get('registry')} but the version number is not recorded "
                                 f"({TRACKING_M} records only the refusal); to be read from W&B once access works")
        r["status"] = "candidate"
        r["notes"] = f"Promotion {promo}"
    r["sources"].update(status=f"{TRACKING_M} {key}.promotion", aliases=f"{TRACKING_M} {key}.promotion")
    r["wandb_run_id"] = rec_t["run_id"]
    r["sources"]["wandb_run_id"] = f"{TRACKING_M} {key}.run_id"
    null(r, "git_sha", f"{TRACKING_M} records no git SHA for the per-meter runs")
    null(r, "created_at", f"{TRACKING_M} records no time (CLAUDE.md change log dates the per-meter W&B logging 2026-11-12)")
    null(r, "previous_version", "first version of the collection")
    r["data_md5"] = stage_md5(STAGE[f"{kind}_m"])
    r["sources"]["data_md5"] = f"dvc.lock stage {STAGE[kind + '_m']} (model_files = the folder of all meters' models)"
    r["trained_on"] = {"dataset": "BDG2 unified tables (real data)", "scenario": None,
                       "date_range": split_range(cfg, "train"), "buildings": None}
    r["nulls"]["trained_on.buildings"] = "the per-meter metrics record no training-building count"
    r["sources"]["trained_on"] = "configs/phase1.yaml splits.train"
    r["gates"] = registry.gate_status(key)
    r["sources"]["gates"] = "configs/quality_gates.yaml on the committed metrics (a known exception counts as failed)"
    if kind == "prediction":
        mm = _json(M2M_METRICS)["meters"][meter]
        tests = {h: v["full"]["splits"]["test"] for h, v in mm["horizons"].items() if "splits" in v.get("full", {})}
        r["metrics"] = {h: m2_metrics(t, False) for h, t in tests.items()}
        r["metrics_test_set"] = m2_test_set(cfg, tests, False)
        r["sources"].update(metrics=f"{M2M_METRICS} meters.{meter}.horizons.<h>.full.splits.test",
                            metrics_test_set=f"{M2M_METRICS}, configs/phase1.yaml")
    else:
        why = "the version metrics field is defined for Model 2; Model 3's quality checks are in `gates`"
        null(r, "metrics", why)
        null(r, "metrics_test_set", why)
    r["notes"] = ((r["notes"] + " ") if r["notes"] else "") + "Per-meter model (stage " + STAGE[kind + "_m"] + "), real data."
    return r


def variant_record(v: dict, cfg: dict) -> dict[str, Any]:
    comp = registry.component("prediction", v["meter"])
    r = base_record(v["model"], comp, v["meter"], v["label"])
    r.update(wandb_version=v["wandb_version"], aliases=(["latest"] if v["label"] == "v2" else []), status="candidate",
             wandb_run_id=v["run"], created_at="2026-11-13")
    for f in ("wandb_version", "aliases", "status", "wandb_run_id", "created_at"):
        r["sources"][f] = VARIANT_SRC
    r["trained_on"] = {"dataset": "BDG2 unified tables (real data)", "scenario": None,
                       "date_range": split_range(cfg, "train"), "buildings": None}
    r["nulls"]["trained_on.buildings"] = "not recorded in the repo"
    r["sources"]["trained_on"] = "scripts/train_variant.py: same data, split and seed as the published per-meter model"
    null(r, "data_md5", "the variant's model files were written to --out and are not tracked by DVC; its inputs are the "
                        "same DVC outputs as v0 of this collection")
    null(r, "git_sha", "not recorded in the repo")
    null(r, "metrics", "logged to the W&B run only, not committed; to be read from W&B once access works")
    null(r, "metrics_test_set", "see metrics")
    r["gates"] = {"status": "unavailable", "passed": 0, "total": 0, "failed": [],
                  "reason": "no committed metrics for this variant (train_variant.py writes to --out, not reports/)"}
    r["sources"]["gates"] = "no metrics file for this version"
    null(r, "previous_version", "never promoted")
    r["notes"] = (f"Hyperparameter variant {v['variant']} from scripts/train_variant.py (unpromoted). "
                  + ("W&B gave it the automatic `latest` alias as the newest version: serving must keep using "
                     "`production` (GBA_MODEL_ALIAS=latest would serve this variant)." if v["label"] == "v2" else ""))
    return r


def build() -> list[dict[str, Any]]:
    cfg = load_config()
    tr, tm = _json(TRACKING), _json(TRACKING_M)
    recs = [phase1_record(c, cfg, tr) for c in PHASE1]
    recs += [meter_record(k, cfg, tm) for k in sorted(tm)]
    recs += [variant_record(v, cfg) for v in VARIANTS]
    for r in recs:
        V.validate_record(r)
    return recs


# Set by promote.py / rollback.py after the first backfill; a re-run keeps them (with their nulls/sources entries).
LIFECYCLE = ("status", "aliases", "previous_version", "promoted_at", "promoted_by", "promotion_reason", "rollback_reason")


def keep_lifecycle(new: list[dict[str, Any]], existing: list[dict[str, Any]]) -> None:
    old = {(r["model"], r["label"]): r for r in existing if r.get("origin") == "backfill"}
    for r in new:
        o = old.get((r["model"], r["label"]))
        if not o:
            continue
        for f in LIFECYCLE:
            r[f] = o.get(f)
            for side in ("nulls", "sources"):
                r[side].pop(f, None)
                if f in o.get(side, {}):
                    r[side][f] = o[side][f]


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Backfill the model version history from committed files (read-only).")
    ap.add_argument("--check", action="store_true", help="compare with the history file, write nothing")
    args = ap.parse_args(argv)
    new = build()
    data = V.load()
    keep_lifecycle(new, data["versions"])
    kept = [r for r in data["versions"] if r.get("origin") != "backfill"]
    keys = {(r["model"], r["label"]) for r in kept}
    merged = kept + [r for r in new if (r["model"], r["label"]) not in keys]
    if args.check:
        old = sorted((r for r in data["versions"] if r.get("origin") == "backfill"), key=lambda r: (r["model"], r["label"]))
        same = old == sorted((r for r in new if (r["model"], r["label"]) not in keys), key=lambda r: (r["model"], r["label"]))
        print("history up to date" if same else "history differs from the committed sources: re-run without --check")
        return 0 if same else 1
    first = not data["versions"]
    data["versions"] = merged
    if first:
        V.add_event(data, "backfill", by="scripts/backfill_versions.py", records=len(new), dry_run=False,
                    reason="records of the versions that existed before Phase 3 versioning, from committed files")
    p = V.save(data)
    print(f"{len(new)} backfilled records ({len(V.collections(data))} collections) -> {p.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
