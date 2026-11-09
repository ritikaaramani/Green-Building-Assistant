"""Data contracts for the unified BDG2 tables + cross-check against bdg2_integrated.parquet.

Every check returns {"passed": bool, ...details}. `validate_all` writes
reports/phase1/data/validation.json and is a DVC stage (`validate_data`).
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

from src.green_building.config import load_config, path
from src.green_building.data.unified import OBS_OBSERVED


def _check(passed: bool, **details: Any) -> dict[str, Any]:
    return {"passed": bool(passed), **details}


def check_readings(out_dir: Path, meters: list[str], n_hours: int) -> dict[str, dict]:
    dataset = ds.dataset(out_dir / "meter_readings", format="parquet", partitioning="hive")
    results = {}
    for meter in meters:
        df = dataset.to_table(columns=["building_id", "timestamp", "value", "obs_status"],
                              filter=ds.field("meter_type") == meter).to_pandas()
        n_b = df["building_id"].nunique()
        dup = int(df.duplicated(["building_id", "timestamp"]).sum())
        status_ok = bool(((df["obs_status"] == OBS_OBSERVED) == df["value"].notna()).all())
        results[f"readings_{meter}"] = _check(
            len(df) == n_b * n_hours and dup == 0 and status_ok and not (df["value"] < 0).any(),
            rows=len(df), buildings=n_b, expected_rows=n_b * n_hours, duplicate_keys=dup,
            status_consistent=status_ok, negative_values=int((df["value"] < 0).sum()),
            missing_pct=round(100 * float(df["value"].isna().mean()), 3))
    return results


def compare_reference(out_dir: Path, reference: Path, meters: list[str]) -> dict[str, Any]:
    """Value-for-value comparison with the team's bdg2_integrated.parquet (long format)."""
    if not reference.exists():
        return _check(True, skipped="reference parquet not present")
    ref_ds = ds.dataset(reference, format="parquet")
    ours = ds.dataset(out_dir / "meter_readings", format="parquet", partitioning="hive")
    per_meter, total_rows, total_mismatch = {}, 0, 0
    for meter in meters:
        r = ref_ds.to_table(columns=["building_id", "timestamp", "consumption"],
                            filter=ds.field("meter_type") == meter).to_pandas()
        o = ours.to_table(columns=["building_id", "timestamp", "value"],
                          filter=ds.field("meter_type") == meter).to_pandas()
        r["building_id"] = r["building_id"].astype(str)
        o["building_id"] = o["building_id"].astype(str)
        m = o.merge(r, on=["building_id", "timestamp"], how="outer", indicator=True)
        only_ours, only_ref = int((m["_merge"] == "left_only").sum()), int((m["_merge"] == "right_only").sum())
        a, b = m["value"].to_numpy(), m["consumption"].to_numpy()
        same = (np.isnan(a) & np.isnan(b)) | np.isclose(a, b, rtol=1e-9, atol=1e-9, equal_nan=False)
        mismatch = int((~same).sum())
        per_meter[meter] = {"rows_ours": len(o), "rows_reference": len(r), "only_ours": only_ours,
                            "only_reference": only_ref, "value_mismatches": mismatch}
        total_rows += len(o)
        total_mismatch += mismatch + only_ours + only_ref
    return _check(total_mismatch == 0, rows=total_rows, mismatches=total_mismatch, per_meter=per_meter)


def validate_all(cfg: dict | None = None, root: Path | None = None, reference: bool = True) -> dict[str, Any]:
    cfg = cfg or load_config()
    out_dir = path("unified", cfg, root)
    meters = cfg["meters"]
    checks: dict[str, dict] = {}

    b = pd.read_parquet(out_dir / "buildings.parquet")
    meta = pd.read_csv(path("raw_metadata", cfg, root))
    checks["buildings_unique"] = _check(b["building_id"].is_unique and len(b) == len(meta), rows=len(b), metadata_rows=len(meta))

    w = pd.read_parquet(out_dir / "weather_hourly.parquet")
    n_hours = w["timestamp"].nunique()
    n_sites = w["site_id"].nunique()
    checks["weather_grid"] = _check(len(w) == n_hours * n_sites and not w.duplicated(["site_id", "timestamp"]).any()
                                    and set(b["site_id"]) <= set(w["site_id"]),
                                    rows=len(w), sites=n_sites, hours=n_hours,
                                    observed_rows=int(w["row_in_source"].sum()))

    checks.update(check_readings(out_dir, meters, n_hours))

    a = pd.read_parquet(out_dir / "meter_availability.parquet")
    checks["availability_grid"] = _check(len(a) == len(b) * len(meters) and not a.duplicated(["building_id", "meter_type"]).any(),
                                         rows=len(a), installed_series=int(a["installed"].sum()))

    panel = ds.dataset(out_dir / "panel_hourly", format="parquet", partitioning="hive")
    n_panel = panel.count_rows()
    cols = panel.schema.names
    summed = [c for c in cols if "total" in c.lower() or c.lower() in {"consumption", "energy"}]
    dup_total = 0
    for site in sorted(b["site_id"].unique()):
        keys = panel.to_table(columns=["building_id", "timestamp"], filter=ds.field("site_id") == site).to_pandas()
        dup_total += int(keys.duplicated().sum())
    checks["panel_grid"] = _check(n_panel == len(b) * n_hours and dup_total == 0, rows=n_panel,
                                  expected_rows=len(b) * n_hours, duplicate_keys=dup_total)
    checks["panel_units_never_summed"] = _check(not summed and all(m in cols for m in meters),
                                                meter_columns=[m for m in meters if m in cols], suspicious_columns=summed)
    # missing readings were not zero-filled: panel null count == readings null count (electricity)
    elec_nulls = int(panel.to_table(columns=["electricity", "has_electricity"]).to_pandas()
                     .query("has_electricity")["electricity"].isna().sum())
    rd = ds.dataset(out_dir / "meter_readings", format="parquet", partitioning="hive")
    rd_nulls = int(rd.to_table(columns=["value"], filter=ds.field("meter_type") == "electricity").to_pandas()["value"].isna().sum())
    checks["missing_not_zero_filled"] = _check(elec_nulls == rd_nulls, panel_electricity_nulls=elec_nulls, readings_electricity_nulls=rd_nulls)

    d = pd.read_parquet(out_dir / "building_daily.parquet")
    gated = all(not (d[f"{m}_total"].notna() & (d[f"{m}_hours"] < cfg["data"]["daily_min_hours"])).any()
                for m in meters if f"{m}_total" in d)
    checks["daily_grid"] = _check(len(d) == len(b) * d["date"].nunique() and not d.duplicated(["building_id", "date"]).any() and gated,
                                  rows=len(d), days=int(d["date"].nunique()), coverage_gate_respected=gated)

    if reference:
        checks["matches_bdg2_integrated_reference"] = compare_reference(out_dir, path("reference_integrated", cfg, root), meters)

    result = {"generated": datetime.now(timezone.utc).isoformat(), "passed": all(c["passed"] for c in checks.values()),
              "checks": checks}
    rep = path("reports", cfg, root) / "data"
    rep.mkdir(parents=True, exist_ok=True)
    (rep / "validation.json").write_text(json.dumps(result, indent=2, default=str))
    return result
