"""scripts/train_m2_version.py `finalize`: gate layout readable by promote.py --metrics-root, candidate record in the
history. Offline (fake per-horizon results in tmp folders; no training, no W&B; the committed history is not written)."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts import promote
from scripts import train_m2_version as T
from src.green_building import quality_gates as qg
from src.green_building import versioning as V

REPO = Path(__file__).resolve().parents[2]


def _fake_result(h: str, mae: float, pers: float) -> dict:
    s = {"rows": 100, "mae": mae, "rmse": mae * 2, "r2": 0.9}
    return {"train_sample_rows": 1000, "train_buildings": 10, "best_iteration": 5, "target_clip_ratio": 3.0,
            "features": ["lag_1h", "x_gas_lag"], "seconds": 1.0, "top_features": {"lag_1h": 0.5}, "git_sha": "abc",
            "generated": "2026-11-27T00:00:00+00:00",
            "splits": {"test": {"xgboost": s, "persistence": {**s, "mae": pers}, "buildings": 10,
                                "comparison_same_rows": {"v9": {"mae": mae, "median_nmae": 0.05},
                                                         "v0": {"mae": mae + 0.1, "median_nmae": 0.051},
                                                         "persistence": {"mae": pers, "median_nmae": 0.06}}}},
            "test_set": {"rows": 100, "buildings": 10, "description": "fake"}}


@pytest.fixture
def setup(monkeypatch, tmp_path):
    monkeypatch.delenv(qg.ENV_ROOT, raising=False)
    hist = tmp_path / "history.json"
    shutil.copy(REPO / "reports" / "phase3" / "model_versions.json", hist)
    monkeypatch.setenv(V.ENV_FILE, str(hist))
    model_dir, rep_dir = tmp_path / "models" / "v9", tmp_path / "reports" / "v9"
    model_dir.mkdir(parents=True)
    (model_dir / "xgb_h1.json").write_text("{}")
    monkeypatch.setattr(T, "dirs", lambda label: (model_dir, rep_dir))
    return hist, model_dir, rep_dir


def _write_results(rep_dir: Path, mae1: float, pers1: float) -> None:
    rep_dir.mkdir(parents=True, exist_ok=True)
    for h, (m, p) in {"1": (mae1, pers1), "24": (11.5, 15.0)}.items():
        (rep_dir / f"m2_electricity_h{h}.json").write_text(json.dumps(_fake_result(h, m, p)))


def test_finalize_writes_gate_layout_and_candidate_record(setup):
    hist, model_dir, rep_dir = setup
    _write_results(rep_dir, 5.7, 7.0)
    prod = V.production(V.load(), "gba-prediction")["label"]
    assert T.finalize("v9", "test candidate") == 0
    assert {r.id for r in promote.check_gates("gba-prediction", rep_dir)} == {"m2_h1_test_mae_vs_persistence", "m2_h24_test_mae_vs_persistence"}
    for rel in ("phase1/anomaly/metrics.json", "model1/models/final_metrics.json"):   # other models: byte copies
        assert (rep_dir / rel).read_bytes() == (REPO / "reports" / rel).read_bytes()
    r = V.get(V.load(), "gba-prediction", "v9")
    assert (r["status"], r["wandb_version"], r["dry_run"], r["aliases"]) == ("candidate", None, False, [])
    assert r["nulls"]["wandb_version"] == "not logged yet: W&B access pending"
    assert r["gates"]["status"] == "pass" and r["metrics"]["1"]["mae"] == 5.7
    assert set(r["data_md5"]) >= {"unified.meter_readings", "unified.weather_hourly", "unified.buildings", "model_files"}
    assert V.production(V.load(), "gba-prediction")["label"] == prod            # production untouched
    ev = V.load()["events"][-1]
    assert (ev["action"], ev["dry_run"], ev["wandb_version"]) == ("register", False, None)


def test_finalize_records_a_failed_gate(setup):
    hist, model_dir, rep_dir = setup
    _write_results(rep_dir, 8.0, 7.0)                                            # worse than persistence at h1
    assert T.finalize("v9", "worse candidate") == 0
    r = V.get(V.load(), "gba-prediction", "v9")
    assert r["status"] == "candidate" and r["gates"]["status"] == "fail"


def test_v0_label_is_refused():
    with pytest.raises(SystemExit):
        T.main(["train", "--label", "v0", "--horizon", "1"])
    with pytest.raises(SystemExit):
        T.main(["finalize", "--label", "x1", "--notes", "n"])


def test_dir_md5_is_stable(tmp_path):
    (tmp_path / "a.json").write_text("1")
    assert T._dir_md5(tmp_path) == T._dir_md5(tmp_path)


# ------------------------------------------------------------------ --scenario (v2)
def _fake_scenario(tmp_path: Path, weather_change: bool = False):
    idx = pd.date_range("2017-06-30 22:00", periods=6, freq="h")            # 2 real hours, then 4 H2 hours
    unified = tmp_path / "unified"
    unified.mkdir()
    w = pd.DataFrame({"site_id": "S", "timestamp": idx, "airTemperature": np.arange(6.0)})
    w.to_parquet(unified / "weather_hourly.parquet")
    sc = tmp_path / "scenarios" / "demo"
    sc.mkdir(parents=True)
    ws = w[w["timestamp"] >= "2017-07-01"].copy()
    if weather_change:
        ws["airTemperature"] += 4.0
    ws.to_parquet(sc / "weather_hourly.parquet")
    h2 = idx[idx >= "2017-07-01"]
    r = pd.DataFrame({"building_id": ["A"] * 4 + ["B"] * 4, "meter_type": "electricity", "timestamp": list(h2) * 2,
                      "value": [1.0, 1.0, 1.3, 1.3, 2.0, 2.0, 2.0, 2.0]})
    r.to_parquet(sc / "meter_readings.parquet")
    (sc / "manifest.json").write_text(json.dumps({"start": "2017-07-01 02:00", "factor": 1.3,
                                                  "affected": {"electricity": ["A"]}}))
    y = pd.DataFrame({"A": [1.0] * 6, "B": [2.0] * 6}, index=idx)
    return unified, tmp_path / "scenarios", y


def test_apply_scenario_replaces_only_the_h2_block(monkeypatch, tmp_path):
    unified, scen, y = _fake_scenario(tmp_path)
    monkeypatch.setattr(T, "SCENARIOS", scen)
    out = T.apply_scenario(y, {}, "demo", unified)
    assert y["A"].tolist() == pytest.approx([1.0, 1.0, 1.0, 1.0, 1.3, 1.3]) and y["B"].tolist() == [2.0] * 6
    assert out["changed_cells"]["electricity"] == {"cells": 2, "buildings": 1, "first": "2017-07-01 02:00:00"}
    assert out["drift_start"] == "2017-07-01 02:00" and out["affected"]["electricity"] == ["A"]


def test_apply_scenario_refuses_a_weather_change(monkeypatch, tmp_path):
    unified, scen, y = _fake_scenario(tmp_path, weather_change=True)
    monkeypatch.setattr(T, "SCENARIOS", scen)
    with pytest.raises(ValueError, match="changes the weather"):
        T.apply_scenario(y, {}, "demo", unified)


def test_scenario_needs_a_cutoff_and_a_cutoff_inside_the_drift():
    with pytest.raises(SystemExit):
        T.main(["train", "--label", "v2", "--horizon", "24", "--scenario", "new_equipment"])
    ts = pd.date_range("2017-10-29 22:00", periods=4, freq="h")
    assert T._h(ts, "2017-10-30", None).tolist() == [False, False, True, True]
    assert T._h(ts, None, "2017-10-30").tolist() == [True, True, False, False]


def test_finalize_records_the_scenario(setup):
    hist, model_dir, rep_dir = setup
    _write_results(rep_dir, 5.7, 7.0)
    for h in ("1", "24"):
        p = rep_dir / f"m2_electricity_h{h}.json"
        r = json.loads(p.read_text())
        r.update(scenario="new_equipment", cutoff="2017-10-30", drift_start="2017-09-04")
        r["test_set"].update(split="held-out drifted weeks", date_range=["2017-10-30", "2018-01-01"])
        p.write_text(json.dumps(r))
    assert T.finalize("v9", "manual demo experiment") == 0
    r = V.get(V.load(), "gba-prediction", "v9")
    assert r["trained_on"]["scenario"] == "new_equipment" and r["trained_on"]["date_range"] == ["2016-01-01", "2017-10-30"]
    assert "synthetic drift" in r["trained_on"]["dataset"] and "monitoring.scenarios" in r["data_md5"]
    assert r["metrics_test_set"]["split"] == "held-out drifted weeks"
    assert r["metrics_test_set"]["date_range"] == ["2017-10-30", "2018-01-01"]
    assert (r["status"], r["wandb_version"], r["dry_run"]) == ("candidate", None, False)
