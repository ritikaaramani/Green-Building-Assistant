"""scripts/train_m2_version.py `finalize`: gate layout readable by promote.py --metrics-root, candidate record in the
history. Offline (fake per-horizon results in tmp folders; no training, no W&B; the committed history is not written)."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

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
    assert T.finalize("v9", "test candidate") == 0
    assert {r.id for r in promote.check_gates("gba-prediction", rep_dir)} == {"m2_h1_test_mae_vs_persistence", "m2_h24_test_mae_vs_persistence"}
    for rel in ("phase1/anomaly/metrics.json", "model1/models/final_metrics.json"):   # other models: byte copies
        assert (rep_dir / rel).read_bytes() == (REPO / "reports" / rel).read_bytes()
    r = V.get(V.load(), "gba-prediction", "v9")
    assert (r["status"], r["wandb_version"], r["dry_run"], r["aliases"]) == ("candidate", None, False, [])
    assert r["nulls"]["wandb_version"] == "not logged yet: W&B access pending"
    assert r["gates"]["status"] == "pass" and r["metrics"]["1"]["mae"] == 5.7
    assert set(r["data_md5"]) >= {"unified.meter_readings", "unified.weather_hourly", "unified.buildings", "model_files"}
    assert V.production(V.load(), "gba-prediction")["label"] == "v0"            # production untouched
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
