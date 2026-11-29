"""scripts/train_variant.py: argument handling and that a variant is linked without any Registry alias."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("train_variant", ROOT / "scripts" / "train_variant.py")
tv = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tv)


def test_variant_is_logged_without_alias_and_without_charts(monkeypatch, tmp_path):
    seen = {}
    monkeypatch.setattr(tv, "train", lambda meter, ov, out: {"xgb": {"max_depth": 6}, "changed": ov, "horizons": {}})
    import src.green_building.tracking.wandb_utils as wu
    monkeypatch.setattr(wu, "track", lambda *a, **k: seen.update(k) or {"status": "stub"})
    assert tv.main(["--meter", "water", "--name", "d6", "--set", "max_depth=6", "--out", str(tmp_path), "--log"]) == 0
    assert seen["registry_aliases"] == () and seen["charts"] is False and seen["name"] == "prediction-water-d6"


def test_overrides_are_typed(monkeypatch, tmp_path):
    got = {}
    monkeypatch.setattr(tv, "train", lambda meter, ov, out: got.update(ov) or {})
    tv.main(["--meter", "gas", "--name", "x", "--set", "max_depth=6", "--set", "learning_rate=0.1", "--out", str(tmp_path)])
    assert got == {"max_depth": 6, "learning_rate": 0.1}


def test_electricity_is_refused(tmp_path):
    with pytest.raises(SystemExit):
        tv.main(["--meter", "electricity", "--name", "x", "--out", str(tmp_path)])
