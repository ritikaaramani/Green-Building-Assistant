"""scripts/promote.py must refuse every promotion until the Phase 2 Part 1 quality gates exist."""
from __future__ import annotations

import pytest

from scripts import promote


def test_check_gates_is_not_implemented_yet():
    with pytest.raises(NotImplementedError, match="not implemented yet"):
        promote.check_gates("gba-prediction", {"test": {"1": {"xgboost": {"mae": 5.77}}}})


def test_main_refuses_before_touching_wandb(monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(promote, "move_alias", lambda *a, **k: pytest.fail("the alias must not move while gates are missing"))
    metrics = tmp_path / "metrics.json"
    metrics.write_text("{}")
    assert promote.main(["--model", "gba-prediction", "--version", "v1", "--metrics", str(metrics)]) == 2
    err = capsys.readouterr().err
    assert "refused" in err and "quality gates" in err and "gba-prediction" in err


def test_argument_errors():
    with pytest.raises(SystemExit):
        promote.main(["--model", "gba-prediction", "--version", "latest"])
    with pytest.raises(SystemExit):
        promote.main(["--model", "not-a-model", "--version", "v1"])
    with pytest.raises(FileNotFoundError):
        promote.main(["--model", "gba-anomaly", "--version", "v1", "--metrics", "does/not/exist.json"])
