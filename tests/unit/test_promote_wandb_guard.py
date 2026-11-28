"""promote.move_alias never moves a real alias under WANDB_MODE=disabled/offline, and the test-wide fixture
(tests/conftest.py) blocks the real wandb.Api."""
from __future__ import annotations

import pytest

from scripts import promote


@pytest.mark.parametrize("mode", ["disabled", "offline"])
def test_real_alias_move_refused_without_wandb(monkeypatch, mode):
    monkeypatch.setenv("WANDB_MODE", mode)
    with pytest.raises(RuntimeError, match="refused to move gba-prediction:production"):
        promote.move_alias("gba-prediction", "v2", "production", dry_run=False)


def test_tests_cannot_reach_the_real_wandb_api():
    wandb = pytest.importorskip("wandb")
    with pytest.raises(RuntimeError, match="must not call the real wandb.Api"):
        wandb.Api()
