"""serving/registry.py alias guard: only `production` is served unless GBA_ALLOW_NON_PRODUCTION_ALIAS=1. Offline: W&B
is stubbed, nothing is downloaded."""
from __future__ import annotations

import logging

import pytest

from src.green_building.serving import registry


class _Art:
    version = "v2"
    metadata = {"git_sha": "abc"}


@pytest.fixture
def env(monkeypatch):
    for k in ("GBA_MODEL_ALIAS", registry.ALLOW_ALIAS_ENV, "GBA_MODEL_SOURCE", "WANDB_MODE"):
        monkeypatch.delenv(k, raising=False)
    calls = []
    monkeypatch.setattr(registry, "wandb_allowed", lambda: True)
    monkeypatch.setattr(registry, "_fetch_artifact", lambda c: calls.append(registry.alias()) or _Art())
    registry.reset()
    yield monkeypatch, calls
    registry.reset()


@pytest.mark.parametrize("value", ["latest", "v2", "staging"])
def test_non_production_alias_is_refused_with_a_clear_error(env, caplog, value):
    mp, calls = env
    mp.setenv("GBA_MODEL_ALIAS", value)
    with caplog.at_level(logging.ERROR, logger=registry.log.name):
        with pytest.raises(registry.AliasNotAllowedError, match=f"GBA_MODEL_ALIAS='{value}' refused"):
            registry.source("prediction")
    assert calls == [] and "prediction model not served" in caplog.text and registry.ALLOW_ALIAS_ENV in caplog.text
    with pytest.raises(registry.AliasNotAllowedError):   # nothing cached: the next call is refused again
        registry.source("prediction")


@pytest.mark.parametrize("value", [None, "", "production"])
def test_production_is_served(env, value):
    mp, calls = env
    if value is not None:
        mp.setenv("GBA_MODEL_ALIAS", value)
    src = registry.source("prediction")
    assert (src.source, src.name, calls) == ("wandb", "gba-prediction:production", ["production"])


@pytest.mark.parametrize("flag,ok", [("1", True), ("0", False), ("true", False)])
def test_explicit_opt_in_allows_another_alias(env, flag, ok):
    mp, calls = env
    mp.setenv("GBA_MODEL_ALIAS", "latest")
    mp.setenv(registry.ALLOW_ALIAS_ENV, flag)
    if ok:
        assert registry.source("prediction").name == "gba-prediction:latest" and calls == ["latest"]
    else:
        with pytest.raises(registry.AliasNotAllowedError):
            registry.source("prediction")
