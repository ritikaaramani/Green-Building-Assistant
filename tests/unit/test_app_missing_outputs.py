"""A missing Model 1 / Model 4 output file must give 503 "not available", never stand-in rows.

Before this test, api/app.py efficiency() and performance() built a row for every building with fixed values
(band "typical", percentile 52, test CV(RMSE) 0.1864, ...) when the parquet file was missing, so a failed download
would have shown invented model results. Runs without DVC data: OUTPUTS points at an empty folder.
"""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from src.green_building.api import app as app_module


@pytest.fixture
def no_outputs(tmp_path, monkeypatch):
    monkeypatch.setattr(app_module, "OUTPUTS", tmp_path)
    app_module.efficiency.cache_clear()
    app_module.performance.cache_clear()
    yield
    app_module.efficiency.cache_clear()   # never leave the empty-folder result cached for later tests
    app_module.performance.cache_clear()


@pytest.mark.parametrize("loader", ["efficiency", "performance"])
def test_loader_raises_instead_of_inventing_rows(no_outputs, loader):
    with pytest.raises(FileNotFoundError):
        getattr(app_module, loader)()


@pytest.mark.parametrize("route", ["/api/efficiency", "/api/performance"])
def test_route_answers_503_not_available(no_outputs, route):
    r = TestClient(app_module.app).get(route)
    assert r.status_code == 503, r.text
    assert "not available" in r.json()["detail"]
    for invented in ('"typical"', "52.0", "0.1864"):
        assert invented not in r.text
