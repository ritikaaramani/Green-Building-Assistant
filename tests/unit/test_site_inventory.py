"""Site helpers that need no DVC data: feature inventory parsing (docs/FEATURE_INVENTORY.md) and model cards."""
from __future__ import annotations

from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.green_building.api import site


def test_leakage_and_external_checks_never_listed_as_features():
    for m in ("M2", "M3", "M4"):
        used = {u["column"] for u in site.features_for(m)["used"]}
        assert not used & {"eui", "site_eui", "source_eui", "energystarscore", "rating"}, m
    not_used = {u["column"]: u["why"] for u in site.features_for("M2")["not_used"]}
    assert all("Leakage" in not_used[c] for c in ("eui", "site_eui", "source_eui"))
    m1 = {u["column"]: u["as"] for u in site.features_for("M1")["used"]}
    assert "external check only" in m1["energystarscore"] and "external check only" in m1["rating"]


def test_every_model_has_features_and_segments_name_only_that_model():
    for m in ("M1", "M2", "M3", "M4"):
        f = site.features_for(m)
        assert f["used"], m
        assert all(not u["as"].startswith(("M1", "M2", "M3", "M4")) for u in f["used"]), m


def test_model_cards_served_and_no_traversal():
    app = FastAPI()
    app.include_router(site.cards_router)
    c = TestClient(app)
    for card in ("M1_efficiency.md", "M2_prediction.md", "M3_anomaly.md", "M4_performance.md"):
        r = c.get(f"/model-cards/{card}")
        assert r.status_code == 200 and r.text.startswith("# Model card")
    assert c.get("/model-cards/..%2FTRACKING.md").status_code == 404
    assert c.get("/model-cards/missing.md").status_code == 404
