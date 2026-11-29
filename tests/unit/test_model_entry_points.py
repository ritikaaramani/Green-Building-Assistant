"""Every integrated model folder has model.py / train.py / test.py, and they point at the pipeline's own code."""
from __future__ import annotations

import importlib

import pytest

from src.green_building.models.common.checks import Checks

MODELS = ["efficiency", "prediction", "anomaly", "performance"]


@pytest.mark.parametrize("name", MODELS)
@pytest.mark.parametrize("part", ["model", "train", "test"])
def test_entry_point_exists(name, part):
    mod = importlib.import_module(f"src.green_building.models.{name}.{part}")
    assert mod.__doc__
    if part == "train":
        assert callable(mod.run)
    if part == "test":
        assert callable(mod.main)


def test_model_modules_reuse_pipeline_code():
    from src.green_building.models.anomaly import detector, model as m3
    from src.green_building.models.efficiency import benchmark, model as m1
    from src.green_building.models.performance import analysis, model as m4
    from src.green_building.models.prediction import model as m2, train
    assert m1.band_of is benchmark.band_of and m2.build_design is train.build_design
    assert m3.score is detector.score and m4.predict_cp is analysis.predict_cp


def test_card_fit_matches_changepoint_fit():
    import numpy as np
    import pandas as pd
    from src.green_building.models.performance import model as m4
    rng = np.random.default_rng(0)
    T = rng.uniform(-5, 30, 400)
    wk = (np.arange(400) % 7 >= 5).astype(float)
    y = 100 + 10 * wk + 3 * np.maximum(0, 12 - T) + 4 * np.maximum(0, T - 20) + rng.normal(0, 1, 400)
    fit = m4.fit_changepoint(T, y, wk, np.arange(5, 26, 1.0))
    card = pd.Series({"model_form": fit["form"], "heating_balance_c": fit["th"], "cooling_balance_c": fit["tc"],
                      "baseload_daily": fit["baseload"], "weekend_offset_daily": fit["weekend_offset"],
                      "heating_slope_per_c_day": fit["heating_slope"], "cooling_slope_per_c_day": fit["cooling_slope"]})
    assert np.allclose(m4.predict_cp(m4.card_fit(card), T, wk), m4.predict_cp(fit, T, wk))


def test_checks_table():
    c = Checks("t")
    assert c.add("a", 1.0, 1.0 + 1e-9) and not c.add("b", 1.0, 1.1)
    c.info("ref", 0.3)
    assert not c.ok and not c.report()
