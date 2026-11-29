import numpy as np
import pandas as pd
import pytest

from src.green_building.models.prediction.train import metrics, nmbe_pct, per_building, median_nmbe_pct


@pytest.mark.parametrize("actual,predicted,expected", [
    ([100, 200], [90, 180], 10.0),
    ([100, 200], [110, 220], -10.0),
    ([100, 200], [90, 210], 0.0),
    ([100, np.nan, 200, 100], [90, 20, np.inf, 90], 10.0),
    ([0, 0], [1, 2], None),
    ([], [], None),
    ([-1], [0], None),
    ([np.nan], [1], None),
])
def test_nmbe(actual, predicted, expected):
    result = nmbe_pct(actual, predicted)
    if expected is None:
        assert result is None
    else:
        assert result == pytest.approx(expected)


def test_shape_mismatch():
    with pytest.raises(ValueError):
        nmbe_pct([1, 2], [1])


def test_metrics_integration():
    result = metrics(np.array([100, 200]), np.array([90, 180]))
    assert result["nmbe_pct"] == pytest.approx(10)
    assert result["mae"] == pytest.approx(15)
    assert result["rows"] == 2


def test_per_building_integration():
    frame = pd.DataFrame({"building_id": ["a", "a", "b", "c"],
                          "actual": [100, 200, 100, 0], "xgboost": [90, 180, 120, 1]})
    result = per_building(frame, ["xgboost"]).set_index("building_id")
    assert result.loc["a", "xgboost_nmbe_pct"] == pytest.approx(10)
    assert result.loc["b", "xgboost_nmbe_pct"] == pytest.approx(-20)
    assert pd.isna(result.loc["c", "xgboost_nmbe_pct"])
    assert median_nmbe_pct(result["xgboost_nmbe_pct"]) == pytest.approx(-5)
    assert median_nmbe_pct(pd.Series([None])) is None
