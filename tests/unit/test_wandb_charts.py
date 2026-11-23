"""W&B charts (tracking/charts.py): built from the committed metrics without network; failures never break tracking."""
from __future__ import annotations

import json

import pytest

pytest.importorskip("wandb")

from src.green_building.config import ROOT  # noqa: E402
from src.green_building.tracking import charts, log_charts  # noqa: E402
from src.green_building.tracking.wandb_utils import log_charts as log_into  # noqa: E402

REP = ROOT / "reports" / "phase1"


def _m(rel: str) -> dict:
    return json.loads((REP / rel).read_text(encoding="utf-8"))


@pytest.mark.parametrize("component,rel,expected", [
    ("prediction", "prediction/metrics.json", "charts/h1_test_mae_vs_baselines"),
    ("anomaly", "anomaly/metrics.json", "charts/injection_hour_f1"),
    ("performance", "performance/metrics.json", "charts/median_test_cvrmse_by_meter"),
    ("efficiency", "efficiency/metrics.json", "charts/stability_spearman_2016_vs_2017_by_meter"),
    ("recommendations", "recommendations/summary.json", "charts/by_action"),
])
def test_metric_charts_from_committed_metrics(component, rel, expected):
    built = charts.build(component, _m(rel), ROOT)
    assert expected in built
    assert all(hasattr(v, "table") or type(v).__name__ == "Table" for v in built.values())


def test_bar_values_are_the_committed_numbers():
    m = _m("prediction/metrics.json")
    bar = charts.build("prediction", m, ROOT)["charts/h1_test_mae_vs_baselines"]
    got = dict(bar.table.data)
    test = m["horizons"]["1"]["splits"]["test"]
    assert got == {k: test[k]["mae"] for k in charts.BASELINES}


def test_per_meter_components():
    pm = _m("prediction_meters/metrics.json")["meters"]["steam"]
    am = _m("anomaly_meters/metrics.json")["meters"]["steam"]
    assert "charts/h24_feature_ablation" in charts.build("prediction_steam", pm, ROOT)
    assert "charts/injection_hour_f1" in charts.build("anomaly_steam", am, ROOT)
    assert charts.build("unknown", {}, ROOT) == {}


def test_every_tracked_run_has_metrics():
    for _, comp, _ in log_charts.targets(REP):
        assert log_charts._metrics(comp, REP)


def test_log_charts_never_raises(monkeypatch):
    class Run:
        def log(self, d):
            raise RuntimeError("network down")
    monkeypatch.setattr(charts, "build", lambda *a: {"x": 1})
    monkeypatch.setattr(charts, "as_images", lambda b: {})
    assert log_into(Run(), "prediction", {})["charts"].startswith("failed: RuntimeError")


def test_every_chart_has_an_image():
    pytest.importorskip("matplotlib")
    built = charts.build("performance", _m("performance/metrics.json"), ROOT)
    images = charts.as_images(built)
    assert set(images) == {"plots/" + k.removeprefix("charts/") for k in built}
    assert all(type(v).__name__ == "Image" for v in images.values())
