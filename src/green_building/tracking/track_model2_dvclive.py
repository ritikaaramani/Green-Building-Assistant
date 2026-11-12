"""Track Model 2 evaluation metrics, parameters, and plots using DVCLive.

DVCLive integrates directly with DVC and DagsHub, storing experiment runs,
parameters, evaluation metrics, and artifact plots directly in git/DVC.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from dvclive import Live


DEFAULT_RESULTS = Path("reports/model2_results.json")
DEFAULT_EVALUATION = Path("reports/model2_evaluation_report.txt")
DEFAULT_DVCLIVE_DIR = Path("dvclive")


def track_with_dvclive(
    results_path: str | Path = DEFAULT_RESULTS,
    evaluation_path: str | Path = DEFAULT_EVALUATION,
    dvclive_dir: str | Path = DEFAULT_DVCLIVE_DIR,
) -> dict[str, Any]:
    results_path = Path(results_path)
    evaluation_path = Path(evaluation_path)
    results = json.loads(results_path.read_text(encoding="utf-8"))

    with Live(dir=str(dvclive_dir), save_dvc_exp=False) as live:
        # 1. Log Common Experiment Parameters
        live.log_params({
            "model_type": "xgboost",
            "dataset": "Building Data Genome Project 2",
            "train_rows": results["training"]["train_rows"],
            "max_train_rows": results["max_train_rows"],
            "train_start": "2016-01-01",
            "train_end": "2016-12-31",
            "val_start": "2017-01-01",
            "val_end": "2017-06-30",
            "test_start": "2017-07-01",
            "test_end": "2017-12-31",
            **results.get("parameters", {}),
        })

        # 2. Log Evaluation Metrics across Splits (Validation and Test)
        models_data = results["models"]
        xgb_metrics = models_data.get("xgboost", {})
        dummy_metrics = models_data.get("dummy", {})

        # Validation Metrics
        if "validation" in xgb_metrics:
            live.log_metric("val/mae_xgb", float(xgb_metrics["validation"]["mae"]))
            live.log_metric("val/rmse_xgb", float(xgb_metrics["validation"]["rmse"]))
            live.log_metric("val/r2_xgb", float(xgb_metrics["validation"]["r2"]))
        if "validation" in dummy_metrics:
            live.log_metric("val/mae_dummy", float(dummy_metrics["validation"]["mae"]))
            live.log_metric("val/rmse_dummy", float(dummy_metrics["validation"]["rmse"]))
            live.log_metric("val/r2_dummy", float(dummy_metrics["validation"]["r2"]))

        # Test Metrics
        if "test" in xgb_metrics:
            live.log_metric("test/mae_xgb", float(xgb_metrics["test"]["mae"]))
            live.log_metric("test/rmse_xgb", float(xgb_metrics["test"]["rmse"]))
            live.log_metric("test/r2_xgb", float(xgb_metrics["test"]["r2"]))
        if "test" in dummy_metrics:
            live.log_metric("test/mae_dummy", float(dummy_metrics["test"]["mae"]))
            live.log_metric("test/rmse_dummy", float(dummy_metrics["test"]["rmse"]))
            live.log_metric("test/r2_dummy", float(dummy_metrics["test"]["r2"]))

        # Improvement Lift
        test_xgb = xgb_metrics.get("test", {})
        test_dummy = dummy_metrics.get("test", {})
        if "mae" in test_xgb and "mae" in test_dummy and test_dummy["mae"] > 0:
            mae_lift = (1 - test_xgb["mae"] / test_dummy["mae"]) * 100
            rmse_lift = (1 - test_xgb["rmse"] / test_dummy["rmse"]) * 100
            live.log_metric("test/mae_improvement_pct", float(mae_lift))
            live.log_metric("test/rmse_improvement_pct", float(rmse_lift))

        # 3. Log Artifacts
        figures_dir = Path("reports/evaluation")
        if figures_dir.exists():
            for fig in figures_dir.glob("*.png"):
                live.log_artifact(str(fig))

        if results_path.exists():
            live.log_artifact(str(results_path))
        if evaluation_path.exists():
            live.log_artifact(str(evaluation_path))

    return {
        "status": "success",
        "live_dir": str(dvclive_dir),
        "params_logged": True,
        "metrics_logged": True,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--evaluation", type=Path, default=DEFAULT_EVALUATION)
    parser.add_argument("--dvclive-dir", type=Path, default=DEFAULT_DVCLIVE_DIR)
    args = parser.parse_args()
    summary = track_with_dvclive(args.results, args.evaluation, args.dvclive_dir)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
