"""Log Model 2 evaluation metrics, parameters, and plots to Weights & Biases (W&B).

Provides an external web dashboard for visualizing and comparing runs,
metrics, and artifact plots.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


DEFAULT_RESULTS = Path("reports/model2_results.json")
DEFAULT_EVALUATION = Path("reports/model2_evaluation_report.txt")
DEFAULT_PROJECT = "green-building-assistant"


def track_with_wandb(
    results_path: str | Path = DEFAULT_RESULTS,
    evaluation_path: str | Path = DEFAULT_EVALUATION,
    project_name: str = DEFAULT_PROJECT,
    offline: bool = False,
) -> dict[str, Any]:
    import wandb

    results_path = Path(results_path)
    evaluation_path = Path(evaluation_path)
    results = json.loads(results_path.read_text(encoding="utf-8"))

    mode = "offline" if offline else "online"

    # Initialize W&B run
    run = wandb.init(
        project=project_name,
        name="model2-xgboost-baseline",
        notes="Phase 1 Model 2 XGBoost hourly electricity prediction benchmark",
        tags=["phase-1", "bdg2", "xgboost", "energy-prediction"],
        mode=mode,
        config={
            "dataset": "Building Data Genome Project 2",
            "task": "Hourly electricity 1-hour ahead point forecast",
            "train_rows": results["training"]["train_rows"],
            "max_train_rows": results["max_train_rows"],
            "train_period": "2016-01-01 to 2016-12-31",
            "val_period": "2017-01-01 to 2017-06-30",
            "test_period": "2017-07-01 to 2017-12-31",
            **results.get("parameters", {}),
        },
    )

    models_data = results["models"]
    xgb_metrics = models_data.get("xgboost", {})
    dummy_metrics = models_data.get("dummy", {})

    test_xgb = xgb_metrics.get("test", {})
    test_dummy = dummy_metrics.get("test", {})
    mae_lift = (1 - test_xgb["mae"] / test_dummy["mae"]) * 100 if "mae" in test_dummy else 0.0
    rmse_lift = (1 - test_xgb["rmse"] / test_dummy["rmse"]) * 100 if "rmse" in test_dummy else 0.0

    # Log summary evaluation metrics
    run.log({
        "validation/xgboost_mae": float(xgb_metrics["validation"]["mae"]),
        "validation/xgboost_rmse": float(xgb_metrics["validation"]["rmse"]),
        "validation/xgboost_r2": float(xgb_metrics["validation"]["r2"]),
        "validation/dummy_mae": float(dummy_metrics["validation"]["mae"]),
        "validation/dummy_rmse": float(dummy_metrics["validation"]["rmse"]),
        "validation/dummy_r2": float(dummy_metrics["validation"]["r2"]),
        "test/xgboost_mae": float(test_xgb["mae"]),
        "test/xgboost_rmse": float(test_xgb["rmse"]),
        "test/xgboost_r2": float(test_xgb["r2"]),
        "test/dummy_mae": float(test_dummy["mae"]),
        "test/dummy_rmse": float(test_dummy["rmse"]),
        "test/dummy_r2": float(test_dummy["r2"]),
        "test/mae_improvement_pct": float(mae_lift),
        "test/rmse_improvement_pct": float(rmse_lift),
    })

    # Log evaluation figure artifacts
    figures_dir = Path("reports/evaluation")
    images_logged = []
    if figures_dir.exists():
        for fig_path in figures_dir.glob("*.png"):
            images_logged.append(wandb.Image(str(fig_path), caption=fig_path.stem))

    if images_logged:
        run.log({"evaluation_plots": images_logged})

    # Summary scorecard table in W&B UI
    columns = ["Split", "Metric", "DummyRegressor", "XGBoost", "Improvement"]
    table_data = [
        ["Validation", "MAE", round(dummy_metrics["validation"]["mae"], 2), round(xgb_metrics["validation"]["mae"], 2), "Lower is better"],
        ["Validation", "RMSE", round(dummy_metrics["validation"]["rmse"], 2), round(xgb_metrics["validation"]["rmse"], 2), "Lower is better"],
        ["Validation", "R²", round(dummy_metrics["validation"]["r2"], 3), round(xgb_metrics["validation"]["r2"], 3), "Higher is better"],
        ["Test", "MAE", round(test_dummy["mae"], 2), round(test_xgb["mae"], 2), f"{mae_lift:.1f}%"],
        ["Test", "RMSE", round(test_dummy["rmse"], 2), round(test_xgb["rmse"], 2), f"{rmse_lift:.1f}%"],
        ["Test", "R²", round(test_dummy["r2"], 3), round(test_xgb["r2"], 3), f"+{test_xgb['r2'] - test_dummy['r2']:.3f}"],
    ]
    scorecard_table = wandb.Table(columns=columns, data=table_data)
    run.log({"scorecard_table": scorecard_table})

    run_url = run.url if hasattr(run, "url") else None
    run.finish()

    return {
        "status": "success",
        "run_url": run_url,
        "project": project_name,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--evaluation", type=Path, default=DEFAULT_EVALUATION)
    parser.add_argument("--project", default=DEFAULT_PROJECT)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    summary = track_with_wandb(args.results, args.evaluation, args.project, args.offline)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
