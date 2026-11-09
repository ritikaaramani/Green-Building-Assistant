"""
train_anomaly_detector_v2.py
============================
Improved Isolation Forest anomaly detector with enhanced temporal and
rolling features (V2).
Preserves 80/20 chronological train-test split per building.
Tracks hyperparameters, metrics, and prediction artifacts with MLflow.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd
from sklearn.ensemble import IsolationForest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils.mlflow_tracking import (
    log_building_metrics,
    log_metrics,
    log_output_artifacts,
    log_params,
    log_tags,
    start_run,
)

INPUT_FILE = ROOT / "data/processed/anomaly/anomaly_features_v2.csv"
OUTPUT_FILE = ROOT / "data/processed/anomaly/anomaly_predictions_v2.csv"

FEATURE_COLUMNS = [
    "consumption",
    "hour_sin",
    "hour_cos",
    "day_sin",
    "day_cos",
    "is_weekend",
    "rolling_mean_24h",
    "rolling_std_24h",
    "rolling_median_24h",
    "deviation_24h",
    "median_deviation_24h",
]


def train_detector():
    t0 = time.perf_counter()
    df = pd.read_csv(INPUT_FILE, parse_dates=["timestamp"])
    results = []
    building_summaries = []

    with start_run(run_name="V2_IsolationForest_Enhanced"):
        log_tags("v2")

        for building, group in df.groupby("building_id", sort=True):
            group = group.sort_values("timestamp").copy()

            split = int(len(group) * 0.8)
            train = group.iloc[:split]
            test = group.iloc[split:].copy()

            model = IsolationForest(
                n_estimators=100,
                contamination=0.02,
                random_state=42,
                n_jobs=1,
            )

            model.fit(train[FEATURE_COLUMNS])

            test["anomaly_prediction"] = model.predict(
                test[FEATURE_COLUMNS]
            )
            test["anomaly_score"] = model.decision_function(
                test[FEATURE_COLUMNS]
            )
            test["is_anomaly"] = (
                test["anomaly_prediction"] == -1
            )

            count = int(test["is_anomaly"].sum())
            rate = test["is_anomaly"].mean() * 100

            building_summaries.append({
                "building_id": building,
                "training_rows": len(train),
                "evaluation_rows": len(test),
                "anomaly_count": count,
                "anomaly_percentage": round(rate, 2),
            })

            print(f"\nBuilding: {building}")
            print("Evaluation rows:", len(test))
            print("Flagged anomalies:", count)
            print(f"Flagged percentage: {rate:.2f}%")

            results.append(test)

        predictions = pd.concat(results, ignore_index=True)
        OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
        predictions.to_csv(OUTPUT_FILE, index=False)

        total_eval = len(predictions)
        total_flagged = int(predictions["is_anomaly"].sum())
        total_train = sum(b["training_rows"] for b in building_summaries)
        flag_rate_pct = round(total_flagged / total_eval * 100, 2) if total_eval > 0 else 0.0
        runtime = round(time.perf_counter() - t0, 2)

        print("\nTotal evaluation rows:", total_eval)
        print("Total flagged:", total_flagged)
        print("Saved to:", OUTPUT_FILE)

        # Log parameters
        log_params({
            "n_estimators": 100,
            "contamination": 0.02,
            "random_state": 42,
            "train_fraction": 0.8,
            "enhanced_feature_columns": FEATURE_COLUMNS,
            "feature_columns": FEATURE_COLUMNS,
            "number_of_buildings": len(building_summaries),
        })

        # Log aggregate metrics
        log_metrics({
            "total_training_rows": total_train,
            "total_evaluation_rows": total_eval,
            "total_anomalies_detected": total_flagged,
            "anomaly_detection_percentage": flag_rate_pct,
            "number_of_buildings_evaluated": len(building_summaries),
            "runtime_seconds": runtime,
        })

        # Log per-building metrics
        log_building_metrics(building_summaries)

        # Log output artifact
        log_output_artifacts(OUTPUT_FILE, artifact_path="predictions")


if __name__ == "__main__":
    train_detector()
