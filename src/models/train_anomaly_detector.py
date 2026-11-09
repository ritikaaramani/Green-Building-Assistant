"""
train_anomaly_detector.py
=========================
Baseline Isolation Forest anomaly detector for building electricity consumption (V1).
Preserves 80/20 chronological train-test split per building.
Tracks hyperparameters, metrics, and prediction artifacts with MLflow.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.mlflow_tracking import (
    log_building_metrics,
    log_metrics,
    log_output_artifacts,
    log_params,
    log_tags,
    start_run,
)

INPUT_FILE = (
    PROJECT_ROOT
    / "data/processed/anomaly/anomaly_features.csv"
)
OUTPUT_DIR = PROJECT_ROOT / "data/processed/anomaly"

FEATURE_COLUMNS = [
    "consumption",
    "hour",
    "day_of_week",
    "is_weekend",
    "rolling_mean_24h",
    "rolling_std_24h",
    "deviation_24h",
]


def train_detector():
    t0 = time.perf_counter()
    df = pd.read_csv(INPUT_FILE, parse_dates=["timestamp"])
    results = []
    building_summaries = []

    with start_run(run_name="V1_IsolationForest_Baseline"):
        log_tags("v1")

        for building, group in df.groupby("building_id", sort=True):
            group = group.sort_values("timestamp").copy()

            X = group[FEATURE_COLUMNS]

            # Train on the earlier 80%; evaluate on the later 20%.
            split = int(len(group) * 0.8)
            X_train = X.iloc[:split]
            X_test = X.iloc[split:]

            model = make_pipeline(
                StandardScaler(),
                IsolationForest(
                    n_estimators=100,
                    contamination=0.02,
                    random_state=42,
                    n_jobs=1,
                ),
            )

            model.fit(X_train)

            # -1 means anomaly; 1 means normal.
            predictions = model.predict(X_test)
            scores = model.decision_function(X_test)

            evaluated = group.iloc[split:].copy()
            evaluated["anomaly_prediction"] = predictions
            evaluated["anomaly_score"] = scores
            evaluated["is_anomaly"] = predictions == -1

            results.append(evaluated)

            n_train = len(X_train)
            n_test = len(X_test)
            n_flagged = int((predictions == -1).sum())
            flag_pct = float((predictions == -1).mean() * 100)

            building_summaries.append({
                "building_id": building,
                "training_rows": n_train,
                "evaluation_rows": n_test,
                "anomaly_count": n_flagged,
                "anomaly_percentage": round(flag_pct, 2),
            })

            print(f"\nBuilding: {building}")
            print("Training rows:", n_train)
            print("Evaluation rows:", n_test)
            print("Flagged anomalies:", n_flagged)
            print(
                "Flagged percentage:",
                f"{flag_pct:.2f}%",
            )

        output_file = OUTPUT_DIR / "anomaly_predictions.csv"
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        combined_predictions = pd.concat(results, ignore_index=True)
        combined_predictions.to_csv(
            output_file,
            index=False,
        )

        print("\nPredictions saved to:", output_file)

        runtime = round(time.perf_counter() - t0, 2)
        total_train = sum(b["training_rows"] for b in building_summaries)
        total_eval = len(combined_predictions)
        total_flagged = sum(b["anomaly_count"] for b in building_summaries)
        flag_rate_pct = round(total_flagged / total_eval * 100, 2) if total_eval > 0 else 0.0

        # Log parameters
        log_params({
            "n_estimators": 100,
            "contamination": 0.02,
            "random_state": 42,
            "train_fraction": 0.8,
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
        log_output_artifacts(output_file, artifact_path="predictions")


if __name__ == "__main__":
    train_detector()
