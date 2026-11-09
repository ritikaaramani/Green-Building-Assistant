"""
src/utils/mlflow_tracking.py
============================
Reusable MLflow experiment tracking utilities for the Energy Anomaly
Detection pipeline (Member 3).

Configured for DagsHub-hosted MLflow with local storage fallback.

Repository: ritikaaramani/Green-Building-Assistant
Experiment: Energy-Anomaly-Detection
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Iterable

# Suppress telemetry hints and allow filesystem store for local fallback
os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import mlflow

ROOT = Path(__file__).resolve().parents[2]
DAGSHUB_REPO_OWNER = "ritikaaramani"
DAGSHUB_REPO_NAME = "Green-Building-Assistant"
EXPERIMENT_NAME = "Energy-Anomaly-Detection"
LOCAL_TRACKING_DIR = ROOT / "mlruns"

_INITIALIZED = False


def setup_mlflow(
    experiment_name: str = EXPERIMENT_NAME,
    use_dagshub: bool | None = None,
    tracking_dir: Path | str | None = None,
    repo_owner: str = DAGSHUB_REPO_OWNER,
    repo_name: str = DAGSHUB_REPO_NAME,
) -> mlflow.entities.Experiment:
    """
    Initialize MLflow tracking. Defaults to DagsHub-hosted MLflow, with
    graceful fallback or explicit opt-in to local mlruns storage.
    
    Order of precedence:
    1. If `tracking_dir` is explicitly provided -> Use local storage at `tracking_dir`.
    2. If `use_dagshub` is True (or env USE_DAGSHUB != 'false') -> Initialize DagsHub.
    3. If DagsHub initialization fails or `use_dagshub` is False -> Use local storage at `mlruns/`.
    
    Args:
        experiment_name: Name of the experiment to activate.
        use_dagshub: Force True/False for DagsHub; None reads USE_DAGSHUB env var (default True).
        tracking_dir: Local directory path if forcing local tracking.
        repo_owner: DagsHub repository owner.
        repo_name: DagsHub repository name.

    Returns:
        The active MLflow Experiment entity.
    """
    global _INITIALIZED

    os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"
    os.environ["MLFLOW_DISABLE_AGENT_HINT"] = "1"

    if use_dagshub is None:
        env_val = os.getenv("USE_DAGSHUB", "true").strip().lower()
        use_dagshub = env_val not in ("0", "false", "no") and tracking_dir is None

    is_dagshub_active = False

    if use_dagshub:
        try:
            import dagshub

            dagshub.init(
                repo_owner=repo_owner,
                repo_name=repo_name,
                mlflow=True,
            )
            is_dagshub_active = True
            print(f"[MLflow] Active tracking URI (DagsHub): {mlflow.get_tracking_uri()}")
        except Exception as exc:
            print(f"[MLflow] Warning: DagsHub initialization failed ({exc}). Falling back to local storage.")
            is_dagshub_active = False

    if not is_dagshub_active:
        target_dir = Path(tracking_dir) if tracking_dir else LOCAL_TRACKING_DIR
        target_dir.mkdir(parents=True, exist_ok=True)
        mlflow.set_tracking_uri(str(target_dir.resolve()))
        print(f"[MLflow] Active tracking URI (Local): {mlflow.get_tracking_uri()}")

    experiment = mlflow.set_experiment(experiment_name)
    _INITIALIZED = True
    return experiment


def get_tracking_uri() -> str:
    """Return the currently configured MLflow tracking URI."""
    return mlflow.get_tracking_uri()


def start_run(
    run_name: str,
    tags: dict[str, Any] | None = None,
    nested: bool = False,
    experiment_name: str = EXPERIMENT_NAME,
):
    """
    Context manager to start an MLflow run with the given descriptive name.
    Ensures tracking (DagsHub by default, or fallback) is initialized beforehand.
    """
    global _INITIALIZED
    if not _INITIALIZED:
        setup_mlflow(experiment_name=experiment_name)
    else:
        mlflow.set_experiment(experiment_name)

    return mlflow.start_run(run_name=run_name, tags=tags, nested=nested)


def log_tags(
    version: str,
    extra_tags: dict[str, Any] | None = None,
) -> None:
    """
    Log standard project and model version tags to the active MLflow run.
    """
    tags = {
        "project": "Green-Building-Assistant",
        "module": "Energy Anomaly Detection",
        "model_version": version,
    }
    if extra_tags:
        tags.update(extra_tags)

    mlflow.set_tags(tags)


def log_params(params: dict[str, Any]) -> None:
    """
    Log model parameters to the active run, safely formatting list/dict values.
    """
    formatted: dict[str, str | int | float | bool] = {}
    for key, value in params.items():
        if isinstance(value, (list, tuple)):
            formatted[key] = ", ".join(str(v) for v in value)
        elif isinstance(value, dict):
            formatted[key] = str(value)
        elif value is None:
            formatted[key] = "None"
        elif isinstance(value, (int, float, str, bool)):
            formatted[key] = value
        else:
            formatted[key] = str(value)

    mlflow.log_params(formatted)


def log_metrics(metrics: dict[str, Any], step: int | None = None) -> None:
    """
    Log aggregate numerical metrics to the active MLflow run.
    """
    clean_metrics = {}
    for key, value in metrics.items():
        if isinstance(value, (int, float)):
            clean_metrics[key] = float(value)
        elif hasattr(value, "item"):  # numpy scalar
            clean_metrics[key] = float(value.item())

    if clean_metrics:
        mlflow.log_metrics(clean_metrics, step=step)


def log_building_metrics(
    building_results: Iterable[dict[str, Any]],
    step: int | None = None,
) -> None:
    """
    Log per-building metrics and detector counts.
    """
    metrics_to_log: dict[str, float] = {}

    for res in building_results:
        building_raw = res.get("building_id", "unknown")
        b_name = str(building_raw).replace(" ", "_")

        # Map row counts
        if "train_rows" in res:
            metrics_to_log[f"{b_name}_training_rows"] = float(res["train_rows"])
        elif "training_rows" in res:
            metrics_to_log[f"{b_name}_training_rows"] = float(res["training_rows"])

        if "test_rows" in res:
            metrics_to_log[f"{b_name}_evaluation_rows"] = float(res["test_rows"])
        elif "evaluation_rows" in res:
            metrics_to_log[f"{b_name}_evaluation_rows"] = float(res["evaluation_rows"])

        # Anomalies count & percentage
        if "anomaly_count" in res:
            metrics_to_log[f"{b_name}_anomaly_count"] = float(res["anomaly_count"])
        elif "anomalies_detected" in res:
            metrics_to_log[f"{b_name}_anomaly_count"] = float(res["anomalies_detected"])
        elif "combined_flagged" in res:
            metrics_to_log[f"{b_name}_anomaly_count"] = float(res["combined_flagged"])
        elif "flagged" in res:
            metrics_to_log[f"{b_name}_anomaly_count"] = float(res["flagged"])

        if "anomaly_percentage" in res:
            metrics_to_log[f"{b_name}_anomaly_percentage"] = float(res["anomaly_percentage"])
        elif "anomaly_rate_pct" in res:
            metrics_to_log[f"{b_name}_anomaly_percentage"] = float(res["anomaly_rate_pct"])
        elif "combined_flag_rate_pct" in res:
            metrics_to_log[f"{b_name}_anomaly_percentage"] = float(res["combined_flag_rate_pct"])
        elif "flagged_percentage" in res:
            metrics_to_log[f"{b_name}_anomaly_percentage"] = float(res["flagged_percentage"])

        # V3 specific detector breakdown
        if "iforest_flagged" in res:
            metrics_to_log[f"{b_name}_iforest_anomaly_count"] = float(res["iforest_flagged"])
        if "iforest_flag_rate_pct" in res:
            metrics_to_log[f"{b_name}_iforest_anomaly_percentage"] = float(res["iforest_flag_rate_pct"])

        if "zscore_flagged" in res:
            metrics_to_log[f"{b_name}_zscore_anomaly_count"] = float(res["zscore_flagged"])
        if "zscore_flag_rate_pct" in res:
            metrics_to_log[f"{b_name}_zscore_anomaly_percentage"] = float(res["zscore_flag_rate_pct"])

        if "combined_flagged" in res:
            metrics_to_log[f"{b_name}_combined_anomaly_count"] = float(res["combined_flagged"])

        # Also log any remaining numeric properties
        skip_keys = {
            "building_id", "train_rows", "training_rows", "test_rows",
            "evaluation_rows", "anomaly_count", "anomalies_detected",
            "anomaly_percentage", "anomaly_rate_pct", "combined_flagged",
            "combined_flag_rate_pct", "flagged", "flagged_percentage",
            "iforest_flagged", "iforest_flag_rate_pct", "zscore_flagged",
            "zscore_flag_rate_pct",
        }
        for k, v in res.items():
            if k not in skip_keys and isinstance(v, (int, float)):
                metrics_to_log[f"{b_name}_{k}"] = float(v)

    if metrics_to_log:
        mlflow.log_metrics(metrics_to_log, step=step)


def log_output_artifacts(
    *paths: str | Path,
    artifact_path: str | None = None,
) -> None:
    """
    Log files as artifacts in the specified artifact directory.
    """
    for p in paths:
        path_obj = Path(p)
        if path_obj.exists() and path_obj.is_file():
            mlflow.log_artifact(str(path_obj), artifact_path=artifact_path)


def log_model_artifacts(
    model_path_or_dir: str | Path | Iterable[str | Path],
    artifact_path: str = "models",
) -> None:
    """
    Log serialized model files or an entire model directory as artifacts.
    """
    if isinstance(model_path_or_dir, (str, Path)):
        p = Path(model_path_or_dir)
        if p.is_dir():
            if any(p.iterdir()):
                mlflow.log_artifacts(str(p), artifact_path=artifact_path)
        elif p.is_file():
            mlflow.log_artifact(str(p), artifact_path=artifact_path)
    elif isinstance(model_path_or_dir, Iterable):
        for item in model_path_or_dir:
            p = Path(item)
            if p.is_file():
                mlflow.log_artifact(str(p), artifact_path=artifact_path)


def verify_tracking() -> None:
    """
    Safely initialize and print the active tracking URI and target experiment.
    Does not run training, create runs, or expose credentials.
    """
    exp = setup_mlflow()
    uri = get_tracking_uri()
    print("=" * 60)
    print("MLflow Tracking Verification")
    print(f"Tracking URI   : {uri}")
    print(f"Experiment Name: {exp.name}")
    print(f"Experiment ID  : {exp.experiment_id}")
    print("=" * 60)


if __name__ == "__main__":
    verify_tracking()
