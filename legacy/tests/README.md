# Legacy tests

Tests moved out of `tests/` on 2026-11-10 (Part 1, branch `part1-model-testing`). They could only ever
**skip**, because the data they read exists neither in Git nor in any reachable DVC cache. Nothing was deleted:
the two Model 3 files were moved with `git mv`, and the ENB2012 tests were split out of `tests/test_data.py`
with their bodies unchanged.

The default run (`python -m pytest`) does not collect this folder (`testpaths = ["tests"]` in
`pyproject.toml`). To run a file here explicitly once its data exists:
`WANDB_MODE=disabled python -m pytest legacy/tests/<path> -v`.

| File | Tests | Why it was moved | What would be needed to restore it |
|---|---|---|---|
| `integration/test_anomaly_pipeline.py` (was `tests/integration/`) | 22 | Tests the outputs of the superseded Model 3 prototype (IsolationForest v2/v3 on 5 Robin buildings, `src/models/train_anomaly_detector_v{2,3}.py`). It imports no project code; it only reads `data/processed/anomaly/{selected_buildings, anomaly_features_v2, anomaly_predictions_v2, anomaly_predictions_v3}.csv`. Those files are not tracked by Git, have no `.dvc` pointer, are not in `dvc.yaml`/`dvc.lock`, and have no Git history on any branch. The integrated Model 3 (`src/green_building/models/anomaly/`) is tested in `tests/unit/test_phase1_core.py` and `tests/integration/test_phase1_pipeline.py`. | Regenerate the prototype outputs from raw BDG2 and re-run its training: `dvc pull data/raw/bdg2.dvc`, then `src/data/prepare_anomaly_data.py` → `src/features/build_anomaly_features_v2.py` → `src/models/train_anomaly_detector_v2.py` → `src/models/train_anomaly_detector_v3.py`. This trains the prototype models, which needs the project owner's approval (CLAUDE.md hard rules). Then track the outputs with DVC so they stay reproducible. |
| `smoke/test_anomaly_smoke.py` (was `tests/smoke/`) | 13 | Same prototype and the same missing files, plus `data/processed/anomaly/{model_disagreements.csv, anomaly_report_v3.json}` and `artifacts/models/anomaly/*_iforest_v3.joblib`. Imports no project code. | As above, plus `src/features/build_anomaly_features.py` → `src/models/train_anomaly_detector.py` (v1 predictions) and `src/models/inspect_model_disagreements.py` for `model_disagreements.csv`. |
| `test_data.py` (split from `tests/test_data.py`) | 15 | The ENB2012 tests that need the real `dataset-sai/ENB2012_data.xlsx`. Its pointer `dataset-sai/ENB2012_data.xlsx.dvc` exists, but the object (md5 `a708d1e11eb6ffe4cf039e32f0bdbf64`, 76,189 B) is in no reachable cache (`docs/DVC_STATUS.md`). The 13 tests on synthetic frames still run from `tests/test_data.py`. | The owner (Rvk1110) pushes the object (`dvc push dataset-sai/ENB2012_data.xlsx.dvc`), then `dvc pull dataset-sai/ENB2012_data.xlsx.dvc`. `test_csv_load_same_shape` also needs `dataset-sai/ENB2012_data.csv`, which has no pointer at all. |
| **Total** | **50** | | |

Path changes on the move: the two Model 3 files resolve the repo root with `parents[3]` instead of
`parents[2]`, and their docstrings name the new path. To move a file back to `tests/`, revert that line.
