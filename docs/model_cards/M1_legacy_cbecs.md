# Model card — Legacy Model 1 Building efficiency classifier (CBECS 2018)

Facts from `docs/model1_README.md` (full history: `docs/model1_work_log.md`). Numbers:
`reports/model1/models/final_metrics.json` and `reports/model1/models/baseline_metrics.json` unless another file
is named. 3 significant figures. This is **not** the BDG2 Model 1; see `docs/model_cards/M1_efficiency.md`.

## Purpose

Tell a user whether a U.S. commercial building is clearly efficient or clearly inefficient compared with similar
buildings, and say "Uncertain" when the evidence is not strong enough (`docs/model1_README.md`).

## Data & split

- U.S. EIA 2018 Commercial Buildings Energy Consumption Survey (CBECS) public-use microdata: 6,436 buildings ×
  1,249 columns. After cleaning: 6,249 buildings (79 with no energy data, 85 vacant and 23 refrigerated warehouses
  removed; `docs/model1_README.md` § 1). Raw data in `data/raw/model1_cbecs2018/` (DVC).
- All energy-use and cost columns are dropped (leakage). An automatic leakage guard checks this.
- Label (`final_metrics.json` → `label`): weighted EUI tertiles within building type (PBA). Lowest third = High
  efficiency (0), highest third = Low efficiency (1), and the middle third (Moderate) is excluded.
- One saved 80/20 train/test split for every model (`reports/model1/models/train_test_split.csv`); the test set was
  used once. 814 test buildings: 296 High, 518 Low (`docs/model1_README.md` § 4).

## Method

- Soft-vote ensemble of Logistic Regression + XGBoost with peer-relative features (`final_metrics.json` → `model`).
- XGBoost: 500 trees, depth 6, learning rate 0.03, subsample 0.85, colsample 0.8, min child weight 5, λ 10
  (`xgb_params`).
- 43 building characteristics + 15 peer-relative features. Peer medians are learned on training data only
  (`docs/model1_README.md` § 3).
- Confident mode: a verdict only when confidence ≥ 0.65 (`confidence_threshold`), otherwise "Uncertain".

## Baseline

- **Logistic Regression** on the same data, split, features and label (`baseline_metrics.json` → `baseline`).
- **Majority-class floor**: always predict the most common class, "Low" (`baseline_metrics.json` → `majority_class`).

## Results vs baseline

Test set, all clear-case buildings (`final_metrics.json` → `test_all_buildings`; `baseline_metrics.json`):

| Model | Accuracy | Balanced accuracy | Macro-F1 |
|---|---|---|---|
| Majority floor | 0.636 | 0.5 | 0.389 |
| Logistic Regression (baseline) | 0.794 | 0.784 | 0.78 |
| **Final ensemble** | **0.808** | **0.792** | **0.793** |
| Final ensemble, confident only (`test_confident_only`) | 0.873 | 0.859 | 0.861 |

- Confident mode answers 632 of 814 buildings, a coverage of 0.776 (`test_confident_only`).
- Training cross-validation macro-F1: 0.796 ± 0.00942 (`cv_train`), consistent with the test result.
- Truly borderline (Moderate) buildings are marked "Uncertain" more often (0.342) than clear ones (0.224)
  (`moderate_test_buildings_marked_uncertain`, `clear_test_buildings_marked_uncertain`).
- XGBoost alone: macro-F1 0.776 (`reports/model1/models/xgboost_metrics.json`).

## Quality gates that protect it

From `configs/quality_gates.yaml` (references at commit `a15aaf9`, 5% tolerance):
- `legacy_m1_final_vs_logreg`: final test macro-F1 0.793 > LogReg 0.78 (regression limit 0.753).
- `legacy_m1_logreg_vs_majority`: LogReg test macro-F1 0.78 > majority floor 0.389 (regression limit 0.741).

Known exceptions: none.

## Intended use / not intended for

- **Intended:** a relative benchmark of a U.S. commercial building against similar buildings described in a
  CBECS-style survey, with an explicit "Uncertain" answer (`docs/model1_README.md`).
- **Not intended for:** official certification or an ENERGY STAR score (the label is relative to 2018 U.S.
  buildings of the same type); scoring BDG2 buildings, which lack the survey features (`CLAUDE.md` → Existing
  components); judging how well a building is operated.

## Known limitations

- CBECS describes buildings, not how well they are operated or maintained, so about 0.80 is the ceiling for "all
  buildings". All 539 usable columns were tested and did not beat the 43 selected (`docs/model1_README.md` § 4).
- Labels are relative to 2018 U.S. buildings of the same type (`docs/model1_README.md` § 4).
- The Moderate third is excluded from training and testing, so test figures cover clear cases only.
- It cannot score BDG2 buildings, so it is not part of the integrated Phase 1 pipeline (`CLAUDE.md`). Its fate is an
  open team question (`CLAUDE.md` → Open questions).
- Its four DVC objects (`data/raw/model1_cbecs2018.dvc`, `data/interim/model1.dvc`, `data/processed/model1.dvc`,
  `artifacts/models/model1.dvc`) were only in Saakshi's local cache until they were pushed to DagsHub on 2026-11-10.
  Pulling them needs access to the private DagsHub repo (`docs/DVC_STATUS.md`).
- Experiment history is in local MLflow (`artifacts/mlflow/`), which is read-only history in this repo
  (`docs/model1_README.md` § 6; `reports/phase1/tracking.json` → `note`).

## Owner & version

- Owner: Saakshi (branch `model1-building-efficiency`; `docs/model1_README.md`; `CLAUDE.md` → Team / branches).
- Training code last changed in commit `4259172` (2026-10-15). Metrics last changed in commit `5c7dc52` (2026-10-15).
  Gate references: commit `a15aaf9`.
- Tracking: MLflow, 13 runs (`docs/model1_README.md` § 6).
