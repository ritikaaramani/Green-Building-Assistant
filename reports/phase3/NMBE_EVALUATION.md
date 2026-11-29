# Model 2 — NMBE evaluation

Evaluation date: 2026-11-27

## Method and scope

Read-only evaluation of the existing electricity prediction artifacts `data/outputs/prediction/predictions_h1.parquet` and `data/outputs/prediction/predictions_h24.parquet`, filtered to `split == "test"`. No model retraining was performed.

NMBE (%) = 100 × sum(actual − predicted) / sum(actual), using matched finite observations and a positive denominator. Positive values indicate underprediction; negative values indicate overprediction. Undefined values are unavailable rather than zero.

## Results

| Metric | 1 hour | 24 hours |
|---|---:|---:|
| Test rows | 6,158,601 | 6,135,514 |
| XGBoost NMBE (%) | +0.0310 | −0.1741 |
| Persistence NMBE (%) | −0.0546 | −0.0861 |
| Seasonal-naive NMBE (%) | −0.5347 | −0.4632 |
| Dummy NMBE (%) | +1.1369 | +1.1674 |
| Median XGBoost building NMBE (%) | −0.0032 | −0.1798 |
| Buildings with valid XGBoost NMBE | 1,493 | 1,492 |
| Buildings with undefined XGBoost NMBE | 0 | 0 |

XGBoost has the lowest absolute aggregate NMBE at 1 hour; persistence has the lowest at 24 hours. All evaluated buildings have defined XGBoost NMBE.

## Verification

Dedicated NMBE tests: 11 passed. Filtered prediction/NMBE unit suite: 21 passed (including the 11 dedicated tests), 274 deselected, one Starlette deprecation warning. Results above are transcribed from the local evaluation command output, rounded to four decimal places.

## Limitations

NMBE measures net signed bias, not overall accuracy or fairness. Errors may cancel; interpret alongside MAE, RMSE and building-level metrics. This evaluation covers the stored electricity test predictions only, not all meters or registered model versions. Artifact hashes and registry version identity were not independently verified. No new acceptance threshold or compliance claim is established. Existing quality gates and DVC-generated reports are unchanged.
