## Phase 1: integrated BDG2 pipeline, data versioning, tracking and CI

Merges `phase1-integration` into `main`. One reproducible pipeline on the Building Data Genome Project 2
(1,636 buildings, 19 sites, hourly 2016–2017): unified data layer → four models → recommendations →
API/dashboard, versioned with DVC (DagsHub) and tracked in Weights & Biases.

### Phase 1 checklist

| Item | Status | Evidence |
|---|---|---|
| Dataset acquisition / approval | Documented; approval pending | `docs/DATA_CARD.md`: source, citation (Miller et al. 2020, Sci Data 7, 368), license as stated in the downloaded `LICENSE` (CC BY-SA 4.0), BDG2 clone `9b97ccbe`, DVC-tracked 2026-10-14. Approval date, approver and license confirmation are TODOs for the project owner. |
| Data exploration | Done | `reports/phase1/eda_report.md`, `reports/phase1/eda_summary.json`, 7 figures in `reports/phase1/figures/` |
| Feature engineering | Done | `src/green_building/data/unified.py` (6 unified tables), `src/green_building/features/timeseries.py` (lags/rolling refuse target-hour windows). 16/16 data contracts pass (`reports/phase1/data/validation.json`), incl. a row-by-row match with `bdg2_integrated.parquet` |
| Baseline models | Done | M2: dummy, persistence, seasonal-naive. M3: raw z-score, time-of-week MAD. M4: flat 1P model, peer-mean RF baseline. M1: no-peer global ranking |
| Git repository | Done | Branch `phase1-integration`; code, configs, `dvc.yaml`, `dvc.lock`, reports and tests in Git |
| DVC dataset versioning | Done for BDG2 + pipeline | `dvc.yaml` (11 stages) locked in `dvc.lock`; `dvc status -c dvc.yaml` → "Cache and remote 'dagshub' are in sync". Six older objects are missing from every reachable cache (two ENB2012, four CBECS Model 1); see `docs/DVC_STATUS.md` |
| Experiment tracking | Done (W&B) | `docs/TRACKING.md`; 5 runs + 2 backfills logged, models in the Registry as `gba-{efficiency,prediction,anomaly,performance}:production`; run IDs in `reports/phase1/tracking.json` |
| Initial model evaluation | Done | `reports/phase1/{efficiency,prediction,anomaly,performance}/metrics.json`, `reports/phase1/recommendations/summary.json` (headline numbers below) |

**W&B replaces MLflow.** This substitution was approved by the project owner. MLflow (`mlruns/`) and DVCLive
(`dvclive/`, `legacy/dvclive/dvc.yaml`) are kept unchanged as read-only history.

### Headline results (test = 2017-07..12; all fitting on 2016)

- **M1 efficiency (peer benchmark):** 1,371 buildings assessed on electricity; rank stability 2016→2017 Spearman 0.958, band agreement 0.887. ENERGY STAR check (Hog, n=48): Spearman +0.514 vs +0.344 for a no-peer ranking.
- **M2 prediction (XGBoost, 1,528 buildings):** t+1h MAE 5.77 kWh vs persistence 7.08, seasonal-naive 17.23, dummy 144.99 (R² 0.994). t+24h MAE 11.88 vs persistence 15.13.
- **M3 anomaly (1,514 detectors on M2 residuals):** on synthetic injections, hour-level F1 0.294 vs 0.185 (time-of-week) and 0.162 (raw z-score); window detection 77–94% across spike, level shift, baseload and weekend types.
- **M4 performance:** electricity change-point models, median test CV(RMSE) 0.186 vs 0.233 for the 1P baseline; RF drivers test R² 0.282 vs −0.021 for the peer-mean baseline.
- **Recommendations:** 4,453 actions for 1,414 of 1,636 buildings, each with its model evidence; priority scores are catalogue assumptions, not measured savings.

### Also in this PR

- W&B entity and project in `configs/phase1.yaml` (`tracking.wandb`), overridable with `WANDB_ENTITY`; the entity is `null` until the team picks one.
- CI: `.github/workflows/ci.yml` runs Python 3.9 on ubuntu-latest, installs from `pyproject.toml`, and runs pytest with `WANDB_MODE=disabled` and no DVC data. Tests that need real data or model files skip. In a local clean-environment run: 76 passed, 56 skipped. With real data: 83 passed, 50 skipped.
- FastAPI app and 8-view dashboard: `src/green_building/api/app.py`, `dashboard/index.html`.

### Open questions

1. **Units of the non-electric meters: now narrower.** The BDG2 wiki says energy meters are kWh and volume meters litres, and that the Kaggle data was not fully converted. We checked our `raw/` files against `kaggle.csv`: at the 16 Kaggle sites they equal the Kaggle values × the wiki's factor exactly (`reports/phase1/data/units_check_kaggle.csv`, `docs/DATA_CARD.md` § Units). So chilled water and hot water there are kWh. Steam is **volume** (lbs × 0.305 → "litres") at Bull, Cockatoo, Eagle, Hog and Peacock, and its unit is unknown at Moose. Gas, water, irrigation, solar and the non-Kaggle sites (Mouse, Shrew, Swan) cannot be checked this way. The default stays native units, compared within a site. **Decision needed:** allow cross-site comparison for chilled water and hot water at the verified sites?
2. **Is `rating` (A–G, UK/IE sites) a UK Display Energy Certificate grade?** BDG2 describes it only as "Other building energy ratings". An A–G scale at UK university sites is consistent with DECs but unconfirmed. It stays an external check only. It could be confirmed against the public DEC register if building identities are known.
3. **Coverage thresholds: tested, robust.** `min_train_coverage` (share of 2016 days with a valid daily total) is used only by Model 1; the 20-of-24-hour daily rule feeds Models 1 and 4. A sensitivity rerun of M1 (`reports/phase1/sensitivity/coverage_m1.json`) shows almost no change in electricity:

   | Scenario | Assessed | Rank stability | Band agreement | ENERGY STAR ρ |
   |---|---|---|---|---|
   | 40% days, 20/24 h | 1,372 | 0.958 | 0.887 | +0.514 |
   | **50% days, 20/24 h (current)** | **1,371** | **0.958** | **0.887** | **+0.514** |
   | 70% days, 20/24 h | 1,365 | 0.958 | 0.887 | +0.509 |
   | 50% days, 22/24 h | 1,369 | 0.958 | 0.886 | +0.514 |
   | 50% days, 24/24 h | 1,363 | 0.958 | 0.890 | +0.512 |

   Across all meters, assessed series range from 2,648 to 2,689 (2,687 today). Irrigation is the most sensitive: 32 series → 23 at 24/24 h. That matters little. Irrigation has only 32 M1 series (all at one site), and M4 marks none of its 35 change-point models as reliable (validation CV(RMSE) ≤ 0.30). So it doesn't drive weather-based findings, and the thresholds are not tuned for it. Rules looser than 20/24 h could not be tested without rebuilding the daily table. **Proposal:** keep the current thresholds.
4. **W&B team entity:** which shared entity to use (`tracking.wandb.entity`), and the CI secrets if tracking ever runs in CI.
5. **Future of the CBECS Model 1 and the ENB2012 pipeline.** Their DVC objects are not on DagsHub (`docs/DVC_STATUS.md`). Keep them as separate modules, or retire them?

### Before merging

- [ ] Project owner fills in the approval and license TODOs in `docs/DATA_CARD.md`
- [ ] Rvk1110 and Saakshi push their missing DVC objects (`docs/DVC_STATUS.md`)
- [ ] `dvc status -c` prints nothing (the concrete test that all DVC objects are on DagsHub)
- [ ] Team sign-off on the architecture (`docs/phase1_architecture.md`)
- [ ] CI is green on this PR

🤖 Generated with [Claude Code](https://claude.com/claude-code)
