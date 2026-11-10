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
| DVC dataset versioning | Done (Phase 1 fully pushed) | `dvc.yaml` (11 stages) locked in `dvc.lock`; `dvc status -c dvc.yaml` → "Cache and remote 'dagshub' are in sync". Fresh clone + `dvc pull` → `dvc status` shows only `track: always changed` (declared `always_changed`). Legacy objects (out of Phase 1 scope): the four CBECS Model 1 objects were pushed 2026-11-10; the two ENB2012 objects are pending push by Rvk1110; see `docs/DVC_STATUS.md` |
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
- CI: `.github/workflows/ci.yml` runs Python 3.9 on `ubuntu-24.04` (pinned: `ubuntu-latest` is now 26.04, which has no Python 3.9 build), installs from `pyproject.toml`, and runs the tests with `WANDB_MODE=disabled` and no DVC data. Tests that need real data or model files skip. Before Part 1: pytest, 76 passed, 58 skipped (locally with the data: 85 passed, 50 skipped). With Part 1: `python scripts/run_quality_checks.py`, 161 passed, 14 skipped (all `data`) without DVC data on Python 3.9 and 3.11 (see below).
- Reproducibility fixes: `.gitattributes` checks text files out with LF on every OS, and `.dvcignore` excludes `__pycache__/`/`*.pyc`. Both were needed for `dvc.lock` hashes to match in a fresh clone; followed by `dvc commit` only (no stage re-run; parsed values of every affected report compared before and after: identical).
- Presentation page `/present`: the Phase 1 checklist rendered from the repo's own reports (`/api/phase1/summary`), plus an interactive "Try the models" part (`/api/demo/*`): live Model 2 feature rows and predictions with contributions, what-if inputs, forecast explorer, Model 3 thresholds, Model 1 band cut-offs, Model 4 change-point at a chosen temperature, recommendations. Read-only; a smoke test asserts the live outputs reproduce the stored ones.
- FastAPI app and 8-view dashboard: `src/green_building/api/app.py`, `dashboard/index.html`.

### Part 1: model testing and quality gates (branch `part1-model-testing`, Saakshi)

Merged into `phase1-integration` through its own PR (full text: `docs/PR_part1_model_testing.md`).

- **One command:** `python scripts/run_quality_checks.py` (also `make check`). It runs the full suite, prints the quality-gate table and `ALL CHECKS PASSED` / `FAILED: …`, and exits non-zero on any failure. CI runs it. Guide: `docs/TESTING.md`.
- **Tests:** 76 passed / 58 skipped → 161 passed / 14 skipped (all `data`, "needs DVC data"). The 50 always-skipped legacy tests moved to `legacy/tests/` (none deleted).
- **Model-level tests** for M1–M4 on the synthetic fixture: the saved artifacts load and reproduce the stored outputs, outputs have the right shape and range, and each model beats its baseline. A refit proves M2 never fits on test hours.
- **14 quality gates** on the committed metrics (`configs/quality_gates.yaml`), plus a 5% regression guard against the values at `a15aaf9`. All pass. Three documented exceptions: M4 water (0.658 vs 1P 0.652), M4 irrigation (equal to 1P) and M1 rating letters (peer −0.501 vs global −0.535).
- **Model cards** for M1–M4, recommendations and the legacy CBECS Model 1: `docs/model_cards/`.
- `/present` now shows 161/14 tests, because `reports/phase1/tests/junit.xml` was regenerated without DVC data.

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
5. **Future of the CBECS Model 1 and the ENB2012 pipeline.** The CBECS Model 1 DVC objects are on DagsHub since 2026-11-10; the ENB2012 objects are not (`docs/DVC_STATUS.md`). Keep them as separate modules, or retire them?

### Before merging

- [ ] Project owner fills in the approval and license TODOs in `docs/DATA_CARD.md`
- [x] Phase 1 DVC objects on DagsHub: `dvc status -c dvc.yaml` in sync; fresh clone + `dvc pull` → only `track: always changed` (`docs/DVC_STATUS.md`)
- [x] Legacy, out of Phase 1 scope: Saakshi pushed the four CBECS Model 1 objects (2026-11-10; `dvc status -c` in sync)
- [ ] Legacy, out of Phase 1 scope: Rvk1110 pushes the two ENB2012 objects (`docs/DVC_STATUS.md`); not needed by the Phase 1 pipeline
- [ ] Part 1 (`part1-model-testing`) merged into `phase1-integration` after review
- [ ] Team sign-off on the architecture (`docs/phase1_architecture.md`)
- [ ] CI is green on this PR (green on `phase1-integration` since the runner pin)

🤖 Generated with [Claude Code](https://claude.com/claude-code)
