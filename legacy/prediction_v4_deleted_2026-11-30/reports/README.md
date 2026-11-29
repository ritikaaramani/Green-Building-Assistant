# gba-prediction v4 (candidate)

Written by `scripts/train_m2_version.py`. `m2_electricity_h*.json`: training and evaluation of this version, with v0 and persistence on the same test rows. `phase1/...` and `model1/...` are laid out like `reports/` so `scripts/promote.py --metrics-root reports/phase3/versions/v4` runs the unchanged quality gates: `phase1/prediction/metrics.json` is this version's; every other file is a byte copy of the committed `reports/` file (the other models are unchanged).
