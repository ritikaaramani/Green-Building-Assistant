# gba-anomaly v1 (candidate)

Written by `scripts/train_m3_version.py`. `m3_electricity.json`: this version and v0 on the same injected 2017 H2 hours. `phase1/...` and `model1/...` are laid out like `reports/` so `scripts/promote.py --model gba-anomaly --metrics-root reports/phase3/versions/gba-anomaly/v1` runs the unchanged quality gates: `phase1/anomaly/metrics.json` is this version's; every other file is a byte copy of the committed `reports/` file. Detector files: `artifacts/models/phase3/anomaly/v1` (git-ignored; W&B).
