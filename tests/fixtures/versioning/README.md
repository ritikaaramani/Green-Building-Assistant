# Version-history fixture

`model_versions_before_wandb_run.json` is `reports/phase3/model_versions.json` as it was before the real W&B run of
2026-11-27 (`git show 03e5f91:reports/phase3/model_versions.json`): gba-prediction v1 and v2 are registered candidates
without a W&B version. The tests of logging, history-mode serving and the retrain gate start from this state, so they
do not depend on what has since been logged to W&B.
