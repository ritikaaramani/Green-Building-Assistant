# DVC remote status

Remote: DagsHub `https://dagshub.com/ritikaaramani/Green-Building-Assistant.dvc` (remote `dagshub`, default).
Last checked 2026-11-10.

## Phase 1 pipeline: fully pushed and reproducible

- All outputs of the integrated pipeline (`dvc.yaml`, 11 stages, all locked in `dvc.lock`) and the BDG2 inputs it
  reads (`data/raw/bdg2.dvc`, `data/processed/bdg2_integrated.parquet.dvc`) are on the remote:
  `dvc status -c dvc.yaml` → "Cache and remote 'dagshub' are in sync."
- **Fresh-clone test** (Windows, Git `core.autocrlf=true`, empty DVC cache, clone of `phase1-integration`):
  `dvc pull` fetched 1,591 files; `dvc status dvc.yaml data/raw/bdg2.dvc data/processed/bdg2_integrated.parquet.dvc`
  reports only `track: always changed`. That stage is declared `always_changed` in `dvc.yaml` (it logs to W&B), so DVC
  always lists it; no dependency or output differs.
- Two fixes made this hold on every OS: `.gitattributes` checks text files out with LF (the lock had been written from a
  mixed CRLF/LF working copy), and `.dvcignore` excludes `__pycache__/` and `*.pyc` (they had been hashed into the
  `src/green_building/{recommendations,tracking}` directory dependencies). Both were followed by `dvc commit` only;
  no stage was re-run and no output changed.

Teammates:

```powershell
git clone -b phase1-integration https://github.com/ritikaaramani/Green-Building-Assistant.git
dvc pull dvc.yaml data/raw/bdg2.dvc data/processed/bdg2_integrated.parquet.dvc
dvc status dvc.yaml          # expect only "track: always changed"
```

The other BDG2 pointers (`data/processed/bdg2.dvc`, `data/processed/features/*.dvc`) are also on the remote but are
not inputs of the Phase 1 pipeline.

## Legacy artifacts (out of Phase 1 scope)

These objects belong to the earlier CBECS Model 1 and the ENB2012 pipeline. No Phase 1 stage reads them
(none is referenced by `dvc.yaml`; all six are standalone `.dvc` pointers). They exist in no cache available
here and can only be pushed by their owners, from the machine that created them. **Pending: Rvk1110 and Saakshi.**

| Pointer file | Path | md5 | Size | Added by (commit) |
|---|---|---|---|---|
| `dataset-sai/ENB2012_data.xlsx.dvc` | `dataset-sai/ENB2012_data.xlsx` | `a708d1e11eb6ffe4cf039e32f0bdbf64` | 76,189 B | Rvk1110 (`b6dd4e1`, 2026-10-14) |
| `data/processed/energy_efficiency_clean.csv.dvc` | `data/processed/energy_efficiency_clean.csv` | `c129d9aff5c8f27d5f34af43363e7475` | 36,297 B | Rvk1110 (`b6dd4e1`, 2026-10-14) |
| `data/raw/model1_cbecs2018.dvc` | `data/raw/model1_cbecs2018/` | `be531a35b19eeb724795cd1def4c053a.dir` | — | Saakshi-babu (`5ebb4fc`, 2026-10-14) |
| `data/interim/model1.dvc` | `data/interim/model1/` | `1176711ae490de3cc85730a0264880b7.dir` | — | Saakshi-babu (`4de5426`, 2026-10-15) |
| `data/processed/model1.dvc` | `data/processed/model1/` | `1f303e5f8f2dccf01e1f29414af9a93e.dir` | — | Saakshi-babu (`4de5426`, 2026-10-15) |
| `artifacts/models/model1.dvc` | `artifacts/models/model1/` (3 files, 2,218,736 B) | `02659eedd0a83a29fe4c22e9689c3489.dir` | 2.2 MB | Saakshi-babu (`5f220b8`, updated `2367c6e`, 2026-10-15) |

The Model 1 objects were added with `dvc add` before a DVC remote existed (`docs/model1_work_log.md`:
"No DVC remote configured yet"), so they live only in Saakshi's local DVC cache. `artifacts/models/model1/`
holds `baseline_logreg.joblib`, `xgboost.joblib` and `final_ensemble.joblib`.

## Fix (run by the owner of each object, from their own clone)

```powershell
git pull                                  # gets .dvc/config with the dagshub remote
dvc push dataset-sai/ENB2012_data.xlsx.dvc data/processed/energy_efficiency_clean.csv.dvc          # Rvk1110
dvc push data/raw/model1_cbecs2018.dvc data/interim/model1.dvc data/processed/model1.dvc artifacts/models/model1.dvc   # Saakshi
```

The pushed md5 must match the table above; if the local file has changed since, `dvc status` will show it.
