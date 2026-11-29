# 🌱 AI-Based Green Building Assistant

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Status](https://img.shields.io/badge/Status-In%20Development-orange.svg)]()

An end-to-end intelligent platform for monitoring, predicting, and optimizing energy consumption, operational efficiency, and sustainability compliance in smart and green buildings.

---

## 📌 Table of Contents

- [Overview](#-overview)
- [Key Features](#-key-features)
- [System Architecture](#-system-architecture)
- [Directory Structure](#-directory-structure)
- [Tech Stack](#-tech-stack)
- [Getting Started](#-getting-started)
- [Docker & Containerisation](#-docker--containerisation)
- [Testing & quality gates](#-testing--quality-gates)
- [Documentation](#-documentation)
- [Project Roadmap](#-project-roadmap)
- [Contributing](#-contributing)
- [License](#-license)

---

## 🌟 Overview

The **AI-Based Green Building Assistant** leverages machine learning and IoT telemetry to provide actionable insights for building managers, sustainability officers, and facility engineers. By analyzing historical and real-time sensor data (HVAC, lighting, occupancy, weather), the system minimizes carbon footprint, lowers operational expenditures, and assists in green building standard compliance (LEED, BREEAM, etc.).

---

## 🚀 Key Features

* **⚡ Energy Consumption Forecasting**: High-accuracy time-series models to predict power, heating, and cooling loads.
* **🚨 Telemetry Anomaly Detection**: Unsupervised and semi-supervised anomaly detection for HVAC malfunctions and energy leaks.
* **📊 Efficiency Benchmarking**: Continuous scoring against international green building benchmarks.
* **💡 Smart Recommendations**: Rule-based and model-driven recommendations for load shedding, setpoint adjustments, and occupancy optimization.
* **🖥️ Interactive Dashboard**: Real-time visualization interface for building telemetry, analytics, and operational controls.
* **📈 Observability & Alerting**: Production-grade metrics monitoring via Prometheus and Grafana dashboards.

---

## 🏗️ System Architecture

```mermaid
flowchart TD
    subgraph Data Sources
        S1[IoT Telemetry / BMS]
        S2[Weather Forecasts]
        S3[Occupancy Sensors]
    end

    subgraph Data Pipeline
        DP[data/raw -> interim -> processed]
        FE[Feature Engineering]
    end

    subgraph AI/ML Engine
        M1[Energy Prediction Models]
        M2[Anomaly Detection Engine]
        M3[Efficiency Scoring]
        REC[Recommendations Engine]
    end

    subgraph Serving & UI
        API[FastAPI Backend]
        UI[Frontend Dashboard]
    end

    subgraph Monitoring
        PROM[Prometheus Metrics]
        GRAF[Grafana Dashboards]
    end

    S1 & S2 & S3 --> DP --> FE
    FE --> M1 & M2 & M3
    M1 & M2 & M3 --> REC
    M1 & M2 & M3 & REC --> API
    API --> UI
    API --> PROM --> GRAF
```

---

## 📁 Directory Structure

```text
ai-green-building/
├── .github/
│   └── workflows/            # GitHub Actions CI/CD pipelines
├── artifacts/
│   ├── models/               # Serialized model checkpoints and weights
│   └── reports/              # Automated pipeline run summaries & metadata
├── configs/                  # Environment, model, and pipeline configurations
├── data/
│   ├── external/             # Third-party datasets (weather data, benchmarks)
│   ├── interim/              # Partially transformed intermediate data
│   ├── processed/            # Canonical datasets ready for model training
│   └── raw/                  # Immutable original sensor logs and dumps
├── deployment/
│   ├── huggingface/          # Hugging Face Spaces deployment manifests
│   └── nginx/                # Reverse proxy and gateway configurations
├── docs/                     # Technical specifications and API documentation
├── frontend/
│   ├── public/               # Static assets
│   └── src/
│       ├── components/       # Reusable UI elements
│       ├── pages/            # Application views (Dashboard, Analytics, Alerts)
│       ├── services/         # API clients and data fetchers
│       └── types/            # TypeScript type declarations
├── monitoring/
│   ├── alerts/               # Alertmanager rules and trigger definitions
│   ├── grafana/
│   │   ├── dashboards/       # JSON dashboard templates
│   │   └── provisioning/     # Automated datasources & dashboards setup
│   └── prometheus/           # Prometheus scraping configurations
├── notebooks/                # Exploratory data analysis (EDA) and research
├── pipelines/                # Data pipelines and training automation scripts
├── reports/
│   ├── evaluation/           # Model validation and benchmark reports
│   └── figures/              # Generated plots and visualizations
├── src/
│   └── green_building/       # Core application package
│       ├── api/              # RESTful API application and routes
│       ├── data/             # Ingestion and raw data handlers
│       ├── evaluation/       # Performance metrics and evaluation logic
│       ├── features/         # Feature engineering transforms
│       ├── models/           # Model definitions and architectures
│       │   ├── anomaly_detection/
│       │   ├── common/
│       │   ├── efficiency/
│       │   └── energy_prediction/
│       ├── monitoring/       # Application telemetry and data drift tracking
│       ├── recommendations/  # Optimization recommendation engine
│       ├── tracking/         # Experiment tracking and logging utilities
│       └── utils/            # Shared helper functions
└── tests/
    ├── integration/          # Multi-component and API integration tests
    ├── smoke/                # Deployment and pipeline health smoke tests
    └── unit/                 # Unit tests for functions and classes
```

---

## 🛠️ Tech Stack

* **Backend & API**: Python 3.10+, FastAPI, Uvicorn, Pydantic
* **Machine Learning**: Scikit-Learn, XGBoost, PyTorch / TensorFlow, Statsmodels
* **Data Management**: Pandas, NumPy, Polars, DVC
* **Frontend**: React / Vite / TypeScript, Tailwind CSS, Chart.js / Recharts
* **Monitoring & Ops**: Prometheus, Grafana, Docker, Nginx, GitHub Actions

---

## 🚦 Getting Started

### 1. Clone the Repository
```bash
git clone https://github.com/your-username/ai-green-building.git
cd ai-green-building
```

### 2. Environment Setup
```bash
# Create and activate virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies (once requirements.txt is configured)
# pip install -r requirements.txt
```

### 3. Running the Services
```powershell
# API + dashboard + Phase 1 presentation (one process)
.venv\Scripts\python.exe -m uvicorn src.green_building.api.app:app --port 8000
```

| URL | What |
|---|---|
| http://127.0.0.1:8000/ | Dashboard over the Phase 1 outputs |
| http://127.0.0.1:8000/present | Phase 1 presentation and the interactive "Try the models" demo |
| http://127.0.0.1:8000/docs | OpenAPI reference for every endpoint |
| `POST /api/v1/predict/energy` | Model 2 forecast (t+1h or t+24h) from hourly readings and weather you send; electricity by default, optional `meter` for the other trained meters (with optional `other_readings`) |
| `POST /api/v1/score/anomaly` | Model 3 anomaly scores, flags and episodes for a window of hours; optional `meter` (default electricity) |
| `GET /api/v1/models` | Per model: name, W&B Registry version, source (`registry` or `local`) and quality-gate status; no paths. Also lists the meters served per kind |

Models are loaded from the W&B Registry (`gba-*:production`) when W&B is reachable, otherwise from
`artifacts/models/phase1/` (`dvc pull dvc.yaml`); see `docs/TRACKING.md`. Set `WANDB_MODE=disabled` to force local files.

Per meter: electricity is the Phase 1 model (`gba-prediction` / `gba-anomaly`, unchanged). Every other trained meter
is a separate Registry entry `gba-prediction-<meter>` / `gba-anomaly-<meter>` with local files under
`artifacts/models/phase1/{prediction,anomaly}_meters/<meter>/`. Values for those meters are in the meter's own unit
(the `*_kwh` field names are kept from Phase 1; the response's `unit` says `kWh` or `native (unconfirmed)`).
Models: `docs/model_cards/M2_prediction_meters.md`, `docs/model_cards/M3_anomaly_meters.md`.

**Deprecated:** `src/green_building/models/energy_prediction/inference_api.py` (the original Model 2 demo API on
port 8002, also mounted at `/model2-legacy`) is superseded by `/api/v1/predict/energy`, which serves the Phase 1
Model 2 trained on all buildings with the training feature code. It is kept unchanged for the legacy page
`dashboard/model2_phase1.html` and will be moved to `legacy/` in a later phase; do not build on it.

---

## 🐳 Docker & Containerisation

The project provides a production-grade, containerized deployment using Docker and Docker Compose, targeting **Python 3.11 Slim (Debian Bookworm)** on native **ARM64 (Apple Silicon M-series)** and **x86_64** architectures.

### 1. Prerequisites
- Docker Engine 24.0+ (or Docker Desktop 4.25+)
- Docker Compose 2.20+
- Host platform: macOS (Apple Silicon ARM64 / Intel), Linux, or Windows with WSL2

### 2. Architecture & Security Highlights
- **Base Image**: `python:3.11-slim` (Debian Bookworm) avoids Alpine `musl libc` incompatibilities with scientific Python binaries (`numpy`, `scipy`, `xgboost`, `pyarrow`).
- **System Libraries**: Bundles `libgomp1` (GNU OpenMP runtime required by XGBoost) and `curl` (for health probes).
- **Security (Non-Root Execution)**: Executes under an unprivileged user `appuser:appgroup` (`UID 1000`, `GID 1000`) instead of root.
- **Layer Optimization**: Dependency installation (`pyproject.toml`) is isolated in an early cached layer before application code is copied.
- **Dual Import Support**: Configures `PYTHONPATH="/app:/app/src"` so both `src.green_building` and `green_building` package imports resolve seamlessly without requiring setuptools packaging.
- **Decoupled Liveness**: Container health checks monitor `/docs` for process and ASGI responsiveness, separating server liveness from DVC dataset availability.

### 3. File Layout
| Path | Description |
|---|---|
| `deployment/docker/Dockerfile.api` | Production Dockerfile for FastAPI + Dashboard |
| `.dockerignore` | Build context optimization excluding Git, caches, raw datasets, and secrets |
| `docker-compose.yml` | Container orchestration with volume mounts, environment injection, and health checks |
| `.env.example` | Template for environment variables (`WANDB_API_KEY`, `WANDB_MODE`, `GBA_MODEL_ALIAS`) |
| `docs/DOCKER_DEMO.md` | Step-by-step 7-minute live technical demonstration guide |

### 4. Quickstart: Running with Docker Compose

```bash
# 1. Setup environment configuration
cp .env.example .env
# Edit .env locally: set GBA_API_KEY and GBA_GRAFANA_ADMIN_PASSWORD to unique random secrets.
# Grafana anonymous Viewer access is for the localhost demo only. Do not expose publicly.
# A pre-existing Grafana volume retains its initialized admin password; rotate it separately.

# 2. Build the API Docker image
docker compose build api

# 3. Start the container in detached mode
docker compose up -d

# 4. View service status and health
docker compose ps

# 5. Tail container logs
docker compose logs -f api
```

### 5. Accessing Services
| Interface | URL | Description |
|---|---|---|
| **Web Dashboard** | `http://localhost:8000/` | Interactive Phase 1 overview and energy analytics |
| **OpenAPI Docs (Swagger)** | `http://localhost:8000/docs` | Interactive API documentation and schema explorer |
| **Phase 1 Presentation** | `http://localhost:8000/present` | Architecture summary and live model demonstration |
| **Application Liveness** | `http://localhost:8000/docs` | Probed by Docker `HEALTHCHECK` for container liveness |
| **Data Readiness** | `http://localhost:8000/api/health` | Output parquet files readiness (`ok` or `incomplete`) |
| **Model Registry Info** | `http://localhost:8000/api/v1/models` | Reports active model source (`registry` vs `local`) and quality gates |

### 6. Storage & Volume Mount Architecture
- **Model Registry Cache (`gba-registry-cache` volume)**: Named volume mounted at `/app/artifacts/models/registry`. Writable by UID 1000; persists models downloaded from W&B across container restarts.
- **Read-Only Bind Mounts (`:ro`)**:
  - `./configs:/app/configs:ro` — Safe configuration management.
  - `./reports:/app/reports:ro` — Exposes evaluation reports and metrics.
  - `./dashboard:/app/dashboard:ro` — Serves frontend dashboard assets.
  - `./docs:/app/docs:ro` — Serves documentation for presentations.
  - `./models:/app/models:ro` — Local fallback model weights.
  - `./data:/app/data:ro` — Protects source and processed datasets from unintended container writes.

### 7. Model & Data Lifecycle Management
The container distinguishes four operational stages:
1. **Application Liveness**: FastAPI starts and serves `/` and `/docs` independently of ML artifact presence.
2. **Data Readiness**: `/api/health` reports which pipeline outputs are present. Missing DVC tables do not crash the service.
3. **Model Availability**: `/api/v1/models` checks W&B Registry first (when `WANDB_API_KEY` is provided), falling back gracefully to local files (`artifacts/models/phase1` or `models/`) when `WANDB_MODE=disabled`.
4. **Model Inference**: Calls to `/api/v1/predict/energy` and `/api/v1/score/anomaly` execute inference when required tables and model weights exist, or return structured HTTP 503/422 responses with actionable diagnostic messages.

### 8. Stopping and Teardown
```bash
# Stop containers without deleting data
docker compose down

# Stop containers and remove named volumes (clean slate)
docker compose down -v
```

### 9. Deploying on Render
Render builds `deployment/docker/Dockerfile.api` directly and ignores `docker-compose.yml`, so nothing is bind-mounted.
`render.yaml` (Blueprint) sets the Dockerfile path, build context, health check (`/docs`) and env vars.
1. In Render: **New → Blueprint**, pick this repo and branch.
2. Set the two secret env vars it asks for: `DAGSHUB_USER` (DagsHub username) and `DAGSHUB_TOKEN` (DagsHub access token).
   The DVC remote is private, so without them the API starts with no data (`/api/health` → `incomplete`, `/api/v1` → 503).
3. On start, `deployment/docker/entrypoint.sh` runs `dvc pull dvc.yaml` (~2.7 GB: unified tables, model outputs, models)
   if the files are missing, deletes the token from disk, then starts Uvicorn on Render's `$PORT`. Render's disk is
   ephemeral, so the pull repeats after every deploy, restart or wake from sleep.
4. Plan: measured locally, the server uses ~175 MB after start and ~1.0 GB after the live demo requests, so the 512 MB
   plans (free, starter) run out of memory; `render.yaml` uses `standard` (2 GB).

### 10. Deploying on Vercel
A Vercel Python function is capped at 500 MB **in total** (code + dependencies + files), and the full pipeline output
(~2.7 GB) does not fit. Since 2026-11-27 **no data file is in the function bundle**: the small tables, models and
reports (14 DVC files, 159 report files) are downloaded once per cold start, and the large tables are read per
building from DagsHub (item 5).

> DagsHub public: BDG2 is CC BY-SA 4.0, no personal data (the reports and data fetched at runtime come from the
> public DagsHub repo; `docs/DATA_CARD.md` "Public DagsHub repository").

> **Rule: nothing new goes into the function bundle.** A new file the API reads is a DVC output (add it to `OUTPUTS`
> in `deployment/vercel/fetch_data.py`, or read it per building through `remote_data.py`) or a git file under
> `reports/` (fetched automatically); anything else large goes into `.vercelignore`. A new dependency needs a
> `vercel build` size check, and `uv.lock` must be regenerated (`uv lock`; CI runs `uv lock --check`).

1. In Vercel: **Add New → Project**, import this repo and pick the branch. Leave the framework preset on FastAPI and the
   install/build commands on their defaults; `vercel.json` sets the build command.
2. Add the env vars `DAGSHUB_USER` and `DAGSHUB_TOKEN` (DagsHub access token) to the project, for the build **and**
   at runtime. Without them the build stops and says so; set `GBA_SKIP_DATA_FETCH=1` to deploy with no data.
3. What happens:
   - Install: Vercel installs the base dependencies from the committed **`uv.lock`** (build log: "Installing required
     dependencies from uv.lock"), i.e. the exact versions of every package, not a fresh resolution of `pyproject.toml`.
     W&B, DVC and matplotlib are in the `pipeline` extra, which Vercel does not install. On Linux, xgboost comes as
     `xgboost-cpu`, because the `xgboost` wheel pulls in ~200 MB of CUDA.
   - Build: `deployment/vercel/fetch_data.py` downloads nothing. It writes `deployment/vercel/runtime_manifest.json`
     (the DVC files of its `OUTPUTS` with their md5 from `dvc.lock`, and every git file under `reports/` with its
     sha256 and the deployed commit) and deletes `reports/` from the build directory. `GBA_BUNDLE_DATA=1` restores the
     old behaviour (download into the bundle). The legacy `models/` folder is in `.vercelignore`.
   - Cold start: `src/green_building/runtime_files.py` downloads the manifest into `/tmp/gba_runtime` in the
     background: DVC objects from DagsHub's DVC remote (md5 checked), report files from DagsHub's mirror of this repo
     at the deployed commit (sha256 checked; falls back to the branch if the mirror is behind), all with gzip transfer
     encoding. `/api/*` and `/reports/*` requests wait for it (503 "still loading" after 90 s or on a failed DVC
     file; a report file that cannot be fetched is logged and its endpoint says "not available"). Pages and `/docs`
     do not wait.
   - Bundle (`vercel build`, 2026-11-27): **427.16 MB of 500 MB (72.84 MB headroom)**; it was 496.53 MB (3.47 MB
     left). Moved out: 54.7 MB of DVC files, 7.2 MB of reports, 6.2 MB legacy Model 2 model (never loaded on Vercel).
   - Do not add a custom install command: with one, Vercel caps the function at 225 MB and the build fails.
4. Measured with `vercel build` (CLI 65.14.0, `@vercel/python` 31.0.1, uv 0.11.3) and the built function run under
   Vercel's Python runtime with an empty `/tmp` (2026-11-27):
   - Cold start ~11 s (package install ~4 s), then the first `/api` request waits ~8 s for the runtime files (74 MB on
     disk; 16 DVC + 64 report downloads in parallel). Warm requests take 0.01–0.6 s as before.
   - `/tmp` use is 326 of 500 MB (packages 251, runtime files 74, remote cache 2).
   - 31 endpoints answered 200; 9 sampled responses (efficiency, recommendations, building daily and anomalies, demo
     predict, site portfolio and Model 1, `/api/v1/models`, evaluation) are identical to a local full-data run.
5. Everything works, including the per-building hourly, prediction and anomaly views, the live demo and
   `POST /api/v1/score/anomaly`. The large tables (`panel_hourly`, `meter_readings`, stored predictions and anomaly scores,
   the Model 3 detectors) are not in the function. `src/green_building/remote_data.py` reads only the requested building's
   rows from DagsHub at request time. It uses partial reads through DagsHub's S3 API, resolves each file through
   `dvc.lock`, and uses the same `DAGSHUB_*` variables, which must also be available at runtime.
   - The first view of a building takes ~2–6 s; a repeat view while the function is warm takes ~0.1 s.
   - On Render and local runs the files are on disk, and local files are always used first.
   - `GBA_REMOTE_DATA=0` turns remote reads off; those endpoints then return 503 "not available in this deployment".
6. CLI alternative: `npx vercel deploy` from the repo root. `.vercelignore` keeps the local data, `.venv` and
   `.dvc/config.local` (your token) out of the upload.

---

## ✅ Testing & quality gates

One command runs every test and checks every model against its baseline (macOS, Linux, Windows):

```bash
python scripts/run_quality_checks.py        # or, on Mac/Linux: make check
```

It runs the full pytest suite with W&B off, prints a table of the quality gates (model value vs baseline, PASS/FAIL),
ends with `ALL CHECKS PASSED` or `FAILED: …`, and exits non-zero if anything fails. CI runs the same command.
Gates live in `configs/quality_gates.yaml` and read only committed metrics. Tests that need DVC data skip with
"needs DVC data". Details: [docs/TESTING.md](docs/TESTING.md); per-model results: [model cards](docs/model_cards/README.md).
The same gates guard the W&B Registry: `python scripts/promote.py --model gba-prediction --version v1 [--dry-run]` moves
the `production` alias only after that model's gates pass (see [docs/TRACKING.md](docs/TRACKING.md)).

---

## 📚 Documentation

- [Data card (BDG2)](docs/DATA_CARD.md): source, citation, license, acquisition, counts, split, hard rules, limitations.
- [Experiment tracking](docs/TRACKING.md): Weights & Biases setup, what each run logs, model registry.
- [DVC remote status](docs/DVC_STATUS.md): what is on DagsHub and which objects are still missing.
- [Architecture and methods](docs/phase1_architecture.md): unified tables and the four models.
- [Testing & quality gates](docs/TESTING.md): the one command, each test group, each gate and what to do when one fails.
- [Drift monitoring (Phase 3 Part A)](docs/DRIFT.md): detectors, calibrated thresholds, induced scenarios, results, `GET /api/v1/monitoring` contract.
- [Incidents](docs/INCIDENTS.md): post-incident reports (2026-11-27: a unit test moved `gba-prediction:production` to v2).
- [Model cards](docs/model_cards/README.md): one card per model (M1–M4, recommendations, legacy CBECS Model 1) with results vs baseline, quality gates and limitations.

The MIT license below covers this repository's code. The BDG2 data has its own license; see the data card.

---

## 🗺️ Project Roadmap

- [x] Repository and directory structure initialization
- [ ] Exploratory Data Analysis (EDA) on building energy datasets
- [ ] Data preprocessing & feature engineering pipeline
- [ ] Baseline energy prediction model training & evaluation
- [ ] HVAC anomaly detection module implementation
- [ ] FastAPI backend service development
- [ ] Frontend dashboard implementation
- [ ] Prometheus & Grafana observability setup
- [ ] CI/CD automation & containerized deployment

---

## 🤝 Contributing

Contributions, issues, and feature requests are welcome! Feel free to check the issues tab once available.

---

## 📄 License

This project is licensed under the MIT License - see the `LICENSE` file for details.
