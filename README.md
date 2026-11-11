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
| `POST /api/v1/predict/energy` | Model 2 electricity forecast (t+1h or t+24h) from hourly readings and weather you send |
| `POST /api/v1/score/anomaly` | Model 3 anomaly scores, flags and episodes for a window of hours |
| `GET /api/v1/models` | Per model: name, W&B Registry version, source (`registry` or `local`) and quality-gate status; no paths |

Models are loaded from the W&B Registry (`gba-*:production`) when W&B is reachable, otherwise from
`artifacts/models/phase1/` (`dvc pull dvc.yaml`); see `docs/TRACKING.md`. Set `WANDB_MODE=disabled` to force local files.

**Deprecated:** `src/green_building/models/energy_prediction/inference_api.py` (the original Model 2 demo API on
port 8002, also mounted at `/model2-legacy`) is superseded by `/api/v1/predict/energy`, which serves the Phase 1
Model 2 trained on all buildings with the training feature code. It is kept unchanged for the legacy page
`dashboard/model2_phase1.html` and will be moved to `legacy/` in a later phase; do not build on it.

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
