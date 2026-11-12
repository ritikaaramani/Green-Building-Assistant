# 🐳 7-Minute Docker Technical Demonstration Guide
**Project:** AI-Based Green Building Assistant  
**Role:** Senior DevOps Engineer & Container Specialist (Sai)  
**Target Audience:** Engineering Team & Technical Evaluators  
**Duration:** ~7 minutes

---

## ⏱️ Timeline & Presentation Flow

```text
[00:00 - 01:00]  1. Context & Architecture (macOS Host vs Linux ARM64 Container)
[01:00 - 02:15]  2. Dockerfile Deep Dive (Multi-layer caching, non-root UID 1000, libgomp1)
[02:15 - 03:30]  3. Image vs Container & Architecture Verification (docker images, inspect)
[03:30 - 04:45]  4. Docker Compose Orchestration (Port mapping, volumes, bind mounts, .env)
[04:45 - 05:45]  5. Live Container Verification & Health Checks (Liveness vs Data Readiness)
[05:45 - 06:30]  6. Container Internals & Execution (docker exec, non-root write test)
[06:30 - 07:00]  7. Graceful Teardown & Summary
```

---

## 1. Context & Architecture (00:00 - 01:00)

### Talking Points:
> "Welcome everyone. I'm presenting the Docker Containerisation component for the AI-Based Green Building Assistant.
> Our development machine is an Apple Silicon M2 MacBook Air running macOS. In production and containerised environments, we require a predictable, reproducible Linux environment.
> Through Docker, we run a native **Linux Debian Bookworm (ARM64 / aarch64)** container on top of the host kernel using container virtualization (cgroups, namespaces, overlayfs) without the overhead of a full virtual machine."

### Key Concepts to Mention:
- **macOS vs Linux:** macOS uses the Darwin XNU kernel; Docker Desktop runs a lightweight Linux VM (`linuxkit`), allowing native ARM64 Linux containers to execute instructions directly on Apple Silicon without emulation.
- **Debian Slim vs Alpine:** We selected `python:3.11-slim` instead of Alpine Linux because scientific Python libraries (`numpy`, `scipy`, `xgboost`, `pyarrow`) provide pre-compiled wheels for GNU `glibc`. Alpine's `musl libc` causes long compilation times, runtime segfaults, and OpenMP incompatibilities.

---

## 2. Dockerfile Deep Dive (01:00 - 02:15)

### Command to Show:
```bash
cat deployment/docker/Dockerfile.api
```

### Explaining Key Directives:
1. **`FROM python:3.11-slim AS base`**:
   Base layer providing Python 3.11 with minimal Debian footprint (~150 MB).
2. **`RUN apt-get update && apt-get install -y libgomp1 curl ...`**:
   - `libgomp1`: OpenMP runtime essential for XGBoost multi-threaded model inference.
   - `curl`: Tool for container liveness health probes.
   - `apt-get clean && rm -rf /var/lib/apt/lists/*`: Keeps the layer size minimal.
3. **`RUN groupadd -g 1000 appgroup && useradd -u 1000 -g appgroup ...`**:
   Security best practice: Runs as unprivileged `appuser` (UID 1000) instead of root, mitigating container breakout vulnerabilities.
4. **`COPY pyproject.toml /app/` followed by `pip install --no-cache-dir ".[pipeline]"`**:
   The base dependencies plus the `pipeline` extra (DVC for the entrypoint's data pull, W&B for the Registry); the `dev` extra (pytest, ruff) is left out.
   **Docker Layer Caching:** Copying dependency definitions *before* copying the application source prevents code changes from invalidating expensive pip install layers.
   Because `pyproject.toml` uses `[tool.setuptools] packages = []`, dependencies are installed into Python site-packages without packaging the flat repository code.
5. **`ENV PYTHONPATH="/app:/app/src"`**:
   Allows dual imports (`from src.green_building...` and `from green_building...`) without modifying application source code.
6. **`HEALTHCHECK --interval=30s ... CMD curl -f http://localhost:8000/docs || exit 1`**:
   Validates **application liveness** via `/docs` (confirming Uvicorn and ASGI FastAPI are accepting requests) rather than checking whether large DVC datasets exist.

---

## 3. Image vs Container & Architecture (02:15 - 03:30)

### Talking Points:
> "An **Image** is an immutable, read-only template built from ordered filesystem layers.
> A **Container** is an isolated, runnable runtime instance with a thin read-write container layer on top."

### Live Commands:
```bash
# 1. View built images and size
docker images green-building-assistant-api:latest

# 2. Inspect actual image architecture (verifies native ARM64)
docker image inspect green-building-assistant-api:latest --format 'Architecture: {{.Architecture}} | OS: {{.Os}} | Size: {{.Size}} bytes'

# 3. View image layer history
docker history green-building-assistant-api:latest
```

---

## 4. Docker Compose & Storage Architecture (03:30 - 04:45)

### Command to Show:
```bash
cat docker-compose.yml
```

### Key Architectural Choices:
1. **Port Mapping (`8000:8000`)**:
   Binds host port 8000 to container port 8000, routing incoming network traffic through Docker's bridge network into the containerized Uvicorn server.
2. **Storage Separation**:
   - **Named Volume (`gba-registry-cache -> /app/artifacts/models/registry`)**:
     Writable storage managed by Docker engine, preserving downloaded W&B models across container restarts with UID 1000 ownership.
   - **Read-Only Bind Mounts (`:ro`)**:
     `./configs`, `./reports`, `./dashboard`, `./models`, `./docs`, and `./data` are mounted `:ro`. The container can read configuration files, reports, and source data, but cannot tamper with host datasets or configs.
3. **Safe Environment Injection**:
   Credentials such as `WANDB_API_KEY` are read from `.env` at runtime and never baked into the immutable image. Default `WANDB_MODE=disabled` ensures complete offline operation.

---

## 5. Live Container Execution & Health (04:45 - 05:45)

### Live Commands:
```bash
# 1. Start service in detached mode
docker compose up -d

# 2. Verify container state and healthcheck status
docker compose ps

# 3. Stream container startup logs
docker compose logs api

# 4. Test Liveness: Root Dashboard and Swagger docs
curl -s -o /dev/null -w "GET / -> HTTP %{http_code}\n" http://localhost:8000/
curl -s -o /dev/null -w "GET /docs -> HTTP %{http_code}\n" http://localhost:8000/docs

# 5. Test Data Readiness (Distinguished from liveness)
curl -s http://localhost:8000/api/health | jq .

# 6. Test Model Availability (W&B Registry vs Local Fallback)
curl -s http://localhost:8000/api/v1/models | jq .
```

### Explaining the Distinction:
- **Application Liveness (`HTTP 200` on `/docs`, `/`)**: The FastAPI server is healthy and serving static dashboard files and interactive OpenAPI specs.
- **Data Readiness (`status: incomplete` on `/api/health`)**: Accurately reflects that raw 50 GB DVC datasets are not bundled in the container.
- **Model Availability (`GET /api/v1/models`)**: Demonstrates safe fallback to local models under `artifacts/models/phase1` or `models/` when offline, with quality gates evaluated on committed metric reports.

---

## 6. Container Internals & Security Verification (05:45 - 06:30)

### Live Commands:
```bash
# 1. Execute an interactive shell session as non-root user
docker exec -it gba-api whoami
# Expected: appuser

docker exec -it gba-api id
# Expected: uid=1000(appuser) gid=1000(appgroup)

# 2. Verify writable model registry cache volume
docker exec -it gba-api touch /app/artifacts/models/registry/.probe_write
docker exec -it gba-api ls -la /app/artifacts/models/registry/.probe_write
docker exec -it gba-api rm /app/artifacts/models/registry/.probe_write

# 3. Verify read-only data protection
docker exec -it gba-api touch /app/data/.fail_write 2>&1 || echo "Read-only enforcement active!"

# 4. Verify native ARM64 inside Linux container
docker exec -it gba-api uname -m
# Expected: aarch64
```

---

## 7. Graceful Teardown & Wrap-up (06:30 - 07:00)

### Live Commands:
```bash
# Stop containers gracefully
docker compose down
```

### Closing Statement:
> "In summary, we have delivered a containerized API that is secure (non-root UID 1000), multi-arch ready (native ARM64 Debian slim), cleanly decouples application liveness from DVC data readiness, and preserves all existing API and model fallback semantics. Thank you!"

