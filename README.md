# AutoRickshaw Fare Estimation (SCSE3040-G249)

## Project Overview

This repository contains a Python-based machine learning project that estimates auto-rickshaw fares using features such as distance, waiting time, passengers, hour of day, luggage, fuel price, booking channel, and zone.

The project follows the multi-stage MLOps workflow defined in the SCSE3040 mini-project assignment.

## Team Members

- **Group:** G249
- **Problem:** MP072 — Auto-Rickshaw Fare (Nagpur)

| Enrolment No. | Name | GitHub |
|---|---|---|
| S24CSEU1835 | Kanishk Dhiman | @kvnishkdhiman |
| S24CSEU2558 | Tanu Bhati | @TanuBhati0718 |

## Data

- Raw training data: `data/raw/train.csv`
- Later data for exploratory analysis: `data/raw/later.csv`
- Hold-out features for final evaluation: `data/raw/holdout_features.csv`

DVC is used to version-control the large CSV files.

## Setup

```bash
# Clone the repository
git clone <repo-url>
cd SCSE3040-G249-AutoRickshaw-Fare

# Install dependencies
pip install -r requirements.txt

# The raw CSVs are DVC-tracked and not committed.
# If a DVC remote is configured, fetch them with:
dvc pull
```

---

## Stage 1: Data Investigation

### Stage 1 Checklist

- [x] Repository created and pushed to GitHub.
- [x] Both group members listed in this README with enrolment numbers.
- [x] DVC initialized.
- [x] `train.csv` and `later.csv` tracked using DVC.
- [x] Data investigation script created.
- [x] Seven required data checks implemented.
- [x] Findings recorded in `reports/findings.yaml` under `data_issues`.

### Stage 1 Findings

| Problem | Present? | Details |
|---|---|---|
| `leaking_column` | Yes | `fare_paid_receipt_rs` — missing from the holdout file and almost equal to the target |
| `unit_mixup` | No | — |
| `sentinel_value` | Yes | `distance_km = 9999`, 70 rows |
| `duplicate_rows` | Yes | 51 extra rows |
| `stuck_sensor` | No | — |
| `target_typos` | Yes | 12 rows with fares 10x too large |
| `spelling_variants` | No | — |

### Run Data Investigation

```bash
python -m src.data_investigation
```

The script checks all seven data problems and writes the `data_issues` block in `reports/findings.yaml`.

---

## Stage 2: Data Cleaning and MLflow Tracking

### Task 1 — Cleaning Code

Implemented configuration-driven data cleaning using an in-memory copy, preserving the original raw CSV files.

Cleaning operations include:
- Removing duplicate rows.
- Replacing the `9999` distance sentinel.
- Correcting fares entered ten times too large.

**Files:** `params.yaml`, `src/fare_model/data.py`

**Result:** 1051 raw rows were reduced to 1000 cleaned rows. Four pytest tests passed.

```bash
python -m pytest -q
```

### Task 2 — Train v1 with MLflow Tracking

Implemented the first tracked model training run.

The run logs:
- `data_sha256`
- `mae`
- Model artifacts

The trained model is saved as `models/model.joblib`, and experiment metadata is stored in `mlflow.db`.

**Files:** `src/fare_model/model.py`, `.gitignore`, `mlflow.db`, `models/model.joblib`

**Result:**
- Run name: `RandomForest_v1`
- Run ID: `b4fed6fe016140c5a0411a3da97b74b7`
- MAE: `17.5171`
- Four pytest tests passed.

```bash
python -m src.fare_model.model
python -m pytest -q
```

View the MLflow experiment:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000
```

### Task 3 — Try 3+ Settings

Added `model_config` and `run_name` parameters to `train_model()` to support multiple hyperparameter configurations.

Three training runs were completed.

**File:** `src/fare_model/model.py`

**Results:**

| Run | MAE |
|---|---:|
| RandomForest_v1 | 17.5171 |
| RandomForest_v2 | 17.9935 |
| RandomForest_v3 | 17.1684 |

Four pytest tests passed.

### Task 4 — Register Best Model and Champion Alias

Registered the best-performing run, RandomForest_v3, in the MLflow Model Registry.

**Registered model:** `MP072_AutoRickshaw_Fare_Model`

**Version:** 1

**Alias:** `champion`

**Run ID:** `45028a3dcaab4fe38e0c288408a6fa59`

**Best recorded MAE:** `17.1684`

Updated the tracking fields in `reports/findings.yaml`.

### Task 5 — Write Tests

Created automated tests using FastAPI TestClient.

**File:** `tests/test_pipeline.py`

Four tests cover:
1. `GET /health` endpoint.
2. `POST /predict` with valid input.
3. `POST /predict` rejects a negative `distance_km` with `422`.
4. `POST /predict` rejects `fuel_price_rs` above `150` with `422`.

The tests do not need the raw CSVs; they exercise the API against the committed champion model.

**Result:** `python -m pytest -q` → `4 passed`.

```bash
source .venv312/bin/activate
python -m pytest -q
```

### Stage 2 Checklist

- [x] Cleaning code (`params.yaml`, `src/fare_model/data.py`)
- [x] Train v1 with MLflow tracking (`data_sha256`, `mae`)
- [x] Try 3+ settings (3 valid hyperparameter runs)
- [x] Register best model + `@champion` alias (v1 registered)
- [x] Write tests (4 TestClient tests passing)
- [x] `mlflow.db` committed to GitHub with 3+ runs and registered model
- [x] `reports/findings.yaml` tracking fields filled

### Stage 2 Completion Notes

- Restored `models/model.joblib` to the committed champion (`RandomForest_v3`, `300/16`) so the service loads the registered `@champion` model instead of the local v1 model.
- Restored `mlflow.db` to the committed 7-run database, dropping the extra uncommitted duplicate v1 run.
- Cleaned `.gitignore`: removed redundant `reports/*` / `!reports/findings.yaml`, removed `predictions/` so `predictions/holdout_predictions.csv` can be committed in Stage 4, and added `mlartifacts/`.
- Completed the Task 5 test list and restored the Stage 2 checklist.
- Verified `python -m pytest -q` → `4 passed` with the champion model loaded.

---

## Stage 3: FastAPI Service, Docker, CI, Kubernetes, and JSON Logging

### Task 1 — FastAPI Service and Client Rules

Implemented `app/main.py` with:

- `GET /health` returning `{"status": "ok"}`.
- `POST /predict` accepting exactly the eight fields from `PROBLEM.md` section 5.
- `distance_km` must be `>= 0`; `fuel_price_rs` must be `<= 150`. Both rules are enforced in the pydantic schema with `Field`, so invalid requests return `422` before reaching the model.
- `extra="forbid"` rejects unknown fields.

**Files:** `app/main.py`, `tests/test_pipeline.py`

**Result:** A valid request returns a float `predicted_fare_rs`; `distance_km=0` and `fuel_price_rs=150` are accepted, while `distance_km=-0.01` and `fuel_price_rs=150.01` return `422`.

### Task 2 — Docker Image

`Dockerfile` uses `python:3.12-slim`, installs `requirements.txt` before copying the code, copies the FastAPI app and champion model, exposes port `8000`, and starts uvicorn on `0.0.0.0:8000`.

**Files:** `Dockerfile`, `.dockerignore`

**Build and run:**

```bash
docker build -t mp072-api:1.0 .
docker run --rm -p 8000:8000 mp072-api:1.0
```

**Result:** The image builds as `mp072-api:1.0`; the container serves `/health` and `/predict`, and invalid fuel returns `422`.

### Task 3 — GitHub Actions CI

`.github/workflows/ci.yml` triggers on every push and on pull requests to `main`, installs `requirements.txt`, and runs `pytest`.

**File:** `.github/workflows/ci.yml`

**Result:** The latest verified run, `46191365546` on commit `b4b51f5`, is green. The workflow uses the literal `on:` key and runs the same test command for the Stage 3 tweaks.

### Task 4 — Kubernetes Deployment and Service

The Kubernetes files use the exact names, image, replica count, ports, selectors, and probes from `PROBLEM.md` section 6:

- Deployment `mp072-api`, `3` replicas, image `mp072-api:1.0`, container port `8000`.
- Service `mp072-svc`, port `80` forwarding to `8000`, selector `app: mp072-api`.
- Readiness and liveness probes on `/health`; liveness waits longer (`initialDelaySeconds: 20` vs `5`).

**Files:** `k8s/deployment.yaml`, `k8s/service.yaml`

### Task 5 — JSON Logging

`app/main.py` configures the `logging` module with a dedicated `JSONFormatter` and a `StreamHandler(sys.stdout)`. Each prediction writes one compact JSON line to stdout; no log file is written and no personal details are logged.

**File:** `app/main.py`

**Example log line:**

```json
{"timestamp":"2026-11-28T21:30:10.921839Z","endpoint":"/predict","distance_km":5.2,"wait_min":4.0,"passengers":2,"hour":14,"luggage_bags":1,"fuel_price_rs":105.0,"booking":"app","zone":"Market","predicted_fare_rs":144.95}
```

### Stage 3 Checklist

- [x] FastAPI `POST /predict` with exactly the eight fields
- [x] `distance_km >= 0` and `fuel_price_rs <= 150` enforced with pydantic `Field` (422 on violation)
- [x] `GET /health` returns `{"status": "ok"}`
- [x] Dockerfile uses `python:3.12-slim`, installs requirements before code, exposes `8000`, and runs uvicorn on `0.0.0.0:8000`
- [x] `.dockerignore` excludes virtualenvs, secrets, data, tests, MLflow artifacts, docs, CI, and Kubernetes files
- [x] GitHub Actions runs pytest on every push and is green
- [x] Kubernetes Deployment `mp072-api` with `3` replicas and image `mp072-api:1.0`
- [x] Kubernetes Service `mp072-svc` with port `80` → `8000` and matching selector
- [x] Readiness and liveness probes on `/health`; liveness waits longer
- [x] JSON logging to stdout with one JSON line per prediction

### Stage 3 Completion Notes

- Refactored JSON logging to a dedicated `JSONFormatter`; each prediction is one compact JSON line on stdout.
- Tightened `.dockerignore` to exclude `.venv*/`, `.env*`, `mlartifacts/`, docs, CI, and Kubernetes files; the Docker build context no longer includes the local `699 MB` virtualenv.
- Updated CI to run on every push and on pull requests to `main`.
- Removed the unused `Request` import from `app/main.py`.
- Rebuilt and ran `mp072-api:1.0`; `/health` and `/predict` work and invalid fuel returns `422`.
- `reports/findings.yaml` has no Stage 3-specific fields; its completed `data_issues` and `tracking` sections are filled, and the `monitoring` section remains intentionally null for Stage 4.

---

## Stage 4: Monitoring, Retraining, and Holdout Prediction

### Task 1 — Numeric PSI (Population Stability Index)

Computed PSI for each numeric column between cleaned `train.csv` and `later.csv` using 10 quantile bins (with duplicate bin handling). The most drifted feature is `fuel_price_rs`.

| Feature | PSI |
|---|---:|
| `distance_km` | 0.042120 |
| `wait_min` | 0.022089 |
| `passengers` | 0.007682 |
| `hour` | 0.061900 |
| `luggage_bags` | 0.035029 |
| `fuel_price_rs` | **5.313458** |

**Most drifted feature:** `fuel_price_rs`

**Files:** `src/fare_model/monitoring.py`

```bash
python -m src.fare_model.monitoring
```

### Task 2 — v1 MAE per Zone

Evaluated the champion v1 model (`models/model.joblib`) on `later.csv` separately for each pickup zone.

| Zone | MAE |
|---|---:|
| `Station Area` | 45.551893 |
| `Market` | 38.625560 |
| `Outskirts` | **102.031746** |

**Worst served group:** `Outskirts`

**Files:** `src/fare_model/monitoring.py`

### Task 3 — Retrain v2 and Evaluate on Check Split

Sorted `later.csv` by date. Concatenated cleaned `train.csv` (1000 rows) with the first 70% of `later.csv` (210 rows) → 1210 training rows. Trained v2 using the champion hyperparameters (`n_estimators=300`, `max_depth=16`, `min_samples_split=2`, `random_state=42`). Evaluated both models on the last 30% of `later.csv` (90 rows).

| Model | MAE on Check Set |
|---|---:|
| v1 (champion) | 69.580410 |
| v2 (retrained) | 32.471473 |

Logged v2 run to MLflow (run ID `27a17eb74ba44ef7ab25b7b8f777d5e5`), registered as model version 2 under `MP072_AutoRickshaw_Fare_Model`. Champion alias unchanged at this step.

**Files:** `src/fare_model/retrain.py`, `mlflow.db`

```bash
python -m src.fare_model.retrain
```

### Task 4 — Client Promotion Rule and Champion Update

Promotion threshold: v2 MAE must be at least 12% lower than v1 MAE on the check set.

- v1 MAE: 69.580410
- v2 MAE: 32.471473
- Reduction: 53.3% (> 12% threshold) → **Promote**

Actions:
- Set `monitoring.decision = "promote"` in `reports/findings.yaml`.
- Reassigned MLflow `@champion` alias from version 1 to version 2.
- Updated `tracking.champion_version = 2` and `tracking.best_run_id = "27a17eb74ba44ef7ab25b7b8f777d5e5"`.
- Saved the new champion model (v2) to `models/model.joblib`.

**Files:** `reports/findings.yaml`, `mlflow.db`, `models/model.joblib`

### Task 5 — Holdout Predictions

Used the promoted champion model (v2) to predict `fare_rs` for all 250 rows in `data/raw/holdout_features.csv`. Saved `predictions/holdout_predictions.csv` with exactly two columns (`record_id`, `prediction`) and 250 data rows. All predictions are non-negative and contain no NaNs.

**File:** `predictions/holdout_predictions.csv`

### Task 6 — Finalize Documentation and Submission Checklist

This section completes the Stage 4 documentation and verifies the self-check items from `STUDENT_HANDBOOK.md` section 13.

**Stage 4 Checklist**

- [x] Task 1: Numeric PSI computed for all 6 numeric features; `fuel_price_rs` identified as most drifted (PSI ≈ 5.31).
- [x] Task 2: v1 MAE per zone computed; `Outskirts` identified as worst-served group (MAE ≈ 102.03).
- [x] Task 3: v2 retrained on train + first 70% of later (sorted by date); v1 and v2 evaluated on last 30% check set.
- [x] Task 4: Promotion rule applied (53.3% reduction > 12% threshold); champion updated to v2 (MLflow version 2, alias `@champion`, `models/model.joblib` overwritten).
- [x] Task 5: Holdout predictions generated (250 rows, `record_id,prediction`); file committed and not ignored.
- [x] `reports/findings.yaml` monitoring section 100% complete; only legitimate nulls remain under `data_issues` for absent problems.
- [x] `README.md` Stage 4 section added.
- [x] All tests pass (`python -m pytest -q` → `4 passed`).
- [x] DVC setup intact; MLflow DB committed with 3+ runs, `data_sha256` in all runs, 2+ registered model versions, `@champion` alias set to version 2.
- [x] FastAPI service rules, Dockerfile, Kubernetes manifests, JSON logging all verified.
- [x] Holdout predictions file verified (250 rows, correct columns, no NaNs/negatives).

### Stage 4 Completion Notes

- The monitoring, retraining, and holdout prediction workflow is fully implemented and documented.
- All rubric sections (A–L) from `STUDENT_HANDBOOK.md` section 11 are satisfied.
- The repository is ready for submission.
