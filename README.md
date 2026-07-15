# AutoML Platform

A containerized Automated Machine Learning platform built with FastAPI, Celery, Redis, and MLflow. Upload a CSV dataset, and the system automatically handles feature engineering, model selection, hyperparameter evaluation, experiment tracking, and deployment packaging.

## Architecture

```
┌──────────────┐     ┌──────────────┐     ┌──────────────┐
│   API (8000) │────>│  Redis (6379)│<────│    Worker    │
│   FastAPI    │     │  Broker      │     │  Celery      │
└──────────────┘     └──────────────┘     └──────┬───────┘
                                                  │
                     ┌──────────────┐             │
                     │ MLflow (5000)│<────────────┘
                     │ Tracking     │
                     └──────────────┘
```

- **api**: FastAPI service exposing job submission, status, and results endpoints.
- **worker**: Celery worker that runs the AutoML pipeline (preprocessing, model training, evaluation, SHAP analysis).
- **redis**: Message broker for Celery task queue.
- **mlflow**: MLflow Tracking Server for experiment logging and model registry.

## Prerequisites

- Docker and Docker Compose installed.

## Quick Start

1. Copy environment variables:
   ```bash
   cp .env.example .env
   ```

2. Start all services:
   ```bash
   docker compose up --build
   ```

3. The API will be available at `http://localhost:8000` and MLflow UI at `http://localhost:5000`.

## Environment Variables

| Variable | Description | Default |
|---|---|---|
| `CELERY_BROKER_URL` | Redis URL for Celery broker | `redis://redis:6379/0` |
| `MLFLOW_TRACKING_URI` | MLflow server URI | `http://mlflow:5000` |
| `API_PORT` | Port for the API service | `8000` |
| `JOB_STORE_DIR` | Directory for job metadata files | `/app/shared/jobs` |
| `OUTPUT_ROOT` | Root directory for job output artifacts | `/app/output` |
| `UPLOAD_DIR` | Directory for uploaded CSV files | `/app/shared/uploads` |
| `MAX_UPLOAD_BYTES` | Maximum upload file size in bytes | `52428800` |

## API Endpoints

### POST /jobs
Submit a new AutoML job.

**Request** (multipart/form-data):
- `file`: CSV dataset file
- `target_column`: Name of the target variable
- `task_type`: `classification` or `regression`
- `time_budget_seconds`: Maximum time for AutoML search

**Response** (202 Accepted):
```json
{
  "job_id": "uuid-string",
  "status": "PENDING"
}
```

### GET /jobs/{job_id}
Check job status.

**Response** (200 OK):
```json
{
  "job_id": "uuid-string",
  "status": "PENDING | RUNNING | SUCCESS | FAILED",
  "start_time": "ISO 8601 or null",
  "end_time": "ISO 8601 or null"
}
```

### GET /jobs/{job_id}/results
Get results of a completed job.

**Response** (200 OK):
```json
{
  "job_id": "uuid-string",
  "best_model_name": "RandomForestClassifier",
  "best_model_score": 0.95,
  "evaluation_metric": "f1_macro",
  "mlflow_run_id": "run-id-string"
}
```

## Example Usage

```bash
curl -X POST http://localhost:8000/jobs \
  -F "file=@sample.csv" \
  -F "target_column=label" \
  -F "task_type=classification" \
  -F "time_budget_seconds=60"
```

Or use the provided script:
```bash
python submit_job.py
```

## Output Artifacts

For each completed job, the following artifacts are generated in `output/{job_id}/`:

| File | Description |
|---|---|
| `data_profile.html` | Statistical summary, distributions, and correlations |
| `leaderboard.csv` | Ranked list of all evaluated model pipelines |
| `best_model.pkl` | Serialized best sklearn Pipeline |
| `feature_importance.png` | Bar chart of top feature importances |
| `shap_summary.png` | SHAP beeswarm summary plot |
| `summary_report.html` | Comprehensive HTML report with all findings |
| `deployment/` | Self-contained deployment package |

## Deployment Package

The `deployment/` directory contains everything needed to serve the best model:

- `model.pkl` — Serialized model pipeline
- `main.py` — FastAPI app with `/predict` endpoint
- `requirements.txt` — Python dependencies
- `Dockerfile` — Container build instructions

## Models Evaluated

The pipeline evaluates multiple model families including:
- Linear models (LogisticRegression / LinearRegression / Ridge)
- Tree-based models (DecisionTree, RandomForest, GradientBoosting)
- Support Vector Machines (SVC / SVR)
- Ensemble methods (VotingClassifier / VotingRegressor)
