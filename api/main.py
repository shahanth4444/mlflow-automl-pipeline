import os
import uuid
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile

from shared.job_store import JobStore

ROOT_DIR = Path(__file__).resolve().parent.parent
app = FastAPI(title="AutoML API")
job_store = JobStore()
UPLOAD_DIR = Path(os.getenv("UPLOAD_DIR", str(ROOT_DIR / "shared" / "uploads")))
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_BYTES", "52428800"))


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/jobs", status_code=202)
def create_job(
    file: UploadFile = File(...),
    target_column: str = Form(...),
    task_type: str = Form(...),
    time_budget_seconds: int = Form(...),
) -> dict:
    if task_type not in {"classification", "regression"}:
        raise HTTPException(
            status_code=400, detail="task_type must be 'classification' or 'regression'"
        )
    if time_budget_seconds <= 0:
        raise HTTPException(
            status_code=400, detail="time_budget_seconds must be positive"
        )
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Please upload a CSV file")

    contents = file.file.read()
    if len(contents) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="File too large")
    if len(contents) == 0:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")

    job_id = str(uuid.uuid4())
    job_store.create_job(job_id)

    safe_name = "".join(
        c if c.isalnum() or c in (".", "-", "_") else "_"
        for c in Path(file.filename).name
    )
    if not safe_name.lower().endswith(".csv"):
        safe_name = f"{safe_name}.csv"
    upload_path = UPLOAD_DIR / f"{job_id}_{safe_name}"
    upload_path.write_bytes(contents)

    from worker.app.main import run_automl_task

    run_automl_task.delay(
        job_id=job_id,
        dataset_path=str(upload_path),
        target_column=target_column,
        task_type=task_type,
        time_budget_seconds=time_budget_seconds,
    )

    return {"job_id": job_id, "status": "PENDING"}


@app.get("/jobs/{job_id}")
def get_job(job_id: str) -> dict:
    job = job_store.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return {
        "job_id": job["job_id"],
        "status": job["status"],
        "start_time": job.get("start_time"),
        "end_time": job.get("end_time"),
    }


@app.get("/jobs/{job_id}/results")
def get_results(job_id: str) -> dict:
    job = job_store.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    if job.get("status") != "SUCCESS":
        raise HTTPException(status_code=404, detail="Job is not complete")
    result = job.get("result") or {}
    return {
        "job_id": job_id,
        "best_model_name": result.get("best_model_name", ""),
        "best_model_score": result.get("best_model_score", 0.0),
        "evaluation_metric": result.get("evaluation_metric", ""),
        "mlflow_run_id": result.get("mlflow_run_id", ""),
    }
