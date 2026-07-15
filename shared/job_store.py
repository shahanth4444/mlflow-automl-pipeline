import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional


class JobStore:
    def __init__(self, base_dir: str | None = None):
        default_base_dir = Path(__file__).resolve().parent / "jobs"
        self.base_dir = Path(base_dir or os.getenv("JOB_STORE_DIR", str(default_base_dir)))
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def _job_path(self, job_id: str) -> Path:
        safe_id = "".join(c if c.isalnum() or c == "-" else "_" for c in job_id)
        return self.base_dir / f"{safe_id}.json"

    def create_job(self, job_id: str) -> Dict[str, Any]:
        payload = {
            "job_id": job_id,
            "status": "PENDING",
            "start_time": None,
            "end_time": None,
            "result": None,
            "error": None,
        }
        self._write(job_id, payload)
        return payload

    def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        path = self._job_path(job_id)
        if not path.exists():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return None

    def _write(self, job_id: str, payload: Dict[str, Any]) -> None:
        tmp_path = self._job_path(job_id).with_suffix(".tmp")
        tmp_path.write_text(json.dumps(payload), encoding="utf-8")
        tmp_path.replace(self._job_path(job_id))

    def update_job(self, job_id: str, **updates: Any) -> Dict[str, Any]:
        payload = self.get_job(job_id) or {}
        payload.update(updates)
        payload.setdefault("job_id", job_id)
        self._write(job_id, payload)
        return payload

    def mark_running(self, job_id: str) -> Dict[str, Any]:
        return self.update_job(job_id, status="RUNNING", start_time=datetime.now(timezone.utc).isoformat())

    def mark_success(self, job_id: str, result: Dict[str, Any]) -> Dict[str, Any]:
        return self.update_job(job_id, status="SUCCESS", end_time=datetime.now(timezone.utc).isoformat(), result=result)

    def mark_failed(self, job_id: str, error: str) -> Dict[str, Any]:
        return self.update_job(job_id, status="FAILED", end_time=datetime.now(timezone.utc).isoformat(), error=error)
