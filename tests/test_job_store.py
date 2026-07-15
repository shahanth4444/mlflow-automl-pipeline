import multiprocessing as mp
from pathlib import Path


def _worker(tmp_dir: str, job_id: str, queue: mp.Queue) -> None:
    from shared.job_store import JobStore

    store = JobStore(base_dir=tmp_dir)
    store.create_job(job_id)
    store.mark_running(job_id)
    queue.put("ok")


def test_job_store_mark_running_does_not_deadlock(tmp_path: Path) -> None:
    queue: mp.Queue = mp.Queue()
    process = mp.Process(target=_worker, args=(str(tmp_path), "job-123", queue))
    process.start()
    process.join(timeout=5)

    assert process.exitcode == 0, "job store update should complete without deadlocking"
    assert queue.get(timeout=2) == "ok"


def test_job_store_lifecycle(tmp_path: Path) -> None:
    from shared.job_store import JobStore

    store = JobStore(base_dir=str(tmp_path))
    store.create_job("test-1")
    job = store.get_job("test-1")
    assert job["status"] == "PENDING"

    store.mark_running("test-1")
    job = store.get_job("test-1")
    assert job["status"] == "RUNNING"
    assert job["start_time"] is not None

    store.mark_success("test-1", {"best_model_name": "test"})
    job = store.get_job("test-1")
    assert job["status"] == "SUCCESS"
    assert job["end_time"] is not None
    assert job["result"]["best_model_name"] == "test"
