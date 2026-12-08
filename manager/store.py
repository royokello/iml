"""Job folders under ``<root>/manager/jobs``. Every function takes the manager."""

from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path

from manager import roots
from manager.job import Job, Kind, State

INDEX_NAME = "index"
JOB_NAME = "job.json"


def jobs_dir(manager) -> Path:
    root = roots.server_root(manager)
    if root is None:
        raise RuntimeError("the roots are not set")
    return root / "manager" / "jobs"


def active_dir(manager) -> Path:
    return jobs_dir(manager) / "active"


def completed_dir(manager) -> Path:
    return jobs_dir(manager) / "completed"


def dir_of(manager, job_id: str) -> Path:
    """Return the folder that holds the job record. Prefer a folder with job.json.

    A failed move can leave an active folder behind without job.json. The
    completed copy is authoritative then.
    """
    active = active_dir(manager) / job_id
    if (active / JOB_NAME).is_file():
        return active
    completed = completed_dir(manager) / job_id
    if (completed / JOB_NAME).is_file():
        return completed
    if active.exists():
        return active
    if completed.exists():
        return completed
    return active


def write(manager, job: Job) -> None:
    folder = dir_of(manager, job.id)
    folder.mkdir(parents=True, exist_ok=True)
    with manager.lock:
        data = {"version": 1, **job.to_dict()}
        part = folder / (JOB_NAME + ".part")
        part.write_text(json.dumps(data, indent=2), encoding="utf-8")
        os.replace(part, folder / JOB_NAME)


def read(manager, job_id: str) -> Job | None:
    path = dir_of(manager, job_id) / JOB_NAME
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    return _job_from_dict(data)


def load(manager) -> list[Job]:
    folder = active_dir(manager)
    if not folder.is_dir():
        return []
    result = []
    for child in sorted(folder.iterdir()):
        if not child.is_dir():
            continue
        job = read(manager, child.name)
        if job is not None:
            result.append(job)
    return result


def next_index(manager) -> int:
    path = jobs_dir(manager) / INDEX_NAME
    path.parent.mkdir(parents=True, exist_ok=True)
    with manager.lock:
        try:
            value = int(path.read_text(encoding="utf-8").strip() or "0")
        except (OSError, ValueError):
            value = 0
        value += 1
        path.write_text(str(value), encoding="utf-8")
        return value


def finish(manager, job: Job) -> Path:
    write(manager, job)
    source = active_dir(manager) / job.id
    target = completed_dir(manager) / job.id
    target.parent.mkdir(parents=True, exist_ok=True)
    if source.exists():
        if target.exists():
            shutil.rmtree(source, ignore_errors=True)
        else:
            shutil.move(str(source), str(target))
    return target


KEEP_FILES = (JOB_NAME, "log.txt")


def prune(manager, job_id: str) -> list[str]:
    """Delete a finished job's saved files. Keep the record and the log.

    A stage output is pruned only after the coordinator copies it into the
    next stage folder. The job record and log stay for audit.
    """
    folder = dir_of(manager, job_id)
    if not folder.is_dir():
        return []
    removed = []
    for child in sorted(folder.iterdir()):
        if not child.is_file() or child.name in KEEP_FILES:
            continue
        try:
            child.unlink()
        except OSError:
            continue
        removed.append(child.name)
    return removed


def requeue_running(manager) -> int:
    count = 0
    for job in load(manager):
        if job.state is State.RUNNING:
            job.state = State.QUEUED
            write(manager, job)
            count += 1
    return count


def sweep(manager, days: int = 7, now: float | None = None) -> int:
    folder = completed_dir(manager)
    if not folder.is_dir():
        return 0
    current = time.time() if now is None else now
    cutoff = current - days * 86400
    count = 0
    for child in list(folder.iterdir()):
        if not child.is_dir():
            continue
        try:
            stamp = child.stat().st_mtime
        except OSError:
            continue
        if stamp < cutoff:
            shutil.rmtree(child, ignore_errors=True)
            count += 1
    return count


def _job_from_dict(data: dict) -> Job:
    plan = [{**entry, "step": Kind(entry["step"])} for entry in data.get("plan") or []]
    return Job(
        id=data["id"],
        kind=Kind(data["kind"]),
        spec=data.get("spec") or {},
        priority=int(data.get("priority", 5)),
        index=int(data.get("index", 0)),
        turn=int(data.get("turn", 0)),
        parent=data.get("parent"),
        models=tuple(data.get("models") or ()),
        plan=plan,
        state=State(data.get("state", State.QUEUED.value)),
        estimate=int(data.get("estimate", 0)),
        peak=int(data.get("peak", 0)),
        progress=list(data.get("progress") or [0, 0, ""]),
        error=data.get("error"),
        created_at=float(data.get("created_at", 0.0)),
        started_at=data.get("started_at"),
        finished_at=data.get("finished_at"),
        missing=list(data.get("missing") or []),
        batch=data.get("batch"),
        cancel_requested=bool(data.get("cancel_requested", False)),
    )
