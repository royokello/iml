"""Per-job log files, routed by thread. Every function takes the manager."""

from __future__ import annotations

import threading
from pathlib import Path

from manager import store


def log_path(manager, job_id: str) -> Path:
    return store.dir_of(manager, job_id) / "log.txt"


def register(manager, job_id: str):
    path = log_path(manager, job_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open("a", encoding="utf-8")
    manager.log_handles[threading.get_ident()] = handle
    return handle


def unregister(manager) -> None:
    handle = manager.log_handles.pop(threading.get_ident(), None)
    if handle is not None:
        handle.close()


def handle(manager):
    return manager.log_handles.get(threading.get_ident())


def write(manager, text: str) -> None:
    current = handle(manager)
    if current is None:
        return
    current.write(text)
    current.flush()


def tail(manager, job_id: str, n: int = 100) -> list[str]:
    try:
        path = log_path(manager, job_id)
    except RuntimeError:
        return []
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    return lines[-n:]


class TaggedStdout:
    def __init__(self, fallback, manager):
        self.fallback = fallback
        self.manager = manager

    def write(self, text: str) -> int:
        current = handle(self.manager)
        if current is None:
            return self.fallback.write(text)
        current.write(text)
        current.flush()
        return len(text)

    def flush(self) -> None:
        current = handle(self.manager)
        if current is None:
            self.fallback.flush()
        else:
            current.flush()

    def isatty(self) -> bool:
        return False
