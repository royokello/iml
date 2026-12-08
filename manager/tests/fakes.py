"""Test doubles and a shared manager test case."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from manager import store
from manager.config import CONFIG_DEFAULTS
from manager.job import Job, Kind
from manager.manager import Manager

GIB = 1024**3

__all__ = ["FakeDevice", "ManagerTestCase"]


class FakeDevice:
    def __init__(self, free: int = 8 * GIB):
        self.free = free
        self.peak = 0
        self.allocated = 0
        self.calls: list[str] = []
        self._next_error: Exception | None = None

    def _check(self, name: str) -> None:
        self.calls.append(name)
        if self._next_error is not None:
            error, self._next_error = self._next_error, None
            raise error

    def fail_next(self, error: Exception) -> None:
        self._next_error = error

    def free_bytes(self) -> int:
        self._check("free_bytes")
        return self.free

    def peak_bytes(self) -> int:
        self._check("peak_bytes")
        return self.peak

    def allocated_bytes(self) -> int:
        self._check("allocated_bytes")
        return self.allocated

    def reset_peak(self) -> None:
        self._check("reset_peak")
        self.peak = 0

    def empty_cache(self) -> None:
        self._check("empty_cache")


class ManagerTestCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.base = Path(self._tmp.name)
        self.home = self.base / "home"
        self.config = self.base / "settings.json"
        self.root = self.base / "root"
        self.root.mkdir()

    def make(self, free: float = 12, cache_size: int = 256, **overrides):
        device = FakeDevice(int(free * GIB))
        config = dict(CONFIG_DEFAULTS)
        config["server_root"] = str(self.root)
        config.update(overrides)
        manager = Manager(config, device, config_path=self.config, cache_size=cache_size)
        self.manager = manager
        return manager, device

    def stage(self, kind: Kind, spec: dict, job_id: str = "stage1") -> Job:
        job = Job(id=job_id, kind=kind, spec=spec, parent="chain")
        store.write(self.manager, job)
        return job

    def gen(self, output: str = "outputs/a.png", **fields) -> dict:
        return {"prompt": "a cat", "output": output, **fields}
