"""The job record."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum


class Kind(str, Enum):
    GEN = "gen"
    TRAIN = "train"
    TE = "te"
    VAE_ENCODE = "vae_encode"
    DENOISE = "denoise"
    VAE_DECODE = "vae_decode"

    def __str__(self) -> str:
        return self.value


STAGES = (Kind.TE, Kind.VAE_ENCODE, Kind.DENOISE, Kind.VAE_DECODE)


class State(str, Enum):
    QUEUED = "queued"
    WAITING = "waiting"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"
    CANCELLED = "cancelled"

    def __str__(self) -> str:
        return self.value


@dataclass
class Job:
    id: str
    kind: Kind
    spec: dict
    priority: int = 5
    index: int = 0
    turn: int = 0
    parent: str | None = None
    models: tuple = ()
    plan: list = field(default_factory=list)
    state: State = State.QUEUED
    estimate: int = 0
    peak: int = 0
    progress: list = field(default_factory=lambda: [0, 0, ""])
    error: str | None = None
    created_at: float = 0.0
    started_at: float | None = None
    finished_at: float | None = None
    missing: list = field(default_factory=list)
    batch: str | None = None
    cancel_requested: bool = False

    def to_dict(self) -> dict:
        data = asdict(self)
        data["kind"] = self.kind.value
        data["state"] = self.state.value
        data["models"] = list(self.models)
        data["plan"] = [{**entry, "step": Kind(entry["step"]).value} for entry in self.plan]
        return data
