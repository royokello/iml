"""GPU metrics from nvidia-smi and the device counters."""

from __future__ import annotations

import subprocess
from collections import deque

FIELDS = (
    "index",
    "name",
    "memory_used_mb",
    "memory_total_mb",
    "utilization",
    "temperature_c",
    "power_w",
)

SMI_ARGV = [
    "nvidia-smi",
    "--query-gpu=index,name,memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw",
    "--format=csv,noheader,nounits",
]


def run_smi() -> str:
    return subprocess.run(SMI_ARGV, capture_output=True, text=True, check=True).stdout


def parse_smi(text: str) -> dict:
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines:
        raise ValueError("nvidia-smi returned no rows")
    parts = [part.strip() for part in lines[0].split(",")]
    if len(parts) < len(FIELDS):
        raise ValueError(f"expected {len(FIELDS)} fields, got {len(parts)}")
    return {
        "index": int(parts[0]),
        "name": parts[1],
        "memory_used_mb": int(parts[2]),
        "memory_total_mb": int(parts[3]),
        "utilization": int(parts[4]),
        "temperature_c": int(parts[5]),
        "power_w": float(parts[6]),
    }


class RingBuffer:
    def __init__(self, maxlen: int):
        self._values = deque(maxlen=maxlen)

    def append(self, item) -> None:
        self._values.append(item)

    def values(self) -> list:
        return list(self._values)


def sample(device, smi=None) -> dict:
    if smi is None:
        smi = run_smi
    try:
        values = parse_smi(smi())
    except (OSError, subprocess.CalledProcessError, ValueError):
        values = {}
    values["free_bytes"] = device.free_bytes()
    values["peak_bytes"] = device.peak_bytes()
    return values
