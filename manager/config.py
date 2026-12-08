"""The bootstrap config dict."""

from __future__ import annotations

import json
import os
from pathlib import Path

CONFIG_DEFAULTS = {
    "server_root": None,
    "port": 5054,
    "max_active_jobs": 1,
    "max_training_jobs": 1,
    "max_te_jobs": 1,
    "max_vae_jobs": 1,
    "max_denoise_jobs": 1,
    "cache": [],
    "max_temp": None,
    "temp_poll": 4.0,
}

LIMIT_KEYS = (
    "max_active_jobs",
    "max_training_jobs",
    "max_te_jobs",
    "max_vae_jobs",
    "max_denoise_jobs",
)

# The thermal guard. It is not a limit: `max_temp` of None or 0 turns it off
# rather than removing a cap.
THERMAL_KEYS = ("max_temp", "temp_poll")


def build_governor(config: dict):
    """Return the denoise cooldown guard for a config, or None when it is off.

    Args:
        config: The settings dict. `max_temp` is the limit in Celsius and
            `temp_poll` is the seconds between temperature reads.

    Returns:
        A `ThermalGovernor`, or None when `max_temp` is unset or 0.
    """
    limit = config.get("max_temp")
    if not limit:
        return None
    from utils.thermal import ThermalGovernor

    return ThermalGovernor(limit_c=int(limit), poll_s=float(config.get("temp_poll") or 4.0))


def load_config(path: Path | str | None = None) -> dict:
    config = dict(CONFIG_DEFAULTS)
    if path is None:
        return config
    path = Path(path)
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
        config.update({key: value for key, value in data.items() if key in CONFIG_DEFAULTS})
    return config


def save_config(config: dict, path: Path | str | None) -> None:
    if path is None:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(config, indent=2), encoding="utf-8")
    os.replace(tmp, path)
