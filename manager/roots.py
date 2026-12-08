"""The server root and its setup step. Every function takes the manager."""

from __future__ import annotations

from pathlib import Path

from manager.config import save_config


def server_root(manager) -> Path | None:
    value = manager.config.get("server_root")
    return Path(value) if value else None


def is_set_up(manager) -> bool:
    return server_root(manager) is not None


def setup(manager, server: Path | str) -> None:
    server_path = Path(_clean(server)).expanduser().resolve()
    server_path.mkdir(parents=True, exist_ok=True)
    (server_path / ".manager").mkdir(parents=True, exist_ok=True)
    with manager.lock:
        manager.config["server_root"] = str(server_path)
    save_config(manager.config, manager.config_path)


def _clean(value: Path | str) -> str:
    text = str(value).strip()
    while len(text) >= 2 and text[0] == text[-1] and text[0] in "\"'":
        text = text[1:-1].strip()
    return text
