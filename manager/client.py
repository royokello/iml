"""The local client: SSH tunnel, one-off rsync moves, and the agent."""

from __future__ import annotations

import json
import json as json_module
import subprocess
import threading
import urllib.request
from pathlib import Path
from types import SimpleNamespace

from manager.paths import PathError

DEFAULT_CONFIG = {"host": "localhost", "port": 5054, "local_root": None}


def load_client_config(path: Path | None = None) -> dict:
    config = dict(DEFAULT_CONFIG)
    if path is None:
        return config
    path = Path(path)
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.split("#", 1)[0].strip()
            if not line or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            if key in config:
                config[key] = value.strip().strip('"').strip("'")
    config["port"] = int(config["port"])
    return config


def tunnel_argv(ssh_host: str, port: int) -> list[str]:
    return ["ssh", "-N", "-L", f"{port}:127.0.0.1:{port}", ssh_host]


def push_argv(local: Path, remote_root: str, relative: str, ssh_host: str) -> list[str]:
    relative = relative.replace("\\", "/").strip("/")
    if Path(relative).is_absolute() or ".." in Path(relative).parts:
        raise PathError(relative)
    destination = f"{ssh_host}:{remote_root.rstrip('/')}/{relative}"
    return ["rsync", "-a", "--partial", str(local), destination]


def pull_argv(remote_root: str, remote: str, local: Path, ssh_host: str) -> list[str]:
    source = f"{ssh_host}:{remote_root.rstrip('/')}/{remote.strip('/')}"
    return ["rsync", "-a", "--partial", source, str(local)]


def run(argv, runner=subprocess.run):
    return runner(argv, check=True)


def watch(
    host: str,
    port: int = 5054,
    local_root=None,
    runner=subprocess.run,
    agent_factory=None,
    out=print,
):
    if local_root is None:
        raise ValueError("a local root is required")
    if agent_factory is None:
        agent_factory = build_agent
    tunnel = threading.Thread(target=runner, args=(tunnel_argv(host, port),), daemon=True)
    agent = agent_factory(host, port, local_root)
    agent_thread = threading.Thread(target=agent.run_forever, daemon=True)
    tunnel.start()
    agent_thread.start()
    out(f"http://127.0.0.1:{port}")
    return tunnel, agent_thread


def get_json(host: str, port: int, path: str) -> dict:
    url = f"http://127.0.0.1:{port}{path}"
    with urllib.request.urlopen(url) as response:
        return json.loads(response.read())


def stream_log(host: str, port: int, job_id: str) -> None:
    url = f"http://127.0.0.1:{port}/api/jobs/{job_id}/log"
    with urllib.request.urlopen(url) as response:
        for raw in response:
            line = raw.decode("utf-8").strip()
            if line.startswith("data: "):
                print(json.loads(line[6:]))


def post_json(host: str, port: int, path: str, body: dict) -> dict:
    url = f"http://127.0.0.1:{port}{path}"
    request = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request) as response:
        return json.loads(response.read())


def build_agent(host: str, port: int, local_root):
    from manager.agent import Agent

    return Agent(f"http://127.0.0.1:{port}", _UrllibHttp(), local_root, ssh_host=host)


class _UrllibHttp:
    def get(self, url: str):
        with urllib.request.urlopen(url) as response:
            return _response(response.read())

    def post(self, url: str, json=None):
        request = urllib.request.Request(
            url,
            data=json_module.dumps(json or {}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request) as response:
            return _response(response.read())


def _response(data: bytes):
    return SimpleNamespace(json=lambda: json_module.loads(data))
