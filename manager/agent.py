"""The local sync agent. It reads the local root from its own command line."""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import time
from pathlib import Path

from manager.paths import resolve_under


class Agent:
    def __init__(
        self,
        api_url: str,
        http,
        local_root,
        rsync=subprocess.run,
        sleep=time.sleep,
        ssh_host: str = "localhost",
    ):
        self.api_url = api_url.rstrip("/")
        self.http = http
        self.local_root = Path(local_root)
        self.rsync = rsync
        self.sleep = sleep
        self.ssh_host = ssh_host

    def run_once(self) -> int:
        requests = self.http.get(f"{self.api_url}/api/artifacts/requests").json()
        handled = 0
        for request in requests:
            relative = request["relative"]
            source = request.get("source") or relative
            if Path(source).is_absolute() or Path(source).drive:
                self.place(source, relative)
            argv = self.rsync_argv(
                self.local_root, relative, str(request["staging"]), self.ssh_host
            )
            self.rsync(argv, check=True)
            files = self.manifest_for(self.local_root, relative)
            self.http.post(
                f"{self.api_url}/api/artifacts/requests/{request['id']}", json={"files": files}
            )
            handled += 1
        return handled

    def place(self, source, destination: str) -> None:
        """Copy an absolute local file or folder to its relative staging path."""
        source_path = Path(source).expanduser()
        target = resolve_under(self.local_root, destination)
        if target.exists():
            return
        target.parent.mkdir(parents=True, exist_ok=True)
        if source_path.is_dir():
            shutil.copytree(source_path, target, dirs_exist_ok=True)
            return
        try:
            os.link(source_path, target)
        except OSError:
            shutil.copy2(source_path, target)

    def run_forever(self, poll_s: float = 2.0) -> None:
        while True:
            try:
                self.run_once()
            except Exception as error:  # keep polling after a transient failure
                print(f"agent: {error}")
            self.sleep(poll_s)

    def rsync_argv(
        self,
        local_root: Path,
        relative: str,
        staging: str,
        ssh_host: str,
    ) -> list[str]:
        source = resolve_under(Path(local_root), relative)
        if not source.exists():
            raise FileNotFoundError(f"{relative} is not under {local_root}")
        staging = str(staging).replace("\\", "/").rstrip("/")
        return [
            "rsync",
            "-a",
            "--partial",
            "--info=progress2",
            "--relative",
            f"{Path(local_root)}/./{relative}",
            f"{ssh_host}:{staging}/",
        ]

    def manifest_for(self, root: Path, relative: str) -> list[dict]:
        path = resolve_under(Path(root), relative)
        if path.is_dir():
            prefix = relative.replace("\\", "/").rstrip("/")
            return [
                {
                    "path": f"{prefix}/{child.relative_to(path).as_posix()}",
                    "size": child.stat().st_size,
                    "sha256": _sha256(child),
                }
                for child in sorted(path.rglob("*"))
                if child.is_file()
            ]
        return [{"path": relative, "size": path.stat().st_size, "sha256": _sha256(path)}]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
