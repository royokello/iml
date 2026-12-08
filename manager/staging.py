"""Staging of missing inputs. Every function takes the manager."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path

from manager import roots, specs, store
from manager.job import Job, State
from manager.paths import PathError, resolve_under


class StagingError(Exception):
    """A staged file is missing, wrong, or tries to leave the root."""


def staging_path(manager, request_id: str) -> Path:
    root = roots.server_root(manager)
    if root is None:
        raise StagingError("the roots are not set")
    return root / ".manager" / "staging" / request_id


def resolve(manager, relative: str) -> Path:
    root = roots.server_root(manager)
    if root is None:
        raise StagingError("the roots are not set")
    return _resolve(root, relative)


def is_present(manager, relative: str) -> bool:
    return resolve(manager, relative).exists()


def missing(manager, relatives) -> list[str]:
    return [relative for relative in relatives if not is_present(manager, relative)]


def request(manager, relative: str) -> dict:
    root = roots.server_root(manager)
    if root is None:
        raise StagingError("the roots are not set")
    _resolve(root, relative)
    entry = {
        "id": manager.new_id(),
        "relative": relative,
        "source": manager.imports.get(relative, relative),
        "state": "pending",
        "done_bytes": 0,
        "total_bytes": 0,
    }
    staged = staging_path(manager, entry["id"])
    entry["staging"] = str(staged)
    (staged / Path(relative.replace("\\", "/")).parent).mkdir(parents=True, exist_ok=True)
    with manager.lock:
        manager.requests[entry["id"]] = entry
    return entry


def place(source: Path, destination: Path) -> None:
    """Hardlink a file into a job folder, or copy it when a link is not possible."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def request_for(manager, relative: str, source: str, persist: bool = True) -> dict:
    """Request a file at ``relative`` and tell the agent where it comes from."""
    with manager.lock:
        manager.imports[relative] = str(source)
    if persist:
        save_imports(manager)
    return request(manager, relative)


def import_input(manager, source: str) -> str:
    """Return a root-relative path. An absolute input outside the root is imported."""
    root = roots.server_root(manager)
    if root is None:
        raise StagingError("the roots are not set")
    text = str(source).replace("\\", "/")
    path = Path(text).expanduser()
    if not (path.is_absolute() or path.drive):
        _resolve(root, text)
        return text
    resolved = path.resolve()
    try:
        return resolved.relative_to(root.resolve()).as_posix()
    except ValueError:
        pass
    digest = hashlib.sha1(text.encode("utf-8")).hexdigest()[:8]
    relative = f".manager/imports/{digest}-{resolved.name}"
    with manager.lock:
        manager.imports[relative] = str(resolved)
    save_imports(manager)
    target = root / relative
    if not target.exists() and resolved.is_file():
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(resolved, target)
        except OSError:
            try:
                shutil.copy2(resolved, target)
            except OSError:
                pass  # the agent places it from its own copy
    return relative


def pending(manager) -> list[dict]:
    with manager.lock:
        return [entry for entry in manager.requests.values() if entry["state"] == "pending"]


def progress(manager, request_id: str, done: int, total: int) -> None:
    with manager.lock:
        entry = manager.requests.get(request_id)
    if entry is None:
        raise StagingError(f"unknown artifact request {request_id!r}")
    entry["done_bytes"] = int(done)
    entry["total_bytes"] = int(total)


def complete(manager, request_id: str, files: list[dict]) -> None:
    with manager.lock:
        entry = manager.requests.get(request_id)
    if entry is None:
        raise StagingError(f"unknown artifact request {request_id!r}")
    staged_root = staging_path(manager, request_id)
    try:
        moves = []
        for item in files:
            relative = str(item["path"])
            staged = _resolve(staged_root, relative)
            destination = _resolve(roots.server_root(manager), relative)
            if not staged.is_file():
                raise StagingError(f"staged file is missing: {relative}")
            size = staged.stat().st_size
            if size != int(item["size"]):
                raise StagingError(f"size mismatch for {relative}: {size} != {int(item['size'])}")
            if _sha256(staged) != item["sha256"]:
                raise StagingError(f"sha256 mismatch for {relative}")
            moves.append((staged, destination, size))
        for staged, destination, size in moves:
            destination.parent.mkdir(parents=True, exist_ok=True)
            os.replace(staged, destination)
            entry["done_bytes"] += size
            entry["total_bytes"] = max(entry["total_bytes"], entry["done_bytes"])
    except (StagingError, KeyError, TypeError) as error:
        entry["state"] = "pending"
        entry["error"] = str(error)
        if isinstance(error, StagingError):
            raise
        raise StagingError(str(error)) from error
    entry["state"] = "done"
    entry.pop("error", None)
    shutil.rmtree(staged_root, ignore_errors=True)


def stage(manager, job: Job) -> list[str]:
    relatives = specs.inputs_of(job.kind, job.spec)
    absent = missing(manager, relatives)
    job.missing = absent
    if not absent:
        return []
    with manager.lock:
        if job.state is State.QUEUED:
            job.state = State.WAITING
        for relative in absent:
            request(manager, relative)
    return absent


def on_artifact_done(manager, relative: str) -> None:
    with manager.lock:
        ready = []
        for job in manager.jobs:
            if job.state is not State.WAITING:
                continue
            if all(is_present(manager, item) for item in job.missing):
                job.state = State.QUEUED
                ready.append(job)
    for job in ready:
        store.write(manager, job)


def _resolve(base: Path, relative: str) -> Path:
    try:
        return resolve_under(base, relative)
    except PathError as error:
        raise StagingError(f"path leaves the root: {relative}") from error


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def imports_path(manager) -> Path:
    return roots.server_root(manager) / ".manager" / "imports.json"


def save_imports(manager) -> None:
    root = roots.server_root(manager)
    if root is None:
        return
    with manager.lock:
        data = dict(manager.imports)
    path = imports_path(manager)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".tmp")
    part.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(part, path)


def load_imports(manager) -> None:
    path = imports_path(manager)
    if not path.is_file():
        return
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except ValueError:
        return
    with manager.lock:
        manager.imports.update({str(k): str(v) for k, v in data.items()})


def restore(manager) -> None:
    """Re-register the pending requests of every waiting job after a restart."""
    from manager.job import Kind

    load_imports(manager)
    pending_relatives = {entry["relative"] for entry in pending(manager)}
    for job in list(manager.jobs):
        if job.state is not State.WAITING or not job.missing:
            continue
        if all(is_present(manager, relative) for relative in job.missing):
            job.state = State.QUEUED
            store.write(manager, job)
            continue
        for relative in job.missing:
            if relative in pending_relatives or is_present(manager, relative):
                continue
            source = manager.imports.get(relative) or _ref_source(manager, job, relative)
            if source is None:
                request(manager, relative)
            else:
                request_for(manager, relative, source)


def _ref_source(manager, job, relative: str):
    from manager.job import Kind

    if job.kind is not Kind.VAE_ENCODE or not job.parent:
        return None
    parent = next((item for item in manager.jobs if item.id == job.parent), None)
    if parent is None:
        return None
    images = list(parent.spec.get("images") or ())
    try:
        index = int(relative.rsplit("ref_", 1)[1].split(".")[0])
    except (IndexError, ValueError):
        return None
    return str(images[index]) if index < len(images) else None
