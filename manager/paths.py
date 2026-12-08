"""Resolve job paths under one root."""

from __future__ import annotations

from pathlib import Path


GEN_OUTPUT_DIR = "flux3/output"


class PathError(Exception):
    """A path leaves the root."""


def resolve_under(root: Path, relative: str) -> Path:
    rel = Path(relative.replace("\\", "/"))
    if rel.is_absolute():
        raise PathError(relative)
    candidate = (root / rel).resolve()
    if not candidate.is_relative_to(root.resolve()):
        raise PathError(relative)
    return candidate


def to_relative(root: Path, path: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError as error:
        raise PathError(str(path)) from error


def resolve_output(root: Path, value: str) -> Path:
    """Resolve a gen output.

    A relative path resolves under ``<root>/flux3/output``. An absolute path is
    used as given.
    """
    path = Path(str(value).replace("\\", "/"))
    if path.is_absolute() or path.drive:
        return path.expanduser().resolve()
    return resolve_under(root / GEN_OUTPUT_DIR, value)
