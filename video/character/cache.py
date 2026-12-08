from __future__ import annotations

from pathlib import Path

import numpy as np
from safetensors import safe_open
from safetensors.numpy import load_file, save_file

__all__ = [
    "load_reference_cache",
    "reference_signature",
    "save_reference_cache",
]


def reference_signature(path: Path) -> str:
    """Return the cache key of a reference: its path, size, and mtime."""
    stat = path.stat()
    return f"{path}:{stat.st_size}:{stat.st_mtime_ns}"


def save_reference_cache(
    path: Path,
    encoder_id: str,
    size: int,
    signatures: dict[str, str],
    entries: dict[str, np.ndarray],
) -> None:
    """Write reference patch arrays and their identity metadata.

    Args:
        path: Destination safetensors file. Parent folders are created.
        encoder_id: The encoder that produced the arrays.
        size: The reference long side in pixels.
        signatures: One signature per reference name.
        entries: One patch array per reference name.
    """
    metadata = {"encoder": encoder_id, "size": str(size)}
    for name, signature in signatures.items():
        metadata[f"sig.{name}"] = signature
    path.parent.mkdir(parents=True, exist_ok=True)
    save_file(entries, str(path), metadata=metadata)


def load_reference_cache(
    path: Path,
    encoder_id: str,
    size: int,
    signatures: dict[str, str],
) -> dict[str, np.ndarray] | None:
    """Return cached reference arrays, or `None` when the cache is stale.

    Args:
        path: The cache file.
        encoder_id: The encoder expected to have produced the arrays.
        size: The reference long side in pixels.
        signatures: One expected signature per reference name.

    Returns:
        The arrays keyed by reference name, or `None` when the file is
        missing, or the encoder, size, or any signature differs.
    """
    if not path.is_file():
        return None
    with safe_open(str(path), framework="numpy") as handle:
        metadata = handle.metadata() or {}
    if metadata.get("encoder") != encoder_id:
        return None
    if metadata.get("size") != str(size):
        return None
    for name, signature in signatures.items():
        if metadata.get(f"sig.{name}") != signature:
            return None
    arrays = load_file(str(path))
    if not all(name in arrays for name in signatures):
        return None
    return {name: arrays[name] for name in signatures}
