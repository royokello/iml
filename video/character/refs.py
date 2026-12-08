from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from PIL import Image

from video.character.image import flatten_alpha, resize_long_side

IMAGE_EXTS: frozenset[str] = frozenset(
    {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
)
_UNSAFE_CHARS = re.compile(r"[^a-z0-9_-]+")

__all__ = [
    "IMAGE_EXTS",
    "ReferenceError",
    "ReferenceGroup",
    "load_reference_image",
    "parse_reference_list",
    "parse_references",
    "safe_name",
]


@dataclass(frozen=True)
class ReferenceGroup:
    """One character and the reference crops that show it."""

    name: str
    paths: tuple[Path, ...]


class ReferenceError(ValueError):
    """A reference argument is unusable."""


def safe_name(stem: str) -> str:
    """Return a lowercase folder-safe name for a character name.

    Args:
        stem: The raw name or file stem.

    Returns:
        A name of `[a-z0-9_-]` characters, with no leading or trailing `_`.
    """
    return _UNSAFE_CHARS.sub("_", stem.lower()).strip("_")


def _strip_quotes(value: str) -> str:
    text = value.strip()
    while text and text[0] in "\"'":
        text = text[1:].strip()
    while text and text[-1] in "\"'":
        text = text[:-1].strip()
    return text


def _image_path(raw: str) -> Path:
    path = Path(raw).expanduser()
    if not path.is_file():
        raise ReferenceError(f"reference image not found: {path}")
    if path.suffix.lower() not in IMAGE_EXTS:
        raise ReferenceError(f"reference is not an image: {path}")
    return path


def parse_reference_list(value: str) -> list[Path]:
    """Parse one comma-separated `--refs` value into image paths.

    Args:
        value: Paths separated by commas, each optionally wrapped in single or
            double quotes, for example `'"a.jpg", "b.jpg"'`.

    Returns:
        The validated image paths, in the order given.

    Raises:
        ReferenceError: If the value holds no path, or a path is missing or is
            not an image.
    """
    paths: list[Path] = []
    for part in value.split(","):
        raw = _strip_quotes(part)
        if not raw:
            continue
        paths.append(_image_path(raw))
    if not paths:
        raise ReferenceError("empty --refs value")
    return paths


def parse_references(entries: Sequence[str]) -> list[ReferenceGroup]:
    """Parse repeatable `--ref` values into one group per character.

    Args:
        entries: Values of the form `name=path` or a bare `path`. A bare path
            takes its character name from the file stem. Repeating a name adds
            another reference crop to that character.

    Returns:
        Groups sorted by character name. Each group keeps its paths in the
        order they were given.

    Raises:
        ReferenceError: If no entry is given, a path is missing, a suffix is
            not an image, or a name is empty after sanitizing.
    """
    if not entries:
        raise ReferenceError("at least one --ref NAME=PATH is required")

    grouped: dict[str, list[Path]] = {}
    for entry in entries:
        raw = entry.strip()
        if not raw:
            raise ReferenceError("empty --ref value")
        if "=" in raw:
            name_part, path_part = raw.split("=", 1)
            name = safe_name(name_part.strip())
            path = _image_path(path_part.strip())
        else:
            path = _image_path(raw)
            name = safe_name(path.stem)
        if not name:
            raise ReferenceError(f"reference name is empty after sanitizing: {raw}")
        grouped.setdefault(name, []).append(path)

    return [
        ReferenceGroup(name=name, paths=tuple(grouped[name]))
        for name in sorted(grouped)
    ]


def load_reference_image(path: Path, long_side: int) -> Image.Image:
    """Load one reference crop as RGB, resized for the patch grid.

    Args:
        path: The reference image.
        long_side: Target length of the long side in pixels.

    Returns:
        The RGB image, ready for the encoder.
    """
    with Image.open(path) as image:
        return resize_long_side(flatten_alpha(image), long_side)
