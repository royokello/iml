"""Default dataset scripts: today's `<images>/<name>.<ext>` layout.

The target is the source image. The refs are the images in the folder beside
the target, named `<stem>/`. A zip member has no refs.
"""

from __future__ import annotations

from pathlib import Path

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp"}


def create_target(source, image):
    """Return the source as the target."""
    return image


def create_refs(source, image):
    """Return the images in the folder beside the target, or an empty list."""
    if source.kind == "zip":
        return []
    folder = Path(source.ref).with_suffix("")
    if not folder.is_dir():
        return []
    return [path for path in sorted(folder.iterdir(), key=lambda item: item.name) if path.suffix.lower() in IMAGE_SUFFIXES]
