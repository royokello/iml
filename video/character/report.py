from __future__ import annotations

import csv
from pathlib import Path
from typing import Sequence

from PIL import Image, ImageDraw, ImageOps

SCORE_COLUMNS: tuple[str, ...] = (
    "frame",
    "second",
    "character",
    "score",
    "margin",
    "box",
    "file",
)
PREVIEW_EXTS: frozenset[str] = frozenset(
    {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
)

__all__ = [
    "SCORE_COLUMNS",
    "write_preview",
    "write_scores",
]


def write_scores(path: Path, rows: Sequence[dict[str, object]]) -> None:
    """Write one CSV row per assignment, with the fixed header.

    Args:
        path: Destination CSV. Parent folders are created.
        rows: Dicts keyed by `SCORE_COLUMNS`. A missing key writes an empty
            string. `box` arrives preformatted as `x0,y0,x1,y1`.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=SCORE_COLUMNS, extrasaction="ignore"
        )
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row.get(column, "") for column in SCORE_COLUMNS})


def write_preview(
    character_dir: Path,
    output_path: Path,
    limit: int,
    columns: int = 5,
    cell: int = 192,
) -> int:
    """Write a contact sheet of the first frames in a character folder.

    Args:
        character_dir: Folder of full frames for one character.
        output_path: Destination JPEG.
        limit: Maximum number of frames to include.
        columns: Thumbnails per row.
        cell: Thumbnail side in pixels.

    Returns:
        The number of frames used. Zero when the folder has no image or the
        limits are not positive; in that case no file is written.
    """
    if limit <= 0 or columns <= 0 or cell <= 0:
        return 0
    files = sorted(
        (
            path
            for path in character_dir.iterdir()
            if path.is_file() and path.suffix.lower() in PREVIEW_EXTS
        ),
        key=lambda path: path.name,
    )[:limit]
    if not files:
        return 0

    rows = (len(files) + columns - 1) // columns
    sheet = Image.new("RGB", (columns * cell, rows * cell), (24, 24, 24))
    draw = ImageDraw.Draw(sheet)
    for index, path in enumerate(files):
        with Image.open(path) as image:
            thumb = ImageOps.fit(
                image.convert("RGB"), (cell, cell), Image.Resampling.LANCZOS
            )
        left = (index % columns) * cell
        top = (index // columns) * cell
        sheet.paste(thumb, (left, top))
        draw.text((left + 4, top + 4), path.stem, fill=(255, 255, 255))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output_path, format="JPEG", quality=90)
    return len(files)
