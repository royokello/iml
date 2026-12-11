"""Glyph grid to a raster image.

Letters are drawn with a monospace font. Blocks and dots are drawn as
geometry, so they never depend on font glyph coverage. Everything is
drawn at ``SUPERSAMPLE`` times the final size and downscaled with
Lanczos, which antialiases the dot and block edges.
"""

from __future__ import annotations

import os
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from utils.ascii.glyphs import BRAILLE_BASE, BRAILLE_BITS
from utils.ascii.render import Grid

SUPERSAMPLE = 2

WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
TRANSPARENT = (0, 0, 0, 0)

NAMED_COLORS = {
    "white": WHITE,
    "black": BLACK,
}


def parse_bg(value: str) -> tuple[int, int, int] | None:
    """Parse a canvas color. ``None`` means transparent."""
    v = value.strip().lower()
    if v == "transparent":
        return None
    if v in NAMED_COLORS:
        return NAMED_COLORS[v]
    if len(v) == 7 and v.startswith("#"):
        try:
            return (int(v[1:3], 16), int(v[3:5], 16), int(v[5:7], 16))
        except ValueError:
            pass
    raise ValueError(
        f"invalid background color '{value}' (use white, black, #rrggbb, or transparent)"
    )


def ink_for(bg: tuple[int, int, int] | None) -> tuple[int, int, int]:
    """Pick a contrasting ink color for the canvas."""
    if bg is None:
        return WHITE
    luma = 0.299 * bg[0] + 0.587 * bg[1] + 0.114 * bg[2]
    return BLACK if luma > 127 else WHITE


def _font_candidates() -> list[Path]:
    paths = [
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"),
        Path("/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf"),
    ]
    windir = os.environ.get("WINDIR")
    if windir:
        paths.append(Path(windir) / "Fonts" / "consola.ttf")
    return paths


def load_font(size: int, path: Path | None = None) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Load the requested font, or the first monospace font found."""
    if path is not None:
        return ImageFont.truetype(str(path), size)
    for candidate in _font_candidates():
        if candidate.is_file():
            return ImageFont.truetype(str(candidate), size)
    return ImageFont.load_default()


def to_image(
    grid: Grid,
    cell_px: int = 8,
    color: bool = False,
    bg_color: str = "white",
    font_path: Path | None = None,
    supersample: int = SUPERSAMPLE,
) -> Image.Image:
    """Draw a grid to a PIL image."""
    bg = parse_bg(bg_color)
    alpha = bg is None
    s = max(1, int(supersample))
    # Ink follows the canvas: black on light paper, white on dark paper.
    # On light paper the glyph polarity flips so dark image areas get ink
    # instead of bright ones. A per-cell color fill defines the tone by
    # itself, so it keeps the normal polarity.
    ink = ink_for(bg)
    flip = bg is not None and ink == BLACK and not (color and grid.bg is not None)

    cell_w = max(2, int(cell_px)) * s
    cell_h = max(2, int(round(int(cell_px) * grid.cell_aspect))) * s
    font = None
    if grid.style == "letters":
        font = load_font(max(6, int(round(cell_h * 0.8))), font_path)
        cell_w = max(2, int(round(font.getlength("M"))))
        cell_h = max(2, int(round(cell_w * grid.cell_aspect)))

    size = (grid.cols * cell_w, grid.rows * cell_h)
    img = Image.new("RGBA", size, TRANSPARENT if alpha else (*bg, 255))
    draw = ImageDraw.Draw(img)

    def solid(rgb: tuple[int, int, int]) -> tuple:
        return (int(rgb[0]), int(rgb[1]), int(rgb[2]), 255)

    if grid.style == "letters":
        for y in range(grid.rows):
            for x in range(grid.cols):
                x0 = x * cell_w
                y0 = y * cell_h
                if color and grid.bg is not None:
                    draw.rectangle(
                        (x0, y0, x0 + cell_w - 1, y0 + cell_h - 1),
                        fill=solid(grid.bg[y, x]),
                    )
                ch = chr(int(grid.chars[y, x]))
                if ch == " ":
                    continue
                fill = solid(grid.fg[y, x]) if color and grid.fg is not None else solid(ink)
                draw.text((x0, y0), ch, font=font, fill=fill)
    elif grid.style == "blocks":
        half = cell_h // 2
        for y in range(grid.rows):
            for x in range(grid.cols):
                x0 = x * cell_w
                y0 = y * cell_h
                top_box = (x0, y0, x0 + cell_w - 1, y0 + half - 1)
                bottom_box = (x0, y0 + half, x0 + cell_w - 1, y0 + cell_h - 1)
                if color and grid.fg is not None and grid.bg is not None:
                    draw.rectangle(top_box, fill=solid(grid.fg[y, x]))
                    draw.rectangle(bottom_box, fill=solid(grid.bg[y, x]))
                    continue
                ch = chr(int(grid.chars[y, x]))
                top = ch in {"\u2580", "\u2588"}
                bottom = ch in {"\u2584", "\u2588"}
                if flip:
                    top, bottom = not top, not bottom
                fill = solid(grid.fg[y, x]) if color and grid.fg is not None else solid(ink)
                if top:
                    draw.rectangle(top_box, fill=fill)
                if bottom:
                    draw.rectangle(bottom_box, fill=fill)
    else:
        dot_w = max(1, cell_w // 2)
        dot_h = max(1, cell_h // 4)
        for y in range(grid.rows):
            for x in range(grid.cols):
                x0 = x * cell_w
                y0 = y * cell_h
                if color and grid.bg is not None:
                    draw.rectangle(
                        (x0, y0, x0 + cell_w - 1, y0 + cell_h - 1),
                        fill=solid(grid.bg[y, x]),
                    )
                code = int(grid.chars[y, x])
                mask = code - BRAILLE_BASE if code > BRAILLE_BASE else 0
                if flip:
                    mask ^= 0xFF
                if not mask:
                    continue
                fill = solid(grid.fg[y, x]) if color and grid.fg is not None else solid(ink)
                for i in range(2):
                    for j in range(4):
                        if not mask & BRAILLE_BITS[i][j]:
                            continue
                        dx = x0 + i * dot_w
                        dy = y0 + j * dot_h
                        if dot_w >= 4 and dot_h >= 4:
                            draw.ellipse(
                                (dx, dy, dx + dot_w - 1, dy + dot_h - 1), fill=fill
                            )
                        else:
                            draw.rectangle(
                                (dx, dy, dx + dot_w - 1, dy + dot_h - 1), fill=fill
                            )

    if s > 1:
        final = (max(1, round(size[0] / s)), max(1, round(size[1] / s)))
        img = img.resize(final, Image.LANCZOS)
    if not alpha:
        img = img.convert("RGB")
    return img
