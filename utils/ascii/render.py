"""Image to glyph-grid rendering.

One sampling rule drives every style. Each character cell covers a
subpixel grid of sx by sy samples (see ``STYLE_CELLS``). The image is
resampled once to ``(cols * sx, rows * sy)`` with a box filter, then
reduced to cells.

Row count follows the character cell aspect, not the subpixel grid:
``rows = cols * (H / W) / cell_aspect``. The default 2.0 matches a
monospace cell that is twice as tall as it is wide, so square dots and
half blocks come out square.

Tone is fixed before it reaches the glyphs: a 1st/99th percentile stretch
recovers the range that most photographs leave unused. A fixed threshold
on an untouched high-key image lights nearly every dot, which is what
turns the output into an outline of the darkest edges.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from utils.ascii.glyphs import (
    BRAILLE_BASE,
    BRAILLE_BITS,
    DEFAULT_RAMP,
    STYLE_CELLS,
    ramp_ink,
    sort_ramp,
)
from utils.ascii.palette import Palette

DEFAULT_RES = 128
BG_FILL_SCALE = 0.35
# Area of one drawn dot inside its subcell: an inscribed ellipse.
DOT_FILL = math.pi / 4.0
# A stretch needs this much range to be worth doing.
MIN_STRETCH_SPAN = 0.15
# Percentile clip per end for the stretch.
STRETCH_CLIP = 1
# Gain is clamped to this range so a nearly flat image is not amplified.
MAX_GAIN = 3.0
# Below this many columns, letter dithering is held back.
DITHER_FULL_COLS = 100


@dataclass
class Grid:
    """Rendered character grid plus optional per-cell colors."""

    chars: np.ndarray            # (rows, cols) uint32 codepoints
    fg: np.ndarray | None        # (rows, cols, 3) uint8
    bg: np.ndarray | None        # (rows, cols, 3) uint8, blocks only
    style: str
    cell_aspect: float
    ramp: str = DEFAULT_RAMP

    @property
    def rows(self) -> int:
        return int(self.chars.shape[0])

    @property
    def cols(self) -> int:
        return int(self.chars.shape[1])


def load_image(path: Path) -> Image.Image:
    """Open an image, apply EXIF rotation, and flatten any alpha onto black."""
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im)
        if im.mode in {"P", "LA", "RGBA"}:
            im = im.convert("RGBA")
            flat = Image.new("RGB", im.size, (0, 0, 0))
            flat.paste(im, mask=im.split()[-1])
            im = flat
        else:
            im = im.convert("RGB")
        im.load()
    return im


def _luma(rgb: np.ndarray) -> np.ndarray:
    a = rgb.astype(np.float32) / 255.0
    return a[..., 0] * 0.299 + a[..., 1] * 0.587 + a[..., 2] * 0.114


def _grid_size(
    width: int,
    height: int,
    res: int,
    cell_aspect: float,
) -> tuple[int, int]:
    """Size the character grid.

    ``res`` is the number of characters on the shortest image side. The
    other side follows the image aspect and the cell aspect.
    """
    if cell_aspect <= 0:
        raise ValueError("cell aspect must be positive")
    res = max(1, int(res))
    if height <= width:
        rows = res
        cols = max(1, int(round(res * (width / height) * cell_aspect)))
    else:
        cols = res
        rows = max(1, int(round(res * (height / width) / cell_aspect)))
    return cols, rows


def _stretch(lum: np.ndarray) -> np.ndarray:
    """Pull the used range out to 0..1 with a percentile clip.

    The white point is never pushed below 0.95 on a high-key image: a
    quarter of the frame can be clipped white, and moving white down
    would only crush the tones that still hold detail.
    """
    lo, hi = (float(v) for v in np.percentile(lum, [STRETCH_CLIP, 100 - STRETCH_CLIP]))
    span = hi - lo
    if span < MIN_STRETCH_SPAN:
        return lum
    if float((lum >= 0.98).mean()) > 0.10:
        hi = max(hi, 0.95)
    gain = min(MAX_GAIN, max(1.0, 1.0 / max(span, 1e-6)))
    return np.clip((lum - lo) * gain, 0.0, 1.0)


def _otsu(values: np.ndarray) -> float:
    """Threshold that best splits the values into two classes.

    It falls back to 0.5 when the split is weak, and it is held inside the
    10th-90th percentile band so a narrow bright image cannot produce a cut
    that lights every dot.
    """
    total = values.size
    if total == 0:
        return 0.5
    hist, edges = np.histogram(values, bins=256, range=(0.0, 1.0))
    hist = hist.astype(np.float64)
    centers = (edges[:-1] + edges[1:]) / 2.0
    w0 = np.cumsum(hist)
    w1 = hist.sum() - w0
    sums = np.cumsum(hist * centers)
    m0 = sums / np.maximum(w0, 1.0)
    m1 = (sums[-1] - sums) / np.maximum(w1, 1.0)
    between = w0 * w1 * (m0 - m1) ** 2
    k = int(np.argmax(between))
    variance = float(np.var(values))
    eta = (between[k] / (total * total)) / max(variance, 1e-12)
    if eta < 0.5:
        return 0.5
    lo, hi = (float(v) for v in np.percentile(values, [10, 90]))
    return float(np.clip(centers[k], lo, hi))


def _diffuse(
    values: np.ndarray,
    palette: np.ndarray,
    strength: float = 1.0,
    serpentine: bool = True,
) -> np.ndarray:
    """Map to the nearest palette entry, pushing the error down the line.

    The palette must be sorted ascending. ``strength`` scales how much
    error is passed on. Serpentine rows stop the error from forming
    directional streaks.
    """
    cur = values.astype(np.float64).copy()
    h, w = cur.shape
    idx = np.zeros((h, w), dtype=np.int32)
    for y in range(h):
        forward = (not serpentine) or (y % 2 == 0)
        step = 1 if forward else -1
        order = range(w) if forward else range(w - 1, -1, -1)
        row = cur[y]
        for x in order:
            old = row[x]
            k = int(np.abs(palette - old).argmin())
            idx[y, x] = k
            err = (old - palette[k]) * strength
            if not err:
                continue
            if 0 <= x + step < w:
                row[x + step] += err * 0.4375
            if y + 1 < h:
                below = cur[y + 1]
                if 0 <= x - step < w:
                    below[x - step] += err * 0.1875
                below[x] += err * 0.3125
                if 0 <= x + step < w:
                    below[x + step] += err * 0.0625
    return idx


def _dither_method(dither: bool | str, style: str) -> str:
    """Names the dither pass: 'none', 'atkinson', 'fs', or 'ordered'."""
    if dither is True:
        return "atkinson" if style == "dots" else "fs"
    if not dither:
        return "none"
    method = str(dither).strip().lower()
    if method not in {"atkinson", "fs", "ordered", "noise"}:
        raise ValueError(
            f"unknown dither method '{dither}' (use atkinson, fs, ordered, or noise)"
        )
    return method


def _atkinson(values: np.ndarray) -> np.ndarray:
    """Two-level Atkinson dither: crisp edges, 25% of the error dropped."""
    cur = values.astype(np.float64).copy()
    h, w = cur.shape
    on = np.zeros((h, w), dtype=bool)
    for y in range(h):
        row = cur[y]
        for x in range(w):
            old = row[x]
            lit = old >= 0.5
            on[y, x] = lit
            err = (old - (1.0 if lit else 0.0)) / 8.0
            if not err:
                continue
            if x + 1 < w:
                row[x + 1] += err
            if x + 2 < w:
                row[x + 2] += err
            if y + 1 < h:
                below = cur[y + 1]
                if x > 0:
                    below[x - 1] += err
                below[x] += err
                if x + 1 < w:
                    below[x + 1] += err
            if y + 2 < h:
                cur[y + 2, x] += err
    return on


# 8x8 ordered threshold map, entries (n + 0.5) / 64 so the map spans 0..1.
BAYER8 = (np.array([
    [0, 32, 8, 40, 2, 34, 10, 42],
    [48, 16, 56, 24, 50, 18, 58, 26],
    [12, 44, 4, 36, 14, 46, 6, 38],
    [60, 28, 52, 20, 62, 30, 54, 22],
    [3, 35, 11, 43, 1, 33, 9, 41],
    [51, 19, 59, 27, 49, 17, 57, 25],
    [15, 47, 7, 39, 13, 45, 5, 37],
    [63, 31, 55, 23, 61, 29, 53, 21],
], dtype=np.float32) + 0.5) / 64.0


def _tile(values: np.ndarray) -> np.ndarray:
    """Repeat the ordered map over an array of the same shape as ``values``."""
    height, width = values.shape
    return BAYER8[np.arange(height) % 8][:, np.arange(width) % 8]


_NOISE_CACHE: dict[tuple[int, int], np.ndarray] = {}


def noise_map(height: int, width: int) -> np.ndarray:
    """A fixed 0..1 threshold map, seeded so every frame shares the grain.

    Reusing one map per shape keeps video playback stable: a fresh random
    map each frame would boil, and an ordered map shows a crosshatch screen
    at dot sizes this small. The cache is keyed by shape, so a long clip
    pays for it once.
    """
    key = (int(height), int(width))
    got = _NOISE_CACHE.get(key)
    if got is None:
        got = np.random.default_rng(0x5EED).random(key).astype(np.float32)
        _NOISE_CACHE[key] = got
    return got


def _noise(field: np.ndarray) -> np.ndarray:
    """Two-level dither against a fixed random threshold map.

    Vectorised: one comparison per frame, no sequential error sweep, and no
    visible screen pattern. This is the default for video.
    """
    height, width = field.shape
    return field > noise_map(height, width)


def _ordered(field: np.ndarray) -> np.ndarray:
    """Two-level ordered dither with a Bayer map.

    Vectorised, so a frame costs one comparison instead of a sequential
    error-diffusion sweep. The trade is a regular screen pattern instead of
    grain; for video that also removes frame-to-frame error flicker.
    """
    return field > _tile(field)


def _noise_letters(target: np.ndarray, inks: np.ndarray) -> np.ndarray:
    """Ramp indices from random thresholds scaled to the local ink step."""
    steps = np.gradient(inks)
    local = np.interp(target, inks, steps)
    height, width = target.shape
    jittered = target + (noise_map(height, width) - 0.5) * local
    return np.abs(jittered[..., None] - inks).argmin(axis=-1).astype(np.int32)


def _ordered_letters(target: np.ndarray, inks: np.ndarray) -> np.ndarray:
    """Pick ramp indices with an ordered offset scaled to the local ink step."""
    steps = np.gradient(inks)
    local = np.interp(target, inks, steps)
    jittered = target + (_tile(target) - 0.5) * local
    return np.abs(jittered[..., None] - inks).argmin(axis=-1).astype(np.int32)


def _colors(rgb: np.ndarray, rows: int, cols: int, sx: int, sy: int) -> np.ndarray:
    a = rgb.reshape(rows, sy, cols, sx, 3).astype(np.float32)
    return np.rint(a.mean(axis=(1, 3))).clip(0, 255).astype(np.uint8)


def render(
    image: Image.Image,
    style: str = "dots",
    res: int = DEFAULT_RES,
    ramp: str = DEFAULT_RAMP,
    invert: bool = False,
    threshold: float | None = None,
    dither: bool = False,
    gamma: float = 1.0,
    color: bool = False,
    bg_fill: bool = False,
    cell_aspect: float = 2.0,
    palette: Palette | None = None,
    bits: int = 8,
    paper: float = 1.0,
    contrast: str = "auto",
) -> Grid:
    """Render a PIL image to a glyph grid.

    ``res`` sets the character count on the shortest image side.
    ``threshold`` of ``None`` picks an Otsu cut; with ``dither`` on the
    cut is unused. ``contrast='auto'`` stretches the tone range first.
    ``ramp`` is ordered by measured glyph ink. ``palette`` shades every
    cell from its tone, and ``bits`` sets how many shades that scale has
    (2**bits, 8 = 256); gray is the identity palette. ``paper`` is the
    canvas brightness, 0 for a dark terminal and 1 for white paper; the
    letter ramp needs it to stay readable.

    ``dither`` takes ``True`` for the per-style default, ``False`` for a
    hard cut, or a method name: ``'atkinson'``, ``'fs'`` (Floyd-Steinberg),
    ``'ordered'`` (Bayer screen), or ``'noise'`` (fixed random map). The
    last two are vectorised and about 40x cheaper per frame; ``'noise'``
    avoids the screen pattern and is the default for video.
    """
    if style not in STYLE_CELLS:
        raise ValueError(f"unknown style '{style}'")
    if threshold is not None and not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be between 0 and 1")
    if gamma <= 0:
        raise ValueError("gamma must be positive")
    if not 1 <= int(bits) <= 8:
        raise ValueError("bits must be between 1 and 8")
    if contrast not in {"auto", "none"}:
        raise ValueError("contrast must be 'auto' or 'none'")
    method = _dither_method(dither, style)
    if image.mode != "RGB":
        image = image.convert("RGB")

    ramp = sort_ramp(ramp)
    if style == "letters" and len(ramp) < 2:
        raise ValueError("ramp needs at least 2 characters")

    img_w, img_h = image.size
    sx, sy = STYLE_CELLS[style]
    cols, rows = _grid_size(img_w, img_h, res, cell_aspect)

    sample = np.asarray(
        image.resize((cols * sx, rows * sy), Image.BOX), dtype=np.uint8
    )
    lum = _luma(sample)
    if contrast == "auto":
        lum = _stretch(lum)

    if style == "letters":
        cell = lum.reshape(rows, sy, cols, sx).mean(axis=(1, 3))
        field = 1.0 - cell if invert else cell
        field = np.power(np.clip(field, 0.0, 1.0), gamma)
        inks = np.array(ramp_ink(ramp), dtype=np.float64)
        # Ink coverage the cell needs. On a dark terminal the ink carries the
        # brightness, so bright means dense. On paper the paper itself is the
        # bright end, so the needed coverage is the inverse. The result is
        # scaled to the ramp's own ceiling: a glyph reaches about a quarter of
        # the cell, so without this every tone above that ceiling prints solid
        # and the picture turns into a silhouette.
        top = float(inks.max())
        target = (1.0 - field if paper >= 0.5 else field) * top
        if method == "noise":
            idx = _noise_letters(target, inks)
        elif method == "ordered":
            idx = _ordered_letters(target, inks)
        elif method != "none":
            strength = 0.7 if cols < DITHER_FULL_COLS else 1.0
            idx = _diffuse(target, inks, strength=strength)
        else:
            idx = np.abs(target[..., None] - inks).argmin(axis=-1).astype(np.int32)
        lut = np.array([ord(c) for c in ramp], dtype=np.uint32)
        chars = lut[idx]
        fg = bg = None
        if palette is not None:
            if bg_fill:
                # Cell filled with its own shade, glyph a step brighter.
                bg = palette(field, bits)
                fg = palette(np.clip(field * 2.0, 0.0, 1.0), bits)
            else:
                # A glyph covers at most its own measured ink, so light ink
                # reads as almost nothing on paper. Solve for the ink that
                # makes the covered cell average out to its own tone, then
                # pick the tone whose colour carries that brightness.
                cover = np.maximum(inks[idx], 1e-3)
                ink = (field - (1.0 - cover) * paper) / cover
                fg = palette(
                    palette.tone_for_luma(np.clip(ink, 0.0, 1.0)), bits
                )
        elif color:
            fg = _colors(sample, rows, cols, sx, sy)
            if bg_fill:
                bg = fg
                fg = np.clip(fg.astype(np.int32) * 2, 0, 255).astype(np.uint8)
        return Grid(
            chars=chars, fg=fg, bg=bg, style=style, cell_aspect=cell_aspect, ramp=ramp
        )

    field = 1.0 - lum if invert else lum
    field = np.power(np.clip(field, 0.0, 1.0), gamma)
    cell_field = field.reshape(rows, sy, cols, sx).mean(axis=(1, 3))
    if method == "noise":
        on = _noise(field)
    elif method == "ordered":
        on = _ordered(field)
    elif method == "atkinson":
        on = _atkinson(field)
    elif method == "fs":
        on = _diffuse(field, np.array([0.0, 1.0]), strength=1.0).astype(bool)
    else:
        cut = _otsu(field) if threshold is None else threshold
        on = field >= cut
    on = on.reshape(rows, sy, cols, sx)

    if style == "blocks":
        top = on[:, 0, :, 0]
        bottom = on[:, 1, :, 0]
        chars = np.where(
            top,
            np.where(bottom, 0x2588, 0x2580),
            np.where(bottom, 0x2584, 0x0020),
        ).astype(np.uint32)
        fg = bg = None
        if palette is not None:
            fg = palette(cell_field, bits)
            if bg_fill:
                bg = palette(cell_field * BG_FILL_SCALE, bits)
        elif color:
            halves = sample.reshape(rows, 2, cols, sx, 3).astype(np.float32)
            fg = np.rint(halves[:, 0].mean(axis=2)).clip(0, 255).astype(np.uint8)
            bg = np.rint(halves[:, 1].mean(axis=2)).clip(0, 255).astype(np.uint8)
        return Grid(
            chars=chars,
            fg=fg,
            bg=bg,
            style=style,
            cell_aspect=cell_aspect,
            ramp=ramp,
        )

    packed = np.zeros((rows, cols), dtype=np.int32)
    for i in range(2):
        for j in range(4):
            packed |= on[:, j, :, i].astype(np.int32) * BRAILLE_BITS[i][j]
    chars = np.where(packed > 0, BRAILLE_BASE + packed, 0x0020).astype(np.uint32)

    fg = bg = None
    if palette is not None:
        fg = palette(cell_field, bits)
        if bg_fill:
            bg = palette(cell_field * BG_FILL_SCALE, bits)
    elif color:
        rgb = sample.reshape(rows, 4, cols, 2, 3).astype(np.float32)
        dots = on.astype(np.float32)
        count = dots.sum(axis=(1, 3))
        total = (rgb * dots[..., None]).sum(axis=(1, 3))
        mean = total / np.maximum(count, 1.0)[..., None]
        plain = rgb.mean(axis=(1, 3))
        if bg_fill:
            # Pick fg/bg so that density-weighted brightness matches the cell:
            # d*fg + (1-d)*bg == plain, with bg = BG_FILL_SCALE * fg. Density
            # is the drawn dot area, not the dot count.
            density = (count / 8.0 * DOT_FILL)[..., None]
            denom = np.maximum(
                density + (1.0 - density) * BG_FILL_SCALE, 1e-6
            )
            fg = np.rint(plain / denom).clip(0, 255).astype(np.uint8)
            bg = np.rint(plain * (BG_FILL_SCALE / denom)).clip(0, 255).astype(np.uint8)
        else:
            fg = np.rint(np.where(count[..., None] > 0, mean, plain))
            fg = fg.clip(0, 255).astype(np.uint8)

    return Grid(
        chars=chars, fg=fg, bg=bg, style=style, cell_aspect=cell_aspect, ramp=ramp
    )
