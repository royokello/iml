"""Glyph tables for image-to-ASCII rendering."""

from __future__ import annotations

# Default ramp, sparse to dense. Every glyph was measured for ink coverage in
# DejaVu Sans Mono at 13 px in an 8x16 cell and picked so the steps are evenly
# spaced. Characters closer than about 0.01 in coverage cannot be told apart,
# so a longer ramp only adds noise. The shade glyphs at the end are what make
# the ramp reach a full cell: `@` alone tops out at 0.258, while `█` covers
# 0.944, and without that ceiling a bright photo prints almost flat.
DEFAULT_RAMP = " .;!*+cixfa$md8WM@\u2592\u2593\u2588"

# Measured ink coverage per glyph, same font, size, and cell as DEFAULT_RAMP.
# `sort_ramp` uses this to order a custom ramp by real ink instead of
# assumption, which matters because a dense-looking glyph is often lighter
# than its neighbour (`@` is 0.227 against `#` at 0.234 in some sizes).
GLYPH_INK: dict[str, float] = {
    " ": 0.000, "`": 0.018, ".": 0.025, "-": 0.026, "'": 0.034, ",": 0.044,
    ":": 0.050, "~": 0.054, "_": 0.061, ";": 0.069, '"': 0.070, "^": 0.074,
    "!": 0.078, "*": 0.093, "r": 0.097, "+": 0.102, ">": 0.103, "<": 0.103,
    "\\": 0.104, "/": 0.104, "=": 0.105, "?": 0.105, "(": 0.108, ")": 0.109, "|": 0.112,
    "c": 0.112, "i": 0.123, "v": 0.126, "L": 0.127, "l": 0.129, "j": 0.131,
    "z": 0.132, "x": 0.133, "t": 0.133, "[": 0.134, "]": 0.134, "Y": 0.137,
    "1": 0.138, "J": 0.138, "C": 0.141, "}": 0.144, "f": 0.146, "{": 0.146,
    "n": 0.147, "u": 0.147, "I": 0.153, "o": 0.154, "a": 0.169, "w": 0.172,
    "Z": 0.173, "X": 0.177, "%": 0.177, "$": 0.182, "h": 0.184, "k": 0.186,
    "U": 0.189, "m": 0.194, "p": 0.198, "q": 0.199, "O": 0.201, "&": 0.203,
    "d": 0.206, "b": 0.207, "0": 0.208, "8": 0.215, "Q": 0.221, "W": 0.228,
    "#": 0.237, "B": 0.241, "M": 0.246, "@": 0.258,
    "\u2591": 0.169, "\u2592": 0.461, "\u2593": 0.753, "\u2588": 0.944,
}

# Fallback coverage for a glyph the table does not know.
UNKNOWN_INK = 0.12

# Subpixels per character cell: (columns, rows).
STYLE_CELLS: dict[str, tuple[int, int]] = {
    # Subpixels per character cell. The ratio has to match the 2:1 cell or
    # the decode size stops preserving the picture aspect: 2/4, 1/2, and 1/2
    # all do. Letters at 1x1 squashed the frame to half height, which then
    # made the grid twice as wide as dots or blocks at the same --res.
    "letters": (1, 2),
    "blocks": (1, 2),
    "dots": (2, 4),
}

# Braille dot bit per subpixel position, indexed [column][row].
# (0,0)=dot1 (0,1)=dot2 (0,2)=dot3 (1,0)=dot4 (1,1)=dot5 (1,2)=dot6
# (0,3)=dot7 (1,3)=dot8
BRAILLE_BITS: tuple[tuple[int, int, int, int], tuple[int, int, int, int]] = (
    (0x01, 0x02, 0x04, 0x40),
    (0x08, 0x10, 0x20, 0x80),
)
BRAILLE_BASE = 0x2800

# Half-block glyph per (top lit, bottom lit) cell.
HALF_BLOCKS: dict[tuple[bool, bool], str] = {
    (False, False): " ",
    (True, False): "\u2580",  # upper half block
    (False, True): "\u2584",  # lower half block
    (True, True): "\u2588",   # full block
}


def glyph_ink(ch: str) -> float:
    """Ink coverage of one glyph, 0 to 1."""
    return GLYPH_INK.get(ch, UNKNOWN_INK)


def sort_ramp(ramp: str) -> str:
    """Order a ramp by measured ink, sparse to dense.

    Keeps the input order for glyphs whose coverage is equal, so a ramp the
    caller already ordered well is left alone.
    """
    return "".join(sorted(ramp, key=glyph_ink))


def ramp_ink(ramp: str) -> list[float]:
    """Ink coverage per glyph of a ramp, in order."""
    return [glyph_ink(c) for c in ramp]
