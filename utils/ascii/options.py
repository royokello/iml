"""Shared argument handling for the ASCII tools."""

from __future__ import annotations

from utils.ascii.palette import Palette, parse_palette


def color_mode(value: str) -> tuple[str, Palette | None]:
    """Map a --color value to a colour family and its palette.

    Args:
        value: ``none``/``mono``, ``truecolor``/``ansi``, a palette name, or
            a hex ramp.

    Returns:
        ``("none", None)`` for glyphs only, ``("source", None)`` for the
        image's own colour, or ``("tone", palette)`` for a tone ramp.

    Raises:
        ValueError: The palette name or hex ramp is not valid.
    """
    text = value.strip().lower()
    if text in {"none", "mono"}:
        return "none", None
    if text in {"truecolor", "ansi"}:
        return "source", None
    return "tone", parse_palette(text)


def parse_threshold(raw: object) -> float | None:
    """Parse a --threshold value: 'auto' maps to None, numbers pass through."""
    text = str(raw).strip().lower()
    if text == "auto":
        return None
    try:
        value = float(text)
    except ValueError:
        raise ValueError(f"--threshold must be a number or 'auto', got {raw!r}") from None
    if not 0.0 <= value <= 1.0:
        raise ValueError("--threshold must be between 0 and 1")
    return value


def dither_enabled(value: bool | None) -> bool:
    """Dithering is on unless the caller turns it off."""
    return True if value is None else bool(value)
