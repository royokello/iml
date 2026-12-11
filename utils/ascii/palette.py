"""Tone-to-colour ramps for ASCII output.

A palette maps a tone in ``[0, 1]`` to an RGB colour. Every colour mode is
an instance of that map: ``gray`` ramps black to white, ``red`` ramps black
to red, and a custom ramp lists its two stops. ``truecolor`` (the source
colour) and mono are not ramps and are handled by the caller.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

# Rec.601 luma, the same weights as utils.ascii.render._luma.
LUMA = np.array([0.299, 0.587, 0.114], dtype=np.float32)

GRAY_NAMES = ("gray", "grey", "grayscale", "greyscale")

# Named ramps: dark stop, light stop. Pure primaries carry the tone in one
# channel and print darker than grey; the two-stop names keep more of the
# brightness and are the ones to reach for on a light canvas.
STOPS: dict[str, tuple[tuple[int, int, int], tuple[int, int, int]]] = {
    "gray": ((0, 0, 0), (255, 255, 255)),
    "red": ((0, 0, 0), (255, 0, 0)),
    "green": ((0, 0, 0), (0, 255, 0)),
    "blue": ((0, 0, 0), (0, 0, 255)),
    "amber": ((26, 13, 0), (255, 176, 0)),
    "sepia": ((43, 29, 14), (244, 228, 193)),
    "blueprint": ((0, 24, 48), (207, 232, 255)),
}

PALETTE_NAMES = tuple(STOPS)

STEPS = 256


class Palette:
    """A two-stop colour ramp, sampled into a 256-entry lookup table.

    The table is built once and never changed, so one instance can be shared
    by every render call that uses the same palette.
    """

    def __init__(
        self,
        name: str,
        lo: tuple[int, int, int],
        hi: tuple[int, int, int],
    ) -> None:
        self.name = name
        self.lo = tuple(int(v) for v in lo)
        self.hi = tuple(int(v) for v in hi)
        t = np.linspace(0.0, 1.0, STEPS, dtype=np.float32)[:, None]
        starts = np.array(self.lo, dtype=np.float32)
        ends = np.array(self.hi, dtype=np.float32)
        self._lut = np.rint(starts + (ends - starts) * t).clip(0, 255).astype(np.uint8)
        luma = self._lut.astype(np.float32) @ LUMA
        self.luma_lo = float(luma[0]) / 255.0
        self.luma_hi = float(luma[-1]) / 255.0
        # The ramp is linear, so luma is linear too. Comparing the stops is
        # exact, and it catches descent that hides in one channel: a single
        # red or blue level costs only 0.30 or 0.11 luma, so a per-step test
        # never fires on a ramp that falls from red to black.
        if self.luma_hi < self.luma_lo - 1e-6:
            raise ValueError(
                f"palette '{name}' is not monotone: a light stop darker than "
                f"its dark stop inverts the tone"
            )

    def __call__(self, tone: np.ndarray, bits: int = 8) -> np.ndarray:
        """Return the colour for each tone, quantised to ``2**bits`` steps.

        Args:
            tone: Tone values, clipped to ``[0, 1]``.
            bits: Shade depth, 8 for the full 256-step scale.

        Returns:
            A ``(..., 3)`` uint8 array of colours.
        """
        steps = (1 << int(bits)) - 1
        idx = np.rint(np.clip(np.asarray(tone, dtype=np.float32), 0.0, 1.0) * steps)
        return self._lut[np.rint(idx * (255.0 / steps)).astype(np.intp)]

    def tone_for_luma(self, luma: np.ndarray) -> np.ndarray:
        """Return the tone whose colour has the given luma.

        Values outside the ramp's range clamp to its ends, so a request
        brighter than the palette's ceiling lands on the light stop.

        Args:
            luma: Desired brightness, 0 to 1.

        Returns:
            A tone in ``[0, 1]``.
        """
        span = max(self.luma_hi - self.luma_lo, 1e-9)
        return np.clip((np.asarray(luma, dtype=np.float32) - self.luma_lo) / span, 0.0, 1.0)


def _hex(value: str) -> tuple[int, int, int]:
    """Parse one ``#rrggbb`` stop."""
    if len(value) != 7 or not value.startswith("#"):
        raise ValueError(
            f"invalid palette '{value}' (use #rrggbb or #rrggbb:#rrggbb)"
        )
    try:
        return (int(value[1:3], 16), int(value[3:5], 16), int(value[5:7], 16))
    except ValueError:
        raise ValueError(
            f"invalid palette '{value}' (use #rrggbb or #rrggbb:#rrggbb)"
        ) from None


@lru_cache(maxsize=None)
def parse_palette(value: str) -> Palette:
    """Build a palette from a name or a hex ramp.

    Args:
        value: A name from ``PALETTE_NAMES`` (grey spellings included), a
            single ``#rrggbb`` stop ramped from black, or two stops joined
            by a colon.

    Returns:
        The palette. Cached, so treat the result as immutable.

    Raises:
        ValueError: The name is unknown, a stop is malformed, or the ramp
            gets darker as the tone rises.
    """
    text = value.strip().lower()
    if text in GRAY_NAMES:
        text = "gray"
    if text in STOPS:
        lo, hi = STOPS[text]
        return Palette(text, lo, hi)

    parts = text.split(":")
    if len(parts) == 1:
        if not parts[0].startswith("#"):
            raise ValueError(
                f"unknown palette '{value}' (use {', '.join(PALETTE_NAMES)}, "
                f"or #rrggbb[:#rrggbb])"
            )
        return Palette(text, (0, 0, 0), _hex(parts[0]))
    if len(parts) == 2:
        return Palette(text, _hex(parts[0]), _hex(parts[1]))
    raise ValueError(
        f"invalid palette '{value}' (use #rrggbb or #rrggbb:#rrggbb)"
    )
