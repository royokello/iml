"""Glyph grid to ANSI truecolor text."""

from __future__ import annotations

import sys

from utils.ascii.render import Grid

RESET = "\x1b[0m"


def enable_ansi() -> None:
    """Turn on ANSI escape handling in a Windows console. No-op elsewhere."""
    if sys.platform != "win32":
        return
    import ctypes

    kernel32 = ctypes.windll.kernel32
    handle = kernel32.GetStdHandle(-11)  # STD_OUTPUT_HANDLE
    mode = ctypes.c_uint32()
    if kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
        # ENABLE_VIRTUAL_TERMINAL_PROCESSING
        kernel32.SetConsoleMode(handle, mode.value | 0x0004)


def to_text(grid: Grid, color: bool = False) -> str:
    """Convert a grid to text. Color adds 24-bit foreground (and block background)."""
    rows, _ = grid.chars.shape
    lines: list[str] = []
    fg_rows = grid.fg.tolist() if color and grid.fg is not None else None
    bg_rows = grid.bg.tolist() if color and grid.bg is not None else None
    for y in range(rows):
        codepoints = grid.chars[y].tolist()
        end = len(codepoints)
        if bg_rows is None:
            while end and codepoints[end - 1] == 0x20:
                end -= 1
        fg_row = fg_rows[y] if fg_rows is not None else None
        bg_row = bg_rows[y] if bg_rows is not None else None
        parts: list[str] = []
        prev: int | None = None
        for x in range(end):
            code = codepoints[x]
            ch = chr(code)
            if fg_row is not None and (code != 0x20 or bg_row is not None):
                r, g, b = fg_row[x]
                key = (r << 16) | (g << 8) | b
                if bg_row is not None:
                    br, bg_, bb = bg_row[x]
                    key = (key << 24) | (br << 16) | (bg_ << 8) | bb
                if key != prev:
                    parts.append(f"\x1b[38;2;{r};{g};{b}m")
                    if bg_row is not None:
                        parts.append(f"\x1b[48;2;{br};{bg_};{bb}m")
                    prev = key
            parts.append(ch)
        if prev is not None:
            parts.append(RESET)
        lines.append("".join(parts))
    return "\n".join(lines) + "\n"
