"""Non-blocking key reading for terminal playback.

Windows consoles expose keys through ``msvcrt``; POSIX terminals need cbreak
mode and a polled read. Both map to the same small action vocabulary, and a
non-tty stdin gets a reader that never reports a key, so redirected output
behaves exactly like a plain stream.
"""

from __future__ import annotations

import os
import select
import sys

# Windows getwch() prefixes arrows and function keys with one of these.
WIN_PREFIXES = {"\xe0", "\x00"}
WIN_CODES = {"H": "up", "P": "down", "K": "left", "M": "right"}
# POSIX escape sequences for the same arrows.
POSIX_CODES = {
    b"\x1b[A": "up",
    b"\x1b[B": "down",
    b"\x1b[C": "right",
    b"\x1b[D": "left",
}
# Single characters. Uppercase is accepted so a caps-lock window still works.
PLAIN_KEYS = {
    " ": "pause",
    "q": "quit",
    "Q": "quit",
    "+": "faster",
    "=": "faster",
    "-": "slower",
    "_": "slower",
    "h": "left",
    "l": "right",
    "k": "up",
    "j": "down",
}
ESCAPE_WAIT = 0.01


def decode_win(seq: str) -> str | None:
    """Map one Windows key read to an action."""
    if not seq:
        return None
    if len(seq) == 2 and seq[0] in WIN_PREFIXES:
        return WIN_CODES.get(seq[1])
    return PLAIN_KEYS.get(seq[0])


def decode_posix(seq: bytes) -> str | None:
    """Map one POSIX key read to an action. A bare ESC quits."""
    if not seq:
        return None
    if seq in POSIX_CODES:
        return POSIX_CODES[seq]
    if seq == b"\x1b":
        return "quit"
    try:
        return PLAIN_KEYS.get(seq.decode("utf-8", "ignore")[:1])
    except UnicodeDecodeError:
        return None


class NoKeys:
    """Reader for a stream that is not a terminal."""

    def poll(self) -> str | None:
        """Never reports a key."""
        return None

    def close(self) -> None:
        """Nothing to restore."""


class _WindowsKeys:
    def __init__(self) -> None:
        import msvcrt

        self._msvcrt = msvcrt

    def poll(self) -> str | None:
        if not self._msvcrt.kbhit():
            return None
        first = self._msvcrt.getwch()
        if first in WIN_PREFIXES:
            return decode_win(first + self._msvcrt.getwch())
        return decode_win(first)

    def close(self) -> None:
        """No terminal mode to restore."""


class _PosixKeys:
    def __init__(self) -> None:
        import termios
        import tty

        self._fd = sys.stdin.fileno()
        self._termios = termios
        self._saved = termios.tcgetattr(self._fd)
        # cbreak keeps ISIG, so Ctrl-C still raises KeyboardInterrupt.
        tty.setcbreak(self._fd)

    def _ready(self, timeout: float) -> bool:
        return bool(select.select([self._fd], [], [], timeout)[0])

    def poll(self) -> str | None:
        if not self._ready(0):
            return None
        first = os.read(self._fd, 1)
        if first != b"\x1b":
            return decode_posix(first)
        extra = b""
        while len(extra) < 2 and self._ready(ESCAPE_WAIT):
            extra += os.read(self._fd, 1)
        return decode_posix(first + extra)

    def close(self) -> None:
        self._termios.tcsetattr(self._fd, self._termios.TCSADRAIN, self._saved)


def open_keys() -> NoKeys | _WindowsKeys | _PosixKeys:
    """Return a key reader that matches the platform, or a no-op one."""
    try:
        if not sys.stdin.isatty():
            return NoKeys()
        if sys.platform == "win32":
            return _WindowsKeys()
        return _PosixKeys()
    except (OSError, ValueError, ImportError):
        return NoKeys()
