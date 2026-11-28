"""Shared duration formatting for progress lines."""

from __future__ import annotations


def format_duration(seconds: float) -> str:
    """Format a duration as `H:MM:SS`, or `D:HH:MM:SS` from 24 hours.

    Args:
        seconds: The duration in seconds.

    Returns:
        The formatted duration.
    """
    total = int(round(seconds))
    days, rest = divmod(total, 86400)
    hours, rest = divmod(rest, 3600)
    minutes, secs = divmod(rest, 60)
    if days:
        return f"{days}:{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{hours}:{minutes:02d}:{secs:02d}"
