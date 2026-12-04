"""One encoded sample, shared by the dataset and its consumers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class Sample:
    """One encoded sample.

    Attributes:
        name: The source name, `"<stem>"` or `"<zip stem>/<member stem>"`.
        source_ref: The source path or `"<zip path>:<member>"`.
        prompt: `(embeds, ids)` of the caption, or of the trigger.
        target: `(tokens, ids)` of the target.
        refs: `(tokens, ids)` of the refs, or None.
        ratio: The width / height of the derived target.
    """

    name: str
    source_ref: str
    prompt: tuple[Any, Any]
    target: tuple[Any, Any]
    refs: tuple[Any, Any] | None
    ratio: float
