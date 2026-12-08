from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

from PIL import Image

__all__ = [
    "Frame",
    "iter_frames",
    "target_indices",
]


@dataclass(frozen=True)
class Frame:
    """One decoded frame."""

    index: int
    second: float
    image: Image.Image


def target_indices(
    total_frames: int,
    source_fps: float,
    target_fps: float,
) -> list[int]:
    """Return the frame indices to keep when sampling at `target_fps`.

    Args:
        total_frames: Number of frames in the video.
        source_fps: Frame rate of the video.
        target_fps: Frame rate to sample at.

    Returns:
        Sorted, de-duplicated indices, all below `total_frames`.

    Raises:
        ValueError: If either frame rate is not greater than zero.
    """
    if source_fps <= 0:
        raise ValueError(f"source_fps must be > 0, got {source_fps}")
    if target_fps <= 0:
        raise ValueError(f"target_fps must be > 0, got {target_fps}")
    if total_frames <= 0:
        return []

    step = source_fps / target_fps
    indices: list[int] = []
    previous = -1
    sample = 0
    while True:
        index = int(sample * step + 0.5)
        if index >= total_frames:
            break
        if index != previous:
            indices.append(index)
            previous = index
        sample += 1
    return indices


def iter_frames(path: Path, target_fps: float) -> Iterator[Frame]:
    """Yield the sampled frames of a video, decoded in order.

    Args:
        path: The video file.
        target_fps: Frame rate to sample at.

    Returns:
        A lazy iterator of `Frame`.

    Raises:
        ValueError: If the video cannot be opened or reports a frame rate of
            zero. The error is raised when iteration starts.
    """
    import cv2

    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f"cannot open video: {path}")
    try:
        source_fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if source_fps <= 0:
            raise ValueError(f"video reports no frame rate: {path}")
        step = source_fps / target_fps
        if total_frames > 0:
            wanted = target_indices(total_frames, source_fps, target_fps)
            position = 0
            for index in wanted:
                while position < index:
                    if not capture.grab():
                        return
                    position += 1
                ok, frame = capture.read()
                if not ok:
                    return
                position += 1
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                yield Frame(
                    index=index,
                    second=index / source_fps,
                    image=Image.fromarray(rgb),
                )
            return

        # Some containers report no frame count. Sample on the fly instead.
        sample = 0
        next_index = 0
        position = 0
        while True:
            ok, frame = capture.read()
            if not ok:
                return
            if position >= next_index:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                yield Frame(
                    index=position,
                    second=position / source_fps,
                    image=Image.fromarray(rgb),
                )
                while next_index <= position:
                    sample += 1
                    next_index = int(sample * step + 0.5)
            position += 1
    finally:
        capture.release()
