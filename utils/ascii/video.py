"""Video to ASCII: probe, decode through ffmpeg, play in a terminal.

Decoding goes through an ffmpeg rawvideo pipe, the same approach the video
tools already use. Frames are scaled by ffmpeg straight to the pixel size the
glyph grid needs, so the renderer never resamples a full-size frame.

Playback keeps a wall-clock schedule. A frame that lands more than
``LATE_FRAMES`` intervals behind is dropped rather than drawn, which keeps a
slow render from turning the clip into slow motion.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Iterator, TextIO

from PIL import Image

from utils.ascii.glyphs import STYLE_CELLS
from utils.ascii.render import _grid_size

HIDE_CURSOR = "\x1b[?25l"
SHOW_CURSOR = "\x1b[?25h"
CLEAR_SCREEN = "\x1b[2J"
HOME = "\x1b[H"
LATE_FRAMES = 2.0


@dataclass(frozen=True)
class VideoInfo:
    """Geometry and rate of a video stream."""

    width: int
    height: int
    fps: float
    frames: int
    duration: float


@dataclass(frozen=True)
class PlayStats:
    """What playback achieved."""

    frames: int
    shown: int
    dropped: int
    elapsed: float

    @property
    def rate(self) -> float:
        """Frames shown per second of wall clock."""
        return self.shown / self.elapsed if self.elapsed > 0 else 0.0


def _ratio(text: str | None) -> float:
    """Parse an ffprobe ratio such as '30000/1001'."""
    if not text:
        return 0.0
    if "/" in text:
        top, bottom = text.split("/", 1)
        try:
            bottom_value = float(bottom)
            return float(top) / bottom_value if bottom_value else 0.0
        except ValueError:
            return 0.0
    try:
        return float(text)
    except ValueError:
        return 0.0


def probe(path: str | Path, ffprobe: str = "ffprobe") -> VideoInfo:
    """Read the first video stream's size, rate, frame count, and duration."""
    cmd = [
        ffprobe, "-v", "error",
        "-show_entries",
        "stream=codec_type,width,height,avg_frame_rate,r_frame_rate,nb_frames,duration",
        "-show_entries", "format=duration",
        "-of", "json", str(path),
    ]
    got = subprocess.run(cmd, capture_output=True, text=True)
    if got.returncode != 0:
        raise ValueError(f"ffprobe failed on {path}: {got.stderr.strip()}")
    try:
        data = json.loads(got.stdout or "{}")
    except json.JSONDecodeError as exc:
        raise ValueError(f"ffprobe returned no JSON for {path}: {exc}") from None

    stream = next(
        (s for s in data.get("streams", []) if s.get("codec_type") == "video"), None
    )
    if stream is None:
        raise ValueError(f"no video stream in {path}")

    width = int(stream.get("width") or 0)
    height = int(stream.get("height") or 0)
    if width <= 0 or height <= 0:
        raise ValueError(f"video stream has no size in {path}")

    fps = _ratio(stream.get("avg_frame_rate")) or _ratio(stream.get("r_frame_rate"))
    if fps <= 0:
        raise ValueError(f"cannot determine frame rate of {path}")

    duration = _ratio(data.get("format", {}).get("duration")) or _ratio(
        stream.get("duration")
    )
    if duration <= 0 and stream.get("nb_frames"):
        duration = int(stream["nb_frames"]) / fps

    frames = int(stream.get("nb_frames") or 0) or int(round(duration * fps))
    return VideoInfo(
        width=width, height=height, fps=fps, frames=frames, duration=duration
    )


def frame_size(
    info: VideoInfo, res: int, style: str = "dots", cell_aspect: float = 2.0
) -> tuple[int, int]:
    """Pixel size ffmpeg should decode to, matching the glyph grid exactly."""
    sx, sy = STYLE_CELLS[style]
    cols, rows = _grid_size(info.width, info.height, res, cell_aspect)
    return max(1, cols * sx), max(1, rows * sy)


def fit_res(
    info: VideoInfo,
    res: int,
    terminal_size: tuple[int, int],
    cell_aspect: float = 2.0,
) -> int:
    """Lower ``res`` until the grid fits the terminal, keeping one spare line."""
    cols_limit = max(1, int(terminal_size[0]))
    rows_limit = max(1, int(terminal_size[1]) - 1)
    limit = max(1, min(int(res), rows_limit))
    while limit > 1:
        cols, rows = _grid_size(info.width, info.height, limit, cell_aspect)
        if cols <= cols_limit and rows <= rows_limit:
            break
        limit -= 1
    return limit


def _scale_flags(info: VideoInfo, width: int, height: int) -> str:
    """Box-average when shrinking, bilinear when growing."""
    return "area" if width * height < info.width * info.height else "bilinear"


class Player:
    """Owns one ffmpeg decode pipe and can restart it at a timestamp.

    Playback needs to pause and seek. Stopping the reader alone is not enough:
    a full frame can exceed the pipe buffer, so the frames waiting there go
    stale. Closing the process and reopening at the new position keeps decode
    and display honest. ``position`` advances by one frame interval per read.
    """

    def __init__(
        self,
        path: str | Path,
        info: VideoInfo,
        size: tuple[int, int],
        fps: float | None = None,
        start: float = 0.0,
        end: float | None = None,
        ffmpeg: str = "ffmpeg",
    ) -> None:
        self.path = Path(path)
        self.info = info
        self.size = (max(1, int(size[0])), max(1, int(size[1])))
        self.out_fps = info.fps if fps is None else float(fps)
        self.end = None if end is None else float(end)
        self.ffmpeg = ffmpeg
        self._at = self._clamp(start)
        self._read = 0
        self._proc: subprocess.Popen | None = None
        self._err = None

    @property
    def position(self) -> float:
        """Seconds into the source, counting the frames already read."""
        return self._at + self._read / self.out_fps if self.out_fps > 0 else self._at

    @property
    def frame_bytes(self) -> int:
        """Byte size of one raw RGB frame."""
        return self.size[0] * self.size[1] * 3

    def _command(self) -> list[str]:
        width, height = self.size
        filters = [f"scale={width}:{height}:flags={_scale_flags(self.info, width, height)}"]
        if self.out_fps < self.info.fps - 0.01:
            filters.append(f"fps={self.out_fps:g}")

        cmd = [self.ffmpeg, "-hide_banner", "-loglevel", "error"]
        if self._at > 0:
            cmd += ["-ss", f"{self._at:.6f}"]
        cmd += [
            "-i", str(self.path), "-an", "-sn", "-dn",
            "-vf", ",".join(filters),
            "-fps_mode", "passthrough",
        ]
        if self.end is not None:
            cmd += ["-t", f"{max(0.0, self.end - self._at):.6f}"]
        cmd += ["-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"]
        return cmd

    def _clamp(self, at: float) -> float:
        """Keep a position inside the clip."""
        limit = self.info.duration if self.info.duration > 0 else 0.0
        return max(0.0, min(float(at), limit))

    def open(self, at: float | None = None) -> None:
        """Start decoding at ``at`` seconds, or at the current position."""
        self.close()
        self._at = self._clamp(self._at if at is None else at)
        self._read = 0
        self._err = tempfile.TemporaryFile()
        self._proc = subprocess.Popen(
            self._command(), stdout=subprocess.PIPE, stderr=self._err
        )

    def read(self) -> Image.Image | None:
        """Return the next frame, or None when the range is exhausted."""
        if self._proc is None:
            self.open()
        if self._proc is None or self._proc.stdout is None:
            return None
        raw = self._proc.stdout.read(self.frame_bytes)
        if len(raw) < self.frame_bytes:
            # No frame at the very start means the decode itself failed. No
            # frame after a seek merely means the seek landed past the end.
            if self._read == 0 and self._at <= 0.0:
                raise ValueError("ffmpeg decoded no frames" + self._tail())
            return None
        self._read += 1
        return Image.frombytes("RGB", self.size, raw)

    def _tail(self) -> str:
        """Last line of the decode log, for the error message."""
        if self._err is None:
            return ""
        self._err.seek(0)
        message = self._err.read().decode("utf-8", "replace").strip()
        return f": {message.splitlines()[-1]}" if message else ""

    def seek(self, at: float) -> None:
        """Restart the decode at ``at`` seconds, clamped into the clip."""
        self.open(self._clamp(at))

    def close(self) -> None:
        """Kill and reap the decode process."""
        if self._proc is not None:
            try:
                if self._proc.stdout is not None:
                    self._proc.stdout.close()
            except OSError:
                pass
            if self._proc.poll() is None:
                self._proc.kill()
            self._proc.wait()
            self._proc = None
        if self._err is not None:
            self._err.close()
            self._err = None

    def __enter__(self) -> "Player":
        self.open()
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def frames(
    path: str | Path,
    info: VideoInfo,
    size: tuple[int, int],
    fps: float | None = None,
    start: float = 0.0,
    end: float | None = None,
    ffmpeg: str = "ffmpeg",
) -> Iterator[Image.Image]:
    """Yield RGB frames, already scaled to ``size`` and resampled to ``fps``."""
    with Player(path, info, size, fps=fps, start=start, end=end, ffmpeg=ffmpeg) as player:
        while True:
            frame = player.read()
            if frame is None:
                return
            yield frame


SEEK_STEP = 5.0
# Speed keys move in whole multiples and clean fractions, nothing in between.
SPEED_RUNGS = (0.25, 0.5, 1.0, 2.0, 4.0)
PAUSE_SLEEP = 0.02


def speed_rung(speed: float) -> int:
    """Index of the rung closest to ``speed``."""
    return min(range(len(SPEED_RUNGS)), key=lambda i: abs(SPEED_RUNGS[i] - speed))


def step_speed(speed: float, faster: bool) -> float:
    """Move one rung up or down, stopping at 4x and at 1/4x."""
    index = speed_rung(speed) + (1 if faster else -1)
    return SPEED_RUNGS[max(0, min(len(SPEED_RUNGS) - 1, index))]


def play(
    player,
    render: Callable[[object], str],
    fps: float,
    stream: TextIO | None = None,
    speed: float = 1.0,
    keys=None,
    loop: int = 1,
    start: float = 0.0,
) -> PlayStats:
    """Draw frames in place at ``fps`` until the source or the user stops.

    ``player`` supplies ``read``, ``seek``, ``position`` and ``close``.
    ``keys`` supplies ``poll`` returning 'pause', 'quit', 'faster', 'slower',
    'left', or 'right', or None. A frame more than ``LATE_FRAMES`` intervals
    behind is dropped rather than drawn.
    """
    out = stream if stream is not None else sys.stdout
    if out is None:
        raise ValueError("no output stream")
    started = time.monotonic()
    total = shown = dropped = 0
    remaining = max(1, int(loop))
    paused = False

    player.open(start)
    next_at = time.monotonic()
    out.write(CLEAR_SCREEN + HOME + HIDE_CURSOR)
    out.flush()
    try:
        while True:
            action = keys.poll() if keys is not None else None
            if action == "quit":
                break
            if action == "pause":
                paused = not paused
                next_at = time.monotonic()
            elif action == "faster":
                speed = step_speed(speed, faster=True)
                next_at = time.monotonic()
            elif action == "slower":
                speed = step_speed(speed, faster=False)
                next_at = time.monotonic()
            elif action in {"left", "right"}:
                target = player.position + (SEEK_STEP if action == "right" else -SEEK_STEP)
                player.seek(max(0.0, target))
                next_at = time.monotonic()
            if paused:
                time.sleep(PAUSE_SLEEP)
                continue

            frame = player.read()
            if frame is None:
                remaining -= 1
                if remaining > 0:
                    player.seek(start)
                    next_at = time.monotonic()
                    continue
                break

            total += 1
            interval = 1.0 / max(float(fps) * speed, 1e-6)
            next_at += interval
            if time.monotonic() - next_at > LATE_FRAMES * interval:
                dropped += 1
            else:
                out.write(HOME + render(frame))
                out.flush()
                shown += 1
            delay = next_at - time.monotonic()
            if delay > 0:
                time.sleep(delay)
    except KeyboardInterrupt:
        pass
    finally:
        player.close()
        try:
            out.write(SHOW_CURSOR + "\n")
            out.flush()
        except (KeyboardInterrupt, OSError, ValueError):
            # A dead or interrupted console must not mask the exit path.
            pass

    return PlayStats(
        frames=total, shown=shown, dropped=dropped,
        elapsed=time.monotonic() - started,
    )
