"""Encode raster frames to a video file through ffmpeg.

Frames reach ffmpeg on stdin as raw RGB, so no frame files touch the disk.
The container follows the output extension. ``codec`` may name any encoder
that ``ffmpeg -encoders`` lists, and only the options that encoder accepts are
passed to it.
"""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path
from typing import IO

# Extension -> (codec, pixel format). These are the choices ffmpeg makes for
# the container anyway; naming them keeps the result stable across builds and
# tells us which options the encoder accepts.
CONTAINERS: dict[str, tuple[str, str]] = {
    ".mp4": ("libx264", "yuv420p"),
    ".m4v": ("libx264", "yuv420p"),
    ".mov": ("libx264", "yuv420p"),
    ".mkv": ("libx264", "yuv420p"),
    ".ts": ("libx264", "yuv420p"),
    ".webm": ("libvpx-vp9", "yuv420p"),
    ".avi": ("mpeg4", "yuv420p"),
    ".gif": ("gif", "rgb8"),
}

# Encoders that read -crf and -preset. Sending either to a codec that does not
# know it makes ffmpeg refuse to start.
CRF_CODECS = frozenset(
    {"libx264", "libx265", "libvpx", "libvpx-vp9", "libaom-av1", "libsvtav1"}
)
PRESET_CODECS = frozenset({"libx264", "libx265", "libsvtav1"})

# Pixel formats whose encoders require both dimensions to be even.
EVEN_FORMATS = frozenset({"yuv420p", "yuvj420p", "nv12", "yuv422p"})

# Containers that accept the source audio track unchanged. WebM cannot hold
# AAC, so it gets Opus instead.
AUDIO_COPY_EXTS = frozenset({".mp4", ".m4v", ".mov", ".mkv", ".ts", ".avi"})

_ENCODERS: dict[str, frozenset[str]] = {}


def defaults_for(path: Path) -> tuple[str | None, str | None]:
    """Codec and pixel format for an extension, or (None, None) when unknown."""
    return CONTAINERS.get(path.suffix.lower(), (None, None))


def encoders(ffmpeg: str) -> frozenset[str]:
    """Names ffmpeg reports for video encoders, cached per binary."""
    if ffmpeg not in _ENCODERS:
        try:
            got = subprocess.run(
                [ffmpeg, "-hide_banner", "-encoders"],
                capture_output=True, text=True, check=True,
            )
        except (OSError, subprocess.CalledProcessError) as exc:
            raise ValueError(f"cannot run ffmpeg at '{ffmpeg}': {exc}") from exc
        names = set()
        for line in got.stdout.splitlines():
            parts = line.split()
            if len(parts) >= 2 and parts[0].startswith("V"):
                names.add(parts[1])
        _ENCODERS[ffmpeg] = frozenset(names)
    return _ENCODERS[ffmpeg]


def check_codec(ffmpeg: str, codec: str) -> None:
    """Fail early when ffmpeg has no such encoder."""
    known = encoders(ffmpeg)
    if codec not in known:
        raise ValueError(
            f"ffmpeg has no encoder named '{codec}' (try --codec libx264, "
            f"libx265, libvpx-vp9, or run '{ffmpeg} -encoders')"
        )


def _number(value: float) -> str:
    """Format a rate without a trailing .0, so 24.0 becomes 24."""
    return f"{float(value):g}"


class Encoder:
    """Writes raw RGB frames to one ffmpeg process.

    ``size`` is the raster size and must stay constant. ``audio`` is
    ``(source, start)`` and is muxed by copy, or by Opus re-encode when the
    container cannot hold the source codec.
    """

    def __init__(
        self,
        path: Path,
        size: tuple[int, int],
        fps: float,
        *,
        ffmpeg: str = "ffmpeg",
        codec: str | None = None,
        crf: float | None = 20.0,
        bitrate: str | None = None,
        preset: str | None = "medium",
        pix_fmt: str | None = None,
        audio: tuple[Path, float] | None = None,
        force: bool = False,
    ) -> None:
        self.path = Path(path)
        self.size = (int(size[0]), int(size[1]))
        self.fps = float(fps)
        self.ffmpeg = ffmpeg
        self.force = force
        self.frames = 0
        default_codec, default_fmt = defaults_for(self.path)
        self.codec = codec if codec is not None else default_codec
        self.pix_fmt = pix_fmt if pix_fmt is not None else default_fmt
        # CRF and bitrate are alternatives; a caller that set a bitrate does
        # not want a quality target fighting it.
        self.crf = None if bitrate is not None else crf
        self.bitrate = bitrate
        self.preset = preset
        self.audio = audio
        self._proc: subprocess.Popen | None = None
        self._err: IO[bytes] | None = None

    # -- command ---------------------------------------------------------

    @property
    def _pads(self) -> bool:
        """True when an odd dimension would make the encoder refuse."""
        if self.pix_fmt not in EVEN_FORMATS:
            return False
        w, h = self.size
        return bool(w % 2 or h % 2)

    def command(self) -> list[str]:
        """The full ffmpeg argument list."""
        w, h = self.size
        cmd = [self.ffmpeg, "-hide_banner", "-nostdin", "-loglevel", "error"]
        if self.force:
            cmd.append("-y")
        cmd += [
            "-f", "rawvideo",
            "-pix_fmt", "rgb24",
            "-s", f"{w}x{h}",
            "-framerate", _number(self.fps),
            "-i", "-",
        ]
        if self.audio is not None:
            source, start = self.audio
            if start > 0:
                cmd += ["-ss", _number(start)]
            cmd += ["-i", str(source)]
        cmd += ["-map", "0:v:0"]
        if self.codec is not None:
            cmd += ["-c:v", self.codec]
        if self.crf is not None and (self.codec is None or self.codec in CRF_CODECS):
            cmd += ["-crf", _number(self.crf)]
        if self.bitrate is not None:
            cmd += ["-b:v", self.bitrate]
        if (
            self.preset is not None
            and self.codec is not None
            and self.codec in PRESET_CODECS
        ):
            cmd += ["-preset", str(self.preset)]
        if self.pix_fmt is not None:
            cmd += ["-pix_fmt", self.pix_fmt]
        if self._pads:
            cmd += ["-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2"]
        if self.audio is not None:
            cmd += ["-map", "1:a:0?"]
            if self.path.suffix.lower() in AUDIO_COPY_EXTS:
                cmd += ["-c:a", "copy"]
            else:
                cmd += ["-c:a", "libopus"]
            cmd.append("-shortest")
        cmd.append(str(self.path))
        return cmd

    # -- process ---------------------------------------------------------

    def open(self) -> "Encoder":
        """Start ffmpeg and create the output directory."""
        if self.path.exists() and not self.force:
            raise ValueError(
                f"output exists: {self.path} (pass --output-force to replace it)"
            )
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._err = tempfile.TemporaryFile()
        try:
            self._proc = subprocess.Popen(
                self.command(),
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=self._err,
            )
        except OSError as exc:
            self._err.close()
            self._err = None
            raise ValueError(f"cannot start ffmpeg at '{self.ffmpeg}': {exc}") from exc
        return self

    def write(self, raw: bytes) -> None:
        """Send one frame of packed RGB bytes."""
        if self._proc is None or self._proc.stdin is None:
            raise ValueError("encoder is not open")
        want = self.size[0] * self.size[1] * 3
        if len(raw) != want:
            raise ValueError(f"frame is {len(raw)} bytes, expected {want}")
        try:
            self._proc.stdin.write(raw)
        except BrokenPipeError:
            raise ValueError("ffmpeg stopped reading" + self._error_tail()) from None
        self.frames += 1

    def _error_tail(self) -> str:
        """Whatever ffmpeg wrote to stderr, trimmed for an error message."""
        if self._err is None:
            return ""
        self._err.seek(0)
        text = self._err.read().decode("utf-8", "replace").strip()
        if not text:
            return ""
        lines = text.splitlines()[-3:]
        return "\n" + "\n".join(lines)

    def close(self) -> None:
        """Finish the file and raise if ffmpeg rejected it."""
        if self._proc is None:
            return
        proc, self._proc = self._proc, None
        try:
            if proc.stdin is not None:
                try:
                    proc.stdin.close()
                except BrokenPipeError:
                    # ffmpeg exited first; wait() reports why below.
                    pass
            code = proc.wait()
            tail = self._error_tail()
        finally:
            if self._err is not None:
                self._err.close()
                self._err = None
        if code != 0:
            raise ValueError(f"ffmpeg failed with code {code}{tail}")

    def abort(self) -> None:
        """Stop early and leave no half-written process behind."""
        if self._proc is None:
            return
        proc, self._proc = self._proc, None
        if proc.stdin is not None:
            try:
                proc.stdin.close()
            except OSError:
                pass
        proc.kill()
        proc.wait()
        if self._err is not None:
            self._err.close()
            self._err = None

    def __enter__(self) -> "Encoder":
        return self.open()

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc_type is None:
            self.close()
        else:
            self.abort()
