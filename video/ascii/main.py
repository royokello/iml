"""Play a video as ASCII art in the terminal."""

from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path
from typing import Callable

from utils.ascii.ansi import enable_ansi, to_text
from utils.ascii.encode import Encoder, check_codec
from utils.ascii.glyphs import DEFAULT_RAMP, STYLE_CELLS
from utils.ascii.keys import open_keys
from utils.ascii.options import color_mode, dither_enabled, parse_threshold
from utils.ascii.palette import Palette
from utils.ascii.raster import parse_bg, to_image
from utils.ascii.render import render
from utils.ascii.video import (
    VideoInfo,
    fit_res,
    frame_size,
    play,
    probe,
    Player,
)

# Sanity ceiling only. Rendering is fast enough at normal sizes that a
# quality-driven cap just throws motion away; a slow setting reports its
# real rate through --stats instead of being pre-throttled.
MAX_FPS = 60.0
DEFAULT_RES = 64
DEFAULT_CELL_PX = 8
DEFAULT_CRF = 20.0
DEFAULT_CANVAS = "black"

# Flags that only make sense with --output. A playback run that sets one is a
# mistake, so it fails instead of quietly doing nothing.
ENCODE_ONLY = {
    "codec": None,
    "crf": None,
    "bitrate": None,
    "preset": "medium",
    "pix_fmt": None,
    "cell_px": DEFAULT_CELL_PX,
    "font": None,
    "bg_color": None,
    "audio": False,
    "output_force": False,
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Play a video as ASCII art in the terminal. Frames are decoded with "
            "ffmpeg and drawn in place. Nothing is written to disk."
        )
    )
    parser.add_argument("-i", "--input", required=True, type=Path, help="Input video.")
    parser.add_argument(
        "--res", type=int, default=DEFAULT_RES,
        help=f"Character lines on the shortest side. Default: {DEFAULT_RES}.",
    )
    parser.add_argument(
        "--fps", type=float, default=None,
        help=f"Frames per second to draw. Default: the source rate, up to {MAX_FPS:g}.",
    )
    parser.add_argument(
        "--speed", type=float, default=1.0,
        help="Start speed factor. The +/- keys step 1/4, 1/2, 1, 2, and 4. "
        "Default: 1.0.",
    )
    parser.add_argument("--start", type=float, default=0.0, help="Start time in seconds.")
    parser.add_argument("--end", type=float, default=None, help="Stop time in seconds.")
    parser.add_argument(
        "--loop", type=int, default=1, help="How many times to play. Default: 1."
    )
    parser.add_argument(
        "--fit", action="store_true",
        help="Lower --res until the grid fits the terminal window.",
    )
    parser.add_argument(
        "--stats", action="store_true", help="Print the achieved rate after playback."
    )
    parser.add_argument(
        "--no-keys", action="store_true",
        help="Ignore the keyboard. Keys are already off when stdout is not a terminal.",
    )
    parser.add_argument(
        "--style", choices=sorted(STYLE_CELLS), default="dots",
        help="Glyph style. Default: dots.",
    )
    parser.add_argument(
        "--ramp", default=DEFAULT_RAMP,
        help="Letter ramp, sparse to dense. Default: %(default)r.",
    )
    parser.add_argument("--invert", action="store_true", help="Swap ink and background.")
    parser.add_argument(
        "--threshold", default="auto", metavar="CUT",
        help="Dot/block cutoff from 0 to 1, or 'auto'. Ignored when dithering.",
    )
    parser.add_argument(
        "--dither", action=argparse.BooleanOptionalAction, default=None,
        help="Dithering. Default: on.",
    )
    parser.add_argument(
        "--dither-method", choices=["auto", "atkinson", "fs", "ordered", "noise"],
        default="ordered",
        help="ordered (Bayer) is vectorised and keeps real-time speed; noise is "
        "a fixed random threshold map with no screen pattern; atkinson and fs "
        "diffuse the error and are slow. auto follows the style default. "
        "Default: ordered.",
    )
    parser.add_argument(
        "--contrast", choices=["auto", "none"], default="auto",
        help="auto stretches the tone range first. Default: auto.",
    )
    parser.add_argument(
        "--gamma", type=float, default=1.0, help="Mid-tone gamma. Above 1 darkens."
    )
    parser.add_argument(
        "--color", default="none", metavar="PALETTE",
        help="none/mono emits glyphs only, truecolor/ansi uses the source "
        "colour, and a named ramp (gray, red, green, blue, amber, sepia, "
        "blueprint) or '#rrggbb' / '#rrggbb:#rrggbb' tints the tone. Quote "
        "hex in PowerShell. Default: none.",
    )
    parser.add_argument(
        "--color-bg", action="store_true",
        help="Fill each cell with color behind the glyphs.",
    )
    parser.add_argument(
        "--cell-aspect", type=float, default=2.0,
        help="Character cell height divided by width. Default: 2.0.",
    )
    parser.add_argument(
        "-o", "--output", type=Path, default=None, metavar="PATH",
        help="Write a video file instead of playing. The extension picks the "
        "container. Default: play in the terminal.",
    )
    parser.add_argument(
        "--codec", default=None, metavar="NAME",
        help="Encoder from 'ffmpeg -encoders', e.g. libx264 or libx265. "
        "Default: chosen from the output extension.",
    )
    parser.add_argument(
        "--crf", type=float, default=None,
        help=f"Quality target for encoders that take one; lower is better and "
        f"bigger. Default: {DEFAULT_CRF:g}.",
    )
    parser.add_argument(
        "--bitrate", default=None, metavar="RATE",
        help="Target bitrate, e.g. 8M. Replaces --crf.",
    )
    parser.add_argument(
        "--preset", default="medium",
        help="Encoder preset for x264 and x265. Default: medium.",
    )
    parser.add_argument(
        "--pix-fmt", default=None, metavar="FMT",
        help="Pixel format, e.g. yuv420p or rgb24. Default: from the extension.",
    )
    parser.add_argument(
        "--cell-px", type=int, default=DEFAULT_CELL_PX,
        help=f"Cell width in pixels with --output. Default: {DEFAULT_CELL_PX}, "
        f"so each cell is {DEFAULT_CELL_PX}x{DEFAULT_CELL_PX * 2}.",
    )
    parser.add_argument(
        "--font", type=Path, default=None,
        help="TrueType font for letters. Dots and blocks are drawn as geometry.",
    )
    parser.add_argument(
        "--bg-color", default=None, metavar="COLOR",
        help=f"Canvas color with --output: black, white, #rrggbb, or "
        f"transparent. Default: {DEFAULT_CANVAS}.",
    )
    parser.add_argument(
        "--audio", action="store_true",
        help="Mux the source audio into --output. Default: silent.",
    )
    parser.add_argument(
        "--output-force", action="store_true",
        help="Replace the output file if it already exists.",
    )
    parser.add_argument(
        "--ffmpeg", default="ffmpeg", help="ffmpeg executable or path. Default: ffmpeg."
    )
    parser.add_argument(
        "--ffprobe", default=None,
        help="ffprobe executable or path. Default: beside --ffmpeg, else on PATH.",
    )
    return parser


def _ffprobe_path(explicit: str | None, ffmpeg: str) -> str:
    """Use --ffprobe, else the ffprobe next to --ffmpeg, else PATH."""
    if explicit:
        return explicit
    candidate = Path(ffmpeg)
    if candidate.is_absolute() or candidate.parent != Path("."):
        return str(candidate.with_name("ffprobe" + candidate.suffix))
    return "ffprobe"


def _dither_value(args: argparse.Namespace) -> bool | str:
    """False when dithering is off, else the method name (True for auto)."""
    if not dither_enabled(args.dither):
        return False
    return True if args.dither_method == "auto" else args.dither_method


def _out_fps(args: argparse.Namespace, info: VideoInfo) -> float:
    if args.fps:
        return max(0.1, float(args.fps))
    return min(info.fps, MAX_FPS)


def _renderer(args: argparse.Namespace, mode: tuple[str, Palette | None],
              res: int, cut: float | None, dither: bool | str,
              paper: float = 0.0) -> Callable[[object], str]:
    """Return a function that turns one decoded image into ANSI text."""
    kind, palette = mode

    def one(frame) -> str:
        grid = render(
            frame,
            style=args.style,
            res=res,
            ramp=args.ramp,
            invert=args.invert,
            threshold=cut,
            dither=dither,
            gamma=args.gamma,
            color=kind == "source",
            bg_fill=args.color_bg,
            cell_aspect=args.cell_aspect,
            palette=palette,
            paper=paper,
            contrast=args.contrast,
        )
        return to_text(grid, color=kind != "none")

    return one


def _paper_for(args: argparse.Namespace) -> float:
    """Canvas brightness, so ink polarity matches the file's background."""
    bg = parse_bg(args.bg_color or DEFAULT_CANVAS)
    if bg is None:
        return 1.0
    return (0.299 * bg[0] + 0.587 * bg[1] + 0.114 * bg[2]) / 255.0


def _check_encode_args(args: argparse.Namespace) -> None:
    """Reject flags that would have no effect, before any decode starts."""
    if args.output is None:
        for name, default in ENCODE_ONLY.items():
            if getattr(args, name) != default:
                raise ValueError(f"--{name.replace('_', '-')} only applies with --output")
        return
    if args.fit:
        raise ValueError("--fit does not apply with --output")
    if float(args.speed) != 1.0:
        raise ValueError("--speed does not apply with --output")
    if int(args.loop) != 1:
        raise ValueError("--loop does not apply with --output")
    if args.cell_px < 2:
        raise ValueError("--cell-px must be at least 2")
    if args.crf is not None and args.bitrate is not None:
        raise ValueError("use either --crf or --bitrate, not both")
    parse_bg(args.bg_color or DEFAULT_CANVAS)
    if args.codec is not None:
        check_codec(args.ffmpeg, args.codec)


def _encode(
    args: argparse.Namespace,
    mode: tuple[str, Palette | None],
    res: int,
    shape: tuple[int, int],
    cut: float | None,
    dither: bool | str,
    info: VideoInfo,
    fps: float,
) -> None:
    """Render every frame to a raster and stream it into ffmpeg."""
    kind, palette = mode
    color = kind != "none"
    canvas = args.bg_color or DEFAULT_CANVAS
    paper = _paper_for(args)
    span = info.duration if args.end is None else min(args.end, info.duration)
    total = max(1, int(round(max(0.0, span - args.start) * fps)))
    steps = max(1, total // 20)

    player = Player(
        args.input, info, shape, fps=fps, start=args.start, end=args.end,
        ffmpeg=args.ffmpeg,
    )
    encoder: Encoder | None = None
    grid = None
    started = time.monotonic()
    try:
        while True:
            frame = player.read()
            if frame is None:
                break
            grid = render(
                frame,
                style=args.style,
                res=res,
                ramp=args.ramp,
                invert=args.invert,
                threshold=cut,
                dither=dither,
                gamma=args.gamma,
                color=color,
                bg_fill=args.color_bg,
                cell_aspect=args.cell_aspect,
                palette=palette,
                paper=paper,
                contrast=args.contrast,
            )
            image = to_image(
                grid,
                cell_px=args.cell_px,
                color=color,
                bg_color=canvas,
                font_path=args.font,
            )
            if encoder is None:
                encoder = Encoder(
                    args.output,
                    image.size,
                    fps,
                    ffmpeg=args.ffmpeg,
                    codec=args.codec,
                    crf=DEFAULT_CRF if args.crf is None else args.crf,
                    bitrate=args.bitrate,
                    preset=args.preset,
                    pix_fmt=args.pix_fmt,
                    audio=(args.input, args.start) if args.audio else None,
                    force=args.output_force,
                )
                encoder.open()
                if args.stats:
                    print(
                        f"{image.size[0]}x{image.size[1]} px, {grid.cols}x{grid.rows} "
                        f"cells, {fps:g} fps -> {args.output}",
                        file=sys.stderr,
                    )
            encoder.write(image.convert("RGB").tobytes())
            if args.stats and encoder.frames % steps == 0:
                print(
                    f"\r  {encoder.frames}/{total} frames",
                    end="", file=sys.stderr, flush=True,
                )
    except BaseException:
        if encoder is not None:
            encoder.abort()
        raise
    finally:
        player.close()

    if encoder is None or grid is None:
        raise ValueError("no frames were decoded from the input")
    encoder.close()
    elapsed = time.monotonic() - started
    if args.stats:
        print(f"\r  {encoder.frames}/{total} frames", file=sys.stderr)
        rate = encoder.frames / elapsed if elapsed > 0 else 0.0
        print(
            f"wrote {encoder.frames} frames in {elapsed:.1f}s, {rate:.1f} fps",
            file=sys.stderr,
        )
    print(f"{grid.cols}x{grid.rows} {args.style} -> {args.output}")


def main() -> None:
    args = build_parser().parse_args()
    if not args.input.is_file():
        sys.exit(f"ERROR: input is not a file: {args.input}")
    try:
        cut = parse_threshold(args.threshold)
    except ValueError as exc:
        sys.exit(f"ERROR: {exc}")
    if args.res < 1:
        sys.exit("ERROR: --res must be at least 1")
    if args.loop < 1:
        sys.exit("ERROR: --loop must be at least 1")
    if args.speed <= 0:
        sys.exit("ERROR: --speed must be positive")
    try:
        _check_encode_args(args)
    except ValueError as exc:
        sys.exit(f"ERROR: {exc}")

    try:
        mode = color_mode(args.color)
    except ValueError as exc:
        sys.exit(f"ERROR: {exc}")
    if args.color_bg and mode[0] == "none":
        sys.exit("ERROR: --color-bg needs --color")
    ffprobe = _ffprobe_path(args.ffprobe, args.ffmpeg)
    try:
        info = probe(args.input, ffprobe=ffprobe)
    except (ValueError, OSError) as exc:
        sys.exit(f"ERROR: {exc}")

    res = args.res
    if args.fit:
        res = fit_res(info, res, shutil.get_terminal_size(), args.cell_aspect)
    shape = frame_size(info, res, args.style, args.cell_aspect)
    fps = _out_fps(args, info)
    cols, rows = shape[0] // STYLE_CELLS[args.style][0], shape[1] // STYLE_CELLS[args.style][1]

    if args.stats:
        print(
            f"{info.width}x{info.height} {info.fps:g} fps -> {cols}x{rows} cells, "
            f"{fps:g} fps at res {res}",
            file=sys.stderr,
        )

    if args.output is not None:
        try:
            _encode(args, mode, res, shape, cut, _dither_value(args), info, fps)
        except ValueError as exc:
            sys.exit(f"ERROR: {exc}")
        return

    enable_ansi()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    player = Player(
        args.input, info, shape,
        fps=fps, start=args.start, end=args.end, ffmpeg=args.ffmpeg,
    )
    keys = open_keys() if not args.no_keys else None
    try:
        stats = play(
            player,
            render=_renderer(args, mode, res, cut, _dither_value(args)),
            fps=fps,
            speed=args.speed,
            keys=keys,
            loop=args.loop,
            start=args.start,
        )
    except ValueError as exc:
        sys.exit(f"ERROR: {exc}")
    finally:
        if keys is not None:
            keys.close()

    if args.stats:
        print(
            f"shown {stats.shown}/{stats.frames} frames, dropped {stats.dropped}, "
            f"{stats.rate:.1f} fps over {stats.elapsed:.1f}s",
            file=sys.stderr,
        )


if __name__ == "__main__":
    main()
