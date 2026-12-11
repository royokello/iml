"""Render an image as ASCII art: letters, half blocks, or braille dots."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from utils.ascii.ansi import to_text
from utils.ascii.glyphs import DEFAULT_RAMP, STYLE_CELLS
from utils.ascii.options import color_mode
from utils.ascii.raster import parse_bg, to_image
from utils.ascii.render import load_image, render

TEXT_EXTS = {".txt"}
IMAGE_EXTS = {".png", ".bmp", ".webp", ".jpg", ".jpeg"}


class _OnePath(argparse.Action):
    """Accept one output path. A second -o is an error, not a silent replace."""

    def __call__(self, parser, namespace, values, option_string=None):
        if getattr(namespace, self.dest, None) is not None:
            parser.error(
                f"{option_string} takes one path (use --save-text for the text file)"
            )
        setattr(namespace, self.dest, values)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Render an image as ASCII art (letters, half blocks, or braille dots)."
    )
    p.add_argument("-i", "--input", required=True, type=Path, help="Input image.")
    p.add_argument(
        "-o",
        "--output",
        action=_OnePath,
        default=None,
        type=Path,
        metavar="PATH",
        help="Output file: an image (.png, .jpg, .bmp, .webp) or a .txt. One "
        "path only. Default: write the text to stdout.",
    )
    p.add_argument(
        "--save-text",
        action="store_true",
        help="Also write a .txt beside --output, with the same stem. Color "
        "escapes are kept, so 'cat' redraws the picture in a terminal.",
    )
    p.add_argument(
        "--style",
        choices=sorted(STYLE_CELLS),
        default="dots",
        help="Glyph style. dots is 2x4 braille. Default: dots.",
    )
    p.add_argument(
        "--res",
        type=int,
        default=128,
        help="Characters on the shortest image side. The other side keeps the "
        "image aspect. Default: 128.",
    )
    p.add_argument(
        "--ramp",
        default=DEFAULT_RAMP,
        help="Letter ramp, sparse to dense. Reordered by measured glyph ink. "
        "Default: %(default)r.",
    )
    p.add_argument("--invert", action="store_true", help="Swap ink and background.")
    p.add_argument(
        "--threshold",
        default="auto",
        metavar="CUT",
        help="Dot/block cutoff from 0 to 1, or 'auto' for an Otsu cut. Ignored "
        "when dithering. Default: auto.",
    )
    p.add_argument(
        "--dither",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Error diffusion: Atkinson for dots, Floyd-Steinberg elsewhere. "
        "Default: on.",
    )
    p.add_argument(
        "--contrast",
        choices=["auto", "none"],
        default="auto",
        help="auto stretches the 1st-99th percentile tone range first. "
        "Default: auto.",
    )
    p.add_argument(
        "--gamma", type=float, default=1.0, help="Mid-tone gamma. Values above 1 darken."
    )
    p.add_argument(
        "--color",
        default="none",
        metavar="PALETTE",
        help="none/mono emits glyphs only. truecolor/ansi uses the source "
        "colour. A named ramp (gray, red, green, blue, amber, sepia, "
        "blueprint) or '#rrggbb' / '#rrggbb:#rrggbb' tints the tone. Quote "
        "hex in PowerShell. Default: none.",
    )
    p.add_argument(
        "--color-bg",
        action="store_true",
        help="Fill each cell with color behind the glyphs (dots and letters). "
        "Needs --color. Blocks always fill.",
    )
    p.add_argument(
        "--cell-aspect",
        type=float,
        default=2.0,
        help="Character cell height divided by width. Default: 2.0.",
    )
    p.add_argument(
        "--cell-px", type=int, default=8, help="Raster cell width in pixels. Default: 8."
    )
    p.add_argument("--font", type=Path, default=None, help="TrueType font for letters.")
    p.add_argument(
        "--bg-color",
        default="white",
        metavar="COLOR",
        help="Raster canvas color: white, black, #rrggbb, or transparent. "
        "Mono ink flips to contrast with it. Default: white.",
    )
    return p


def _paper(args: argparse.Namespace) -> float:
    """Canvas brightness for gray ink: 0 for a terminal, else the canvas."""
    if args.output is None or args.output.suffix.lower() not in IMAGE_EXTS:
        return 0.0
    bg = parse_bg(args.bg_color)
    if bg is None:
        return 1.0
    return (0.299 * bg[0] + 0.587 * bg[1] + 0.114 * bg[2]) / 255.0


def _write_output(grid, out: Path, args: argparse.Namespace) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    ext = out.suffix.lower()
    color = color_mode(args.color)[0] != "none"
    if ext in TEXT_EXTS:
        out.write_text(to_text(grid, color=color), encoding="utf-8")
    elif ext in IMAGE_EXTS:
        img = to_image(
            grid,
            cell_px=args.cell_px,
            color=color,
            bg_color=args.bg_color,
            font_path=args.font,
        )
        if ext in {".jpg", ".jpeg"}:
            img = img.convert("RGB")
        img.save(out)
    else:
        sys.exit(f"ERROR: unsupported output extension '{ext}' (use .txt or an image)")


def _threshold(args: argparse.Namespace) -> float | None:
    """Parse --threshold: 'auto' maps to None."""
    raw = str(args.threshold).strip().lower()
    if raw == "auto":
        return None
    try:
        value = float(raw)
    except ValueError:
        sys.exit(f"ERROR: --threshold must be a number or 'auto', got {args.threshold!r}")
    if not 0.0 <= value <= 1.0:
        sys.exit("ERROR: --threshold must be between 0 and 1")
    return value


def _dither(args: argparse.Namespace) -> bool:
    """Dithering is on unless the caller turns it off."""
    if args.dither is not None:
        return bool(args.dither)
    return True


def main() -> None:
    args = build_parser().parse_args()
    try:
        parse_bg(args.bg_color)
    except ValueError as exc:
        sys.exit(f"ERROR: {exc}")
    if not args.input.is_file():
        sys.exit(f"ERROR: input is not a file: {args.input}")

    try:
        kind, palette = color_mode(args.color)
    except ValueError as exc:
        sys.exit(f"ERROR: {exc}")
    if args.color_bg and kind == "none":
        sys.exit("ERROR: --color-bg needs --color")
    try:
        image = load_image(args.input)
    except Exception as exc:
        sys.exit(f"ERROR: cannot read image {args.input}: {exc}")

    try:
        grid = render(
            image,
            style=args.style,
            res=args.res,
            ramp=args.ramp,
            invert=args.invert,
            threshold=_threshold(args),
            dither=_dither(args),
            gamma=args.gamma,
            color=kind == "source",
            bg_fill=args.color_bg,
            cell_aspect=args.cell_aspect,
            palette=palette,
            paper=_paper(args),
            contrast=args.contrast,
        )
    except ValueError as exc:
        sys.exit(f"ERROR: {exc}")

    if args.output is None:
        if args.save_text:
            sys.exit("ERROR: --save-text needs --output to say where the text goes")
        if hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(encoding="utf-8")
        sys.stdout.write(to_text(grid, color=kind != "none"))
        return

    if args.save_text and args.output.suffix.lower() in TEXT_EXTS:
        sys.exit("ERROR: --save-text would write the same .txt twice")

    _write_output(grid, args.output, args)
    print(f"{grid.cols}x{grid.rows} {args.style} -> {args.output}")
    if args.save_text:
        text_path = args.output.with_suffix(".txt")
        _write_output(grid, text_path, args)
        print(f"text -> {text_path}")


if __name__ == "__main__":
    main()
