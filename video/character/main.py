from __future__ import annotations

import argparse
import itertools
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator, Sequence

import numpy as np
from PIL import Image

from video.character.cache import (
    load_reference_cache,
    reference_signature,
    save_reference_cache,
)
from video.character.faces import (
    DEFAULT_THRESHOLD,
    FaceAssignment,
    FaceDetector,
    assign_faces,
)
from video.character.frames import Frame, iter_frames
from video.character.image import (
    content_box,
    crop_region,
    flatten_alpha,
    grid_shape,
    parse_ratio,
    resize_long_side,
)
from video.character.match import Assignment, Box, assign_frame, similarity_map
from video.character.refs import (
    ReferenceGroup,
    load_reference_image,
    parse_reference_list,
    parse_references,
)
from video.character.report import write_preview, write_scores

DEFAULT_ENCODER = "facebook/dinov2-base"
DEFAULT_FACE_MODELS = "data/models/opencv-face"
VIDEO_EXTS: frozenset[str] = frozenset(
    {".mp4", ".mkv", ".webm", ".mov", ".avi", ".m4v"}
)
MIN_SIZE = 28

__all__ = [
    "DEFAULT_ENCODER",
    "DEFAULT_FACE_MODELS",
    "Options",
    "build_parser",
    "main",
    "options_from_args",
    "run",
]


@dataclass(frozen=True)
class Options:
    input: Path
    output: Path
    ref_entries: tuple[str, ...] = ()
    ref_lists: tuple[str, ...] = ()
    name: str = "character"
    fps: float = 2.0
    matcher: str = "faces"
    encoder: str = DEFAULT_ENCODER
    face_models: str = DEFAULT_FACE_MODELS
    device: str | None = None
    precision: str = "fp32"
    batch: int = 4
    frame_size: int = 518
    ref_size: int = 336
    heat: float = 0.40
    min_area: float = 0.02
    max_blobs: int = 4
    threshold: float = DEFAULT_THRESHOLD
    preview: int = 20
    limit: int | None = None
    clean: bool = False
    crop_face: bool = False
    crop_scale: float = 2.5
    crop_ratio: float = 1.0
    dry_run: bool = False,


def _positive_float(value: str) -> float:
    number = float(value)
    if number <= 0:
        raise argparse.ArgumentTypeError(f"must be > 0, got {value}")
    return number


def _positive_int(value: str) -> int:
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError(f"must be > 0, got {value}")
    return number


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="video.character",
        description=(
            "Group the frames of a video into one folder per character, "
            "using reference crops per character."
        ),
    )
    parser.add_argument("-i", "--input", required=True, type=Path, help="Video file or folder of videos.")
    parser.add_argument("-o", "--output", required=True, type=Path, help="Output folder.")
    parser.add_argument(
        "--ref",
        dest="ref_entries",
        action="append",
        default=[],
        metavar="NAME=PATH",
        help="Reference crop for a character. Repeat with the same name for more crops.",
    )
    parser.add_argument(
        "--refs",
        dest="ref_lists",
        nargs="+",
        action="extend",
        default=[],
        metavar="PATH[,PATH...]",
        help="Reference paths, comma-separated or space-separated, optionally quoted. All belong to --name.",
    )
    parser.add_argument(
        "--name",
        default="character",
        help="Character name used for --refs values.",
    )
    parser.add_argument(
        "--matcher",
        choices=("faces", "dinov2"),
        default="faces",
        help="faces uses YuNet+SFace; dinov2 uses patch matching for drawn art.",
    )
    parser.add_argument("--face-models", default=DEFAULT_FACE_MODELS, help="Folder with the YuNet and SFace onnx files.")
    parser.add_argument("--fps", type=_positive_float, default=2.0, help="Frames to sample per second.")
    parser.add_argument("--encoder", default=DEFAULT_ENCODER, help="DINOv2 model id or local snapshot folder.")
    parser.add_argument("--device", default=None, help="cuda, cpu, or omit to prefer cuda.")
    parser.add_argument("--precision", choices=("fp32", "fp16"), default="fp32", help="Encoder precision.")
    parser.add_argument("--batch", type=_positive_int, default=4, help="Frames per encoder pass (dinov2).")
    parser.add_argument("--frame-size", type=int, default=518, help="Frame long side in pixels (dinov2).")
    parser.add_argument("--ref-size", type=int, default=336, help="Reference long side in pixels (dinov2).")
    parser.add_argument("--heat", type=float, default=0.40, help="Heatmap threshold for a region (dinov2).")
    parser.add_argument("--min-area", type=float, default=0.02, help="Minimum region area as a frame fraction (dinov2).")
    parser.add_argument("--max-blobs", type=int, default=4, help="Maximum regions assigned per frame (dinov2).")
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD, help="Minimum cosine score to assign.")
    parser.add_argument("--preview", type=int, default=20, help="Frames per preview sheet.")
    parser.add_argument("--limit", type=int, default=None, help="Process at most this many frames.")
    parser.add_argument("--clean", action="store_true", help="Delete PNGs in the character folders before writing.")
    parser.add_argument("--crop-face", action="store_true", help="Save the matched face crop instead of the full frame.")
    parser.add_argument("--crop-scale", type=float, default=2.5, help="Face crop size as a multiple of the face box, centered on it.")
    parser.add_argument("--crop-ratio", default="1:1", help="Crop aspect as width:height, for example 1:1, 4:5, or 16x9.")
    parser.add_argument("--dry-run", action="store_true", help="Print the plan and stop before matching.")
    return parser


def options_from_args(args: argparse.Namespace) -> Options:
    if not args.ref_entries and not args.ref_lists:
        raise ValueError("pass at least one --ref NAME=PATH or --refs PATH[,PATH]")
    for flag, value in (("--frame-size", args.frame_size), ("--ref-size", args.ref_size)):
        if value < MIN_SIZE or value % 14:
            raise ValueError(f"{flag} must be a multiple of 14 and at least {MIN_SIZE}")
    if not 0.0 <= args.heat <= 1.0:
        raise ValueError("--heat must be between 0 and 1")
    if args.min_area < 0:
        raise ValueError("--min-area must be >= 0")
    if args.max_blobs < 1:
        raise ValueError("--max-blobs must be >= 1")
    if args.preview < 0:
        raise ValueError("--preview must be >= 0")
    if args.limit is not None and args.limit < 1:
        raise ValueError("--limit must be >= 1")
    if args.crop_scale <= 0:
        raise ValueError("--crop-scale must be > 0")
    try:
        crop_ratio = parse_ratio(args.crop_ratio)
    except ValueError as exc:
        raise ValueError(f"--crop-ratio: {exc}") from exc
    return Options(
        input=args.input,
        output=args.output,
        ref_entries=tuple(args.ref_entries),
        ref_lists=tuple(args.ref_lists),
        name=args.name,
        fps=args.fps,
        matcher=args.matcher,
        encoder=args.encoder,
        face_models=args.face_models,
        device=args.device,
        precision=args.precision,
        batch=args.batch,
        frame_size=args.frame_size,
        ref_size=args.ref_size,
        heat=args.heat,
        min_area=args.min_area,
        max_blobs=args.max_blobs,
        threshold=args.threshold,
        preview=args.preview,
        limit=args.limit,
        clean=args.clean,
        crop_face=args.crop_face,
        crop_scale=args.crop_scale,
        crop_ratio=crop_ratio,
        dry_run=args.dry_run,
    )


def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "_", text).strip("_") or "encoder"


def _videos(input_path: Path) -> list[Path]:
    if input_path.is_file():
        return [input_path]
    return sorted(
        path
        for path in input_path.iterdir()
        if path.is_file() and path.suffix.lower() in VIDEO_EXTS
    )


def _chunks(items: Iterable[Frame], size: int) -> Iterator[list[Frame]]:
    chunk: list[Frame] = []
    for item in items:
        chunk.append(item)
        if len(chunk) == size:
            yield chunk
            chunk = []
    if chunk:
        yield chunk


def _row(frame: Frame, character: str, score: float, margin: float, box: str, file: str) -> dict[str, object]:
    return {
        "frame": frame.index,
        "second": round(frame.second, 3),
        "character": character,
        "score": round(score, 4),
        "margin": round(margin, 4),
        "box": box,
        "file": file,
    }


def _clean_folders(output: Path, names: Sequence[str]) -> None:
    for name in names:
        folder = output / name
        if not folder.is_dir():
            continue
        for path in folder.glob("*.png"):
            path.unlink()


def _stem(video: Path, frame: Frame, video_count: int) -> str:
    if video_count > 1:
        return f"{video.stem}_{frame.index:06d}"
    return f"{frame.index:06d}"


def _record_frame(
    frame: Frame,
    assignments: Sequence[Assignment | FaceAssignment],
    output: Path,
    stem: str,
    *,
    crop_face: bool = False,
    crop_scale: float = 2.5,
    crop_ratio: float = 1.0,
) -> list[dict[str, object]]:
    if not assignments:
        return [_row(frame, "none", 0.0, 0.0, "", "")]
    rows: list[dict[str, object]] = []
    saved: set[str] = set()
    frame_w, frame_h = frame.image.size
    multiple = len(assignments) > 1
    for index, assignment in enumerate(assignments):
        name = assignment.character
        destination_dir = output / name
        destination_dir.mkdir(parents=True, exist_ok=True)
        box = assignment.box
        if crop_face:
            content = content_box(frame.image)
            x0, y0, x1, y1 = crop_region(
                (box.x0, box.y0, box.x1, box.y1),
                crop_scale,
                crop_ratio,
                content,
            )
            suffix = f"_f{index}" if multiple else ""
            destination = destination_dir / f"{stem}{suffix}.png"
            frame.image.crop((x0, y0, x1, y1)).save(destination, format="PNG")
            box = Box(x0, y0, x1, y1)
        else:
            destination = destination_dir / f"{stem}.png"
            if name not in saved:
                frame.image.save(destination, format="PNG")
                saved.add(name)
        rows.append(
            _row(
                frame,
                name,
                assignment.score,
                assignment.margin,
                f"{box.x0},{box.y0},{box.x1},{box.y1}",
                destination.relative_to(output).as_posix(),
            )
        )
    return rows


def _group_patches(
    groups: Sequence[ReferenceGroup],
    arrays: dict[str, np.ndarray],
) -> dict[str, list[np.ndarray]]:
    return {
        group.name: [
            arrays[f"{group.name}.{index}"] for index in range(len(group.paths))
        ]
        for group in groups
    }


def _write_outputs(
    output: Path,
    rows: Sequence[dict[str, object]],
    groups: Sequence[ReferenceGroup],
    preview: int,
    processed: int,
) -> int:
    write_scores(output / "_scores.csv", rows)
    for group in groups:
        folder = output / group.name
        if folder.is_dir():
            write_preview(
                folder,
                output / "_preview" / f"{group.name}.jpg",
                preview,
            )
    assigned = sum(1 for row in rows if row["character"] != "none")
    print(f"frames: {processed}; assignments: {assigned}; csv: {output / '_scores.csv'}")
    return 0


def _run_faces(
    options: Options,
    groups: Sequence[ReferenceGroup],
    videos: Sequence[Path],
) -> int:
    output = options.output.expanduser()
    output.mkdir(parents=True, exist_ok=True)
    if options.clean:
        _clean_folders(output, [group.name for group in groups])

    detector = FaceDetector(Path(options.face_models))

    signatures = {
        f"{group.name}.{index}": reference_signature(path)
        for group in groups
        for index, path in enumerate(group.paths)
    }
    cache_path = (
        output
        / "_cache"
        / f"faces-{_slug(options.face_models)}-{detector.min_face}.safetensors"
    )
    arrays = load_reference_cache(
        cache_path, options.face_models, 0, signatures
    )
    if arrays is None:
        arrays = {}
        for group in groups:
            for index, path in enumerate(group.paths):
                with Image.open(path) as image:
                    faces = detector.detect(image)
                if not faces:
                    raise ValueError(f"no face found in reference: {path}")
                largest = max(faces, key=lambda face: face.box.width * face.box.height)
                arrays[f"{group.name}.{index}"] = largest.embedding
        save_reference_cache(cache_path, options.face_models, 0, signatures, arrays)
    references = _group_patches(groups, arrays)

    rows: list[dict[str, object]] = []
    processed = 0
    for video in videos:
        stream = iter_frames(video, options.fps)
        if options.limit is not None:
            remaining = max(0, options.limit - processed)
            stream = itertools.islice(stream, remaining)
        for frame in stream:
            faces = detector.detect(frame.image)
            assignments = assign_faces(faces, references, options.threshold)
            rows.extend(
                _record_frame(
                    frame,
                    assignments,
                    output,
                    _stem(video, frame, len(videos)),
                    crop_face=options.crop_face,
                    crop_scale=options.crop_scale,
                    crop_ratio=options.crop_ratio,
                )
            )
            processed += 1
        if options.limit is not None and processed >= options.limit:
            break
    return _write_outputs(output, rows, groups, options.preview, processed)


def _run_patches(
    options: Options,
    groups: Sequence[ReferenceGroup],
    videos: Sequence[Path],
) -> int:
    from video.character import embed as embed_module

    output = options.output.expanduser()
    output.mkdir(parents=True, exist_ok=True)
    if options.clean:
        _clean_folders(output, [group.name for group in groups])
    encoder = embed_module.load_encoder(options.encoder, options.device, options.precision)

    signatures = {
        f"{group.name}.{index}": reference_signature(path)
        for group in groups
        for index, path in enumerate(group.paths)
    }
    cache_path = (
        output
        / "_cache"
        / f"refs-{_slug(options.encoder)}-{options.ref_size}.safetensors"
    )
    arrays = load_reference_cache(
        cache_path, options.encoder, options.ref_size, signatures
    )
    if arrays is None:
        arrays = {}
        for group in groups:
            for index, path in enumerate(group.paths):
                image = load_reference_image(path, options.ref_size)
                arrays[f"{group.name}.{index}"] = encoder.encode(
                    [image], options.ref_size
                )[0]
        save_reference_cache(
            cache_path, options.encoder, options.ref_size, signatures, arrays
        )
    patches = _group_patches(groups, arrays)

    rows: list[dict[str, object]] = []
    processed = 0
    for video in videos:
        stream = iter_frames(video, options.fps)
        if options.limit is not None:
            remaining = max(0, options.limit - processed)
            stream = itertools.islice(stream, remaining)
        for chunk in _chunks(stream, options.batch):
            images = [frame.image for frame in chunk]
            tokens = encoder.encode(images, options.frame_size)
            frame_w, frame_h = images[0].size
            grid = grid_shape(resize_long_side(flatten_alpha(images[0]), options.frame_size))
            for offset, frame in enumerate(chunk):
                heatmaps = {
                    name: np.stack(
                        [
                            similarity_map(tokens[offset], reference)
                            for reference in references
                        ]
                    ).max(axis=0)
                    for name, references in patches.items()
                }
                assignments = assign_frame(
                    heatmaps,
                    tokens[offset],
                    patches,
                    frame_w,
                    frame_h,
                    heat=options.heat,
                    min_area=options.min_area,
                    max_blobs=options.max_blobs,
                    threshold=options.threshold,
                    grid=grid,
                )
                rows.extend(
                _record_frame(
                    frame,
                    assignments,
                    output,
                    _stem(video, frame, len(videos)),
                    crop_face=options.crop_face,
                    crop_scale=options.crop_scale,
                    crop_ratio=options.crop_ratio,
                )
            )
            processed += len(chunk)
        if options.limit is not None and processed >= options.limit:
            break
    return _write_outputs(output, rows, groups, options.preview, processed)


def run(options: Options) -> int:
    input_path = options.input.expanduser()
    if not input_path.exists():
        raise ValueError(f"input not found: {input_path}")

    grouped = {
        group.name: list(group.paths)
        for group in (
            parse_references(options.ref_entries) if options.ref_entries else []
        )
    }
    for value in options.ref_lists:
        grouped.setdefault(options.name, []).extend(parse_reference_list(value))
    if not grouped:
        raise ValueError("pass at least one --ref or --refs value")
    groups = [
        ReferenceGroup(name=name, paths=tuple(paths))
        for name, paths in sorted(grouped.items())
    ]

    videos = _videos(input_path)
    if not videos:
        raise ValueError(f"no video files found in: {input_path}")

    if options.dry_run:
        summary = ", ".join(f"{group.name}: {len(group.paths)}" for group in groups)
        total = sum(len(group.paths) for group in groups)
        print(f"references: {total} images in {len(groups)} characters ({summary})")
        print(f"videos: {len(videos)} ({', '.join(v.name for v in videos)})")
        print(f"matcher: {options.matcher}")
        print(f"output: {options.output.expanduser()}")
        print("dry run: no frames processed")
        return 0

    if options.matcher == "dinov2":
        return _run_patches(options, groups, videos)
    return _run_faces(options, groups, videos)


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        options = options_from_args(args)
    except ValueError as exc:
        parser.error(str(exc))
    try:
        return run(options)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
