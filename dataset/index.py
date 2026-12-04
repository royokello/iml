"""Source indexing and script loading for the unified dataset.

This module reads sources and cache paths. It does not import torch and does not
encode anything.
"""

from __future__ import annotations

import hashlib
import importlib.util
import io
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from PIL import Image

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp"}
_SCRIPTS_DIR = Path(__file__).resolve().parent / "scripts"
DEFAULT_SCRIPT_PATH = _SCRIPTS_DIR / "default.py"


@dataclass(frozen=True)
class Source:
    """One image to train on, as a file or a zip member.

    Attributes:
        name: `"<stem>"` for a file, `"<zip stem>/<member stem>"` for a member.
        ref: The absolute path, or `"<zip path>:<member>"`.
        kind: `"file"` or `"zip"`.
        path: The image file, or the zip file.
        member: The zip member name, or None for a file.
    """

    name: str
    ref: str
    kind: str
    path: Path
    member: str | None


def _is_image_name(name: str) -> bool:
    return Path(name).suffix.lower() in IMAGE_SUFFIXES


def index_sources(sources_dirpath: Path) -> list[Source]:
    """Return every source in the directory, in name order.

    The scan is one level deep. It reads image files and zip central
    directories. Unsupported files and directories are ignored.

    Args:
        sources_dirpath: The folder with images and zipped albums.

    Returns:
        The sources, sorted by name.
    """
    sources_dirpath = Path(sources_dirpath)
    sources: list[Source] = []
    for path in sorted(sources_dirpath.iterdir(), key=lambda item: item.name):
        if path.is_file() and _is_image_name(path.name):
            sources.append(
                Source(
                    name=path.stem,
                    ref=str(path),
                    kind="file",
                    path=path,
                    member=None,
                )
            )
        elif path.is_file() and path.suffix.lower() == ".zip":
            try:
                archive = zipfile.ZipFile(path)
            except (zipfile.BadZipFile, OSError) as error:
                print(f" * {path.name} skipped: cannot read album ({error})")
                continue
            with archive:
                for member in archive.namelist():
                    if member.endswith("/") or not _is_image_name(member):
                        continue
                    sources.append(
                        Source(
                            name=f"{path.stem}/{Path(member).stem}",
                            ref=f"{path}:{member}",
                            kind="zip",
                            path=path,
                            member=member,
                        )
                    )
    sources.sort(key=lambda source: source.name)
    return sources


def image_size(target: Source | Path) -> tuple[int, int]:
    """Return the pixel size of a source or an image file, from its header."""
    if isinstance(target, Source):
        if target.kind == "file":
            with Image.open(target.path) as image:
                return image.size
        with zipfile.ZipFile(target.path) as archive:
            with archive.open(target.member) as handle:
                with Image.open(io.BytesIO(handle.read())) as image:
                    return image.size
    with Image.open(target) as image:
        return image.size


def open_source_image(source: Source) -> Image.Image:
    """Return the source as an RGB image."""
    if source.kind == "file":
        with Image.open(source.path) as image:
            return image.convert("RGB")
    with zipfile.ZipFile(source.path) as archive:
        with archive.open(source.member) as handle:
            data = handle.read()
    with Image.open(io.BytesIO(data)) as image:
        return image.convert("RGB")


def read_caption(source: Source) -> str | None:
    """Return the caption of an on-disk source, or None.

    The caption is the text in `<stem>.txt` beside the image. A zip member has
    no caption. Blank text is None.
    """
    if source.kind != "file":
        return None
    caption_path = source.path.with_suffix(".txt")
    if not caption_path.is_file():
        return None
    caption = caption_path.read_text(encoding="utf-8").strip()
    return caption or None


def _resolve_script(name_or_path: Path | str) -> Path:
    path = Path(name_or_path).expanduser()
    if path.is_file():
        return path
    if path.parent == Path(".") and not path.suffix:
        candidate = _SCRIPTS_DIR / f"{path.name}.py"
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"Dataset script not found: {name_or_path}")


def _load_module(path: Path):
    if path.resolve() == DEFAULT_SCRIPT_PATH.resolve():
        from dataset.scripts import default

        return default
    module_name = f"_dataset_script_{abs(hash(str(path.resolve())))}"
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load dataset script: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_scripts(
    target_script: Path | str | None,
    ref_script: Path | str | None,
) -> tuple[Callable, Callable]:
    """Load `create_target` and `create_refs` from the given scripts.

    Args:
        target_script: The target script path, or a bare name under
            `dataset/scripts/`. None loads `default.py`.
        ref_script: The ref script path or bare name. None searches the target
            script.

    Returns:
        `(create_target, create_refs)`.

    Raises:
        FileNotFoundError: A script file does not exist.
        ValueError: A script does not define the function it must define.
    """
    target_path = DEFAULT_SCRIPT_PATH if target_script is None else _resolve_script(target_script)
    target_module = _load_module(target_path)
    target = getattr(target_module, "create_target", None)
    if not callable(target):
        raise ValueError(f"{target_path} does not define create_target.")

    if ref_script is not None:
        ref_path = _resolve_script(ref_script)
        ref_module = _load_module(ref_path)
    else:
        ref_path = target_path
        ref_module = target_module
    refs = getattr(ref_module, "create_refs", None)
    if not callable(refs):
        raise ValueError(
            f"{ref_path} does not define create_refs. "
            'Pass --ref-script "default" for folder refs, or add create_refs to the script.'
        )

    return target, refs


def _zip_member_key(member: str) -> str:
    """Return a cache-safe key that stays unique for any member name."""
    stem = Path(member.replace("/", "__")).with_suffix("").name
    digest = hashlib.sha1(member.encode("utf-8")).hexdigest()[:8]
    return f"{stem}_{digest}"


def target_cache_path(source: Source, cache_tag: str, resolution: int) -> Path:
    """Return the latent cache path of a target."""
    if source.kind == "file":
        return source.path.with_name(f"{source.path.stem}.{cache_tag}.{resolution}.safetensors")
    member_key = _zip_member_key(source.member)
    return source.path.parent / f"{source.path.stem}.cache" / f"{member_key}.{cache_tag}.{resolution}.safetensors"


def ref_cache_path(ref_path: Path, cache_tag: str, resolution: int) -> Path:
    """Return the latent cache path of a file-backed ref."""
    return ref_path.with_name(f"{ref_path.stem}.{cache_tag}.{resolution}.safetensors")


def text_cache_path(source: Source, cache_tag: str) -> Path:
    """Return the text cache path of an on-disk source."""
    return source.path.with_name(f"{source.path.stem}.{cache_tag}.text.safetensors")


def trigger_cache_path(sources_dirpath: Path, cache_tag: str) -> Path:
    """Return the text cache path of the trigger."""
    return Path(sources_dirpath) / f".trigger.{cache_tag}.text.safetensors"
