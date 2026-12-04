"""Lazy dataset core shared by image models.

The core reads sources, applies the target and ref scripts, caches the text
and image encodings, and yields encoded samples. Text and image encoders are
arguments, so this module imports no model code.
"""

from __future__ import annotations

import zipfile
import zlib
from pathlib import Path
from typing import Any, Iterator

import torch
from PIL import Image, UnidentifiedImageError
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from dataset.index import (
    IMAGE_SUFFIXES,
    Source,
    image_size,
    index_sources,
    load_scripts,
    open_source_image,
    read_caption,
    ref_cache_path,
    target_cache_path,
    text_cache_path,
    trigger_cache_path,
)
from dataset.sample import Sample
from dataset.scripts import default as _default_scripts

_CACHE_LOCATIONS = {"memory", "storage"}
_READ_ERRORS = (OSError, UnidentifiedImageError, zipfile.BadZipFile, RuntimeError, zlib.error)


def _tokens_to_latent(tokens: Any, height: int, width: int) -> Any:
    return tokens.view(height, width, tokens.shape[-1]).permute(2, 0, 1).contiguous()


def _latent_to_tokens(latent: Any) -> tuple[Any, int, int]:
    _channels, height, width = latent.shape
    return latent.permute(1, 2, 0).reshape(height * width, -1).contiguous(), height, width


class _Drop:
    """Marker for a source dropped while building."""


_DROP = _Drop()


class Dataset:
    """A lazy view over the indexed sources.

    Use `iter_epoch` to visit one pass. A pass is one epoch. Each yielded
    `Sample` holds encoded tensors.
    """

    def __init__(
        self,
        sources_dirpath: Path,
        sources: list[Source],
        target_script: Path | str | None,
        ref_script: Path | str | None,
        trigger_str: str,
        target_resolution: int,
        reference_resolution: int,
        text_encoder: Any,
        image_encoder: Any,
        *,
        cache_tag: str | None,
        max_length: int,
        cache_text: bool,
        cache_images: bool,
        cache_location: str,
        target_upscale: bool,
        ref_upscale: bool,
        shuffle: bool,
        seed: int,
    ) -> None:
        if cache_location not in _CACHE_LOCATIONS:
            raise ValueError(f"cache_location must be one of {sorted(_CACHE_LOCATIONS)}, got {cache_location!r}")
        self.sources_dirpath = sources_dirpath
        self.create_target_fn, self.create_ref_fn = load_scripts(target_script, ref_script)
        self._default_scripts = (
            self.create_target_fn is _default_scripts.create_target
            and self.create_ref_fn is _default_scripts.create_refs
        )
        print(f" * Target Script: {self.create_target_fn.__code__.co_filename}")
        print(f" * Ref Script: {self.create_ref_fn.__code__.co_filename}")
        self.trigger_str = trigger_str
        self.target_resolution = target_resolution
        self.reference_resolution = reference_resolution
        self.text_encoder = text_encoder
        self.image_encoder = image_encoder
        self.cache_tag = cache_tag
        self.max_length = max_length
        self.cache_text = cache_text
        self.cache_images = cache_images
        self.cache_location = cache_location
        self.target_upscale = target_upscale
        self.ref_upscale = ref_upscale
        self.shuffle = shuffle
        self.seed = seed
        self._cache_memory: dict[Path, tuple[dict[str, Any], dict[str, str]]] = {}

        accepted = [source for source in sources if self._accept(source)]
        self.sources = accepted
        print(f" * Samples: {len(self.sources)}")
        self._prepare_text()

    def __len__(self) -> int:
        return len(self.sources)

    def epoch_order(self, epoch: int) -> list[int]:
        """Return the source indices of one pass, in visit order."""
        if not self.shuffle:
            return list(range(len(self.sources)))
        generator = torch.Generator("cpu").manual_seed(self.seed + epoch)
        return torch.randperm(len(self.sources), generator=generator).tolist()

    def iter_epoch(self, epoch: int, start_position: int = 0) -> Iterator[Sample]:
        """Yield the samples of one pass, from `start_position`."""
        order = self.epoch_order(epoch)
        for position in range(max(0, start_position), len(order)):
            sample = self._build(order[position])
            if sample is not None:
                yield sample

    def _accept(self, source: Source) -> bool:
        """Return False for a source dropped at startup.

        The checks run only for on-disk sources with the default scripts.
        Their target is the source file and their refs are the folder beside
        it, so the sizes are known without running the scripts.
        """
        if source.kind != "file" or not self._default_scripts:
            return True

        try:
            width, height = image_size(source)
        except _READ_ERRORS:
            print(f" * {source.name} skipped: cannot read image")
            return False

        if not self.target_upscale and min(width, height) < self.target_resolution:
            print(
                f" * {source.name} skipped: target below target_resolution "
                f"({self.target_resolution})"
            )
            return False

        ref_folder = Path(source.ref).with_suffix("")
        if not ref_folder.is_dir():
            return True

        usable = 0
        for ref_path in sorted(ref_folder.iterdir(), key=lambda item: item.name):
            if not ref_path.is_file() or ref_path.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            try:
                ref_width, ref_height = image_size(ref_path)
            except _READ_ERRORS:
                continue
            if not self.ref_upscale and min(ref_width, ref_height) < self.reference_resolution:
                continue
            usable += 1

        if usable == 0:
            print(
                f" * {source.name} skipped: no ref meets reference_resolution "
                f"({self.reference_resolution})"
            )
            return False
        return True

    def _cache_read(self, path: Path) -> tuple[dict[str, Any], dict[str, str]] | None:
        """Return `(tensors, metadata)` for a path, or None."""
        if self.cache_tag is None:
            return None
        cached = self._cache_memory.get(path)
        if cached is not None:
            return cached
        if self.cache_location != "storage" or not path.is_file():
            return None
        try:
            tensors = load_file(str(path), device="cpu")
            with safe_open(str(path), framework="pt", device="cpu") as handle:
                metadata = handle.metadata() or {}
        except Exception:
            return None
        self._cache_memory[path] = (tensors, metadata)
        return self._cache_memory[path]

    def _cache_write(
        self,
        path: Path,
        tensors: dict[str, Any],
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Store tensors and metadata under a path."""
        if self.cache_tag is None:
            return
        meta = {key: str(value) for key, value in (metadata or {}).items()}
        self._cache_memory[path] = (tensors, meta)
        if self.cache_location == "storage":
            path.parent.mkdir(parents=True, exist_ok=True)
            save_file({key: value.contiguous() for key, value in tensors.items()}, str(path), metadata=meta)

    def _text_metadata(self, prompt: str) -> dict[str, str]:
        return {"prompt": prompt, "max_length": str(self.max_length)}

    def _text_metadata_matches(self, metadata: dict[str, str], prompt: str) -> bool:
        return metadata.get("prompt") == prompt and metadata.get("max_length") == str(self.max_length)

    def _prepare_text(self) -> None:
        """Encode the trigger, then the captions, then free the text encoder."""
        trigger_cache_path_ = trigger_cache_path(self.sources_dirpath, self.cache_tag) if self.cache_tag is not None else None
        trigger_pair: tuple[Any, Any] | None = None
        if trigger_cache_path_ is not None:
            entry = self._cache_read(trigger_cache_path_)
            if entry is not None and self._text_metadata_matches(entry[1], self.trigger_str):
                embed = entry[0]["embed"]
                trigger_pair = (embed, self.text_encoder.ids(embed.shape[0]))
        if trigger_pair is None:
            embed, ids = self.text_encoder.encode(self.trigger_str)
            trigger_pair = (embed, ids)
            if trigger_cache_path_ is not None and self.cache_text:
                self._cache_write(trigger_cache_path_, {"embed": embed}, self._text_metadata(self.trigger_str))
        self.trigger_prompt = trigger_pair

        self.caption_prompts: dict[int, tuple[Any, Any]] = {}
        pending = 0
        for index, source in enumerate(self.sources):
            caption = read_caption(source)
            if caption is None:
                continue
            cache_path = text_cache_path(source, self.cache_tag) if self.cache_tag is not None else None
            if cache_path is not None:
                entry = self._cache_read(cache_path)
                if entry is not None and self._text_metadata_matches(entry[1], caption):
                    continue
            embed, ids = self.text_encoder.encode(caption)
            if cache_path is not None and self.cache_text:
                self._cache_write(cache_path, {"embed": embed}, self._text_metadata(caption))
            else:
                self.caption_prompts[index] = (embed, ids)
            pending += 1
        if pending:
            print(f" * Captions encoded: {pending}")
        self.text_encoder.free()

    def _prompt_for(self, index: int) -> tuple[Any, Any]:
        cached = self.caption_prompts.get(index)
        if cached is not None:
            return cached
        source = self.sources[index]
        caption = read_caption(source)
        if caption is not None and self.cache_tag is not None:
            entry = self._cache_read(text_cache_path(source, self.cache_tag))
            if entry is not None and self._text_metadata_matches(entry[1], caption):
                embed = entry[0]["embed"]
                return embed, self.text_encoder.ids(embed.shape[0])
        return self.trigger_prompt

    def _build(self, index: int) -> Sample | None:
        """Build one sample, or None when the source is dropped."""
        source = self.sources[index]
        target_entry = None
        if self.cache_tag is not None:
            target_entry = self._cache_read(
                target_cache_path(source, self.cache_tag, self.target_resolution)
            )
        if target_entry is not None and self._default_scripts:
            return self._build_from_cache(index, source, target_entry)
        return self._build_from_source(index, source, target_entry)

    def _build_from_cache(self, index: int, source: Source, target_entry) -> Sample | None:
        """Build a sample from its target cache without opening the source."""
        tokens, height, width = _latent_to_tokens(target_entry[0]["latent"])
        refs = self._refs(source, None)
        if refs is _DROP:
            return None
        return Sample(
            name=source.name,
            source_ref=source.ref,
            prompt=self._prompt_for(index),
            target=(tokens, self.image_encoder.ids(height, width, 0)),
            refs=refs,
            ratio=width / height,
        )

    def _build_from_source(self, index: int, source: Source, target_entry) -> Sample | None:
        """Build a sample by opening the source and running the scripts."""
        try:
            image = open_source_image(source)
        except _READ_ERRORS:
            print(f" * {source.name} skipped: cannot read image")
            return None

        target = self.create_target_fn(source, image)
        if target is None:
            print(f" * {source.name} skipped: create_target returned None")
            return None
        if not isinstance(target, Image.Image):
            raise ValueError(
                f"{source.name}: create_target returned {type(target).__name__}; expected an Image or None"
            )

        if target_entry is not None:
            tokens, height, width = _latent_to_tokens(target_entry[0]["latent"])
            target_pair = (tokens, self.image_encoder.ids(height, width, 0))
            ratio = width / height
        else:
            width, height = target.size
            if not self.target_upscale and min(width, height) < self.target_resolution:
                print(
                    f" * {source.name} skipped: target below target_resolution "
                    f"({self.target_resolution})"
                )
                return None
            ratio = width / height
            tokens, ids, height, width = self.image_encoder.encode(target, self.target_resolution, 0)
            target_pair = (tokens, ids)
            if self.cache_tag is not None and self.cache_images:
                self._cache_write(
                    target_cache_path(source, self.cache_tag, self.target_resolution),
                    {"latent": _tokens_to_latent(tokens, height, width)},
                )

        refs = self._refs(source, image)
        if refs is _DROP:
            return None

        return Sample(
            name=source.name,
            source_ref=source.ref,
            prompt=self._prompt_for(index),
            target=target_pair,
            refs=refs,
            ratio=ratio,
        )

    def _refs(self, source: Source, image) -> tuple[Any, Any] | None | _Drop:
        """Return the encoded ref pair, None, or `_DROP`.

        A ref given as a `Path` is read from disk and may use a cache. A ref
        given as an `Image` is encoded fresh on every pass.
        """
        returned = self._normalize_refs(self.create_ref_fn(source, image), source.name)
        pairs: list[tuple[Any, Any]] = []
        for value in returned:
            role = -(1 + len(pairs))
            if isinstance(value, Path):
                try:
                    ref_width, ref_height = image_size(value)
                except _READ_ERRORS:
                    continue
                if not self.ref_upscale and min(ref_width, ref_height) < self.reference_resolution:
                    continue
                cache_path = ref_cache_path(value, self.cache_tag, self.reference_resolution) if self.cache_tag is not None else None
                entry = self._cache_read(cache_path) if cache_path is not None else None
                if entry is not None:
                    tokens, height, width = _latent_to_tokens(entry[0]["latent"])
                    pairs.append((tokens, self.image_encoder.ids(height, width, role)))
                    continue
                try:
                    with Image.open(value) as handle:
                        ref_image = handle.convert("RGB")
                except _READ_ERRORS:
                    continue
                tokens, ids, height, width = self.image_encoder.encode(ref_image, self.reference_resolution, role)
                if cache_path is not None and self.cache_images:
                    self._cache_write(
                        cache_path,
                        {"latent": _tokens_to_latent(tokens, height, width)},
                    )
                pairs.append((tokens, ids))
            else:
                ref_width, ref_height = value.size
                if not self.ref_upscale and min(ref_width, ref_height) < self.reference_resolution:
                    continue
                tokens, ids, _height, _width = self.image_encoder.encode(value, self.reference_resolution, role)
                pairs.append((tokens, ids))

        if returned and not pairs:
            print(
                f" * {source.name} skipped: no ref meets reference_resolution "
                f"({self.reference_resolution})"
            )
            return _DROP
        if not pairs:
            return None
        return (
            torch.cat([pair[0] for pair in pairs], dim=0),
            torch.cat([pair[1] for pair in pairs], dim=0),
        )

    @staticmethod
    def _normalize_refs(value: Any, source_name: str) -> list[Image.Image | Path]:
        """Return `create_refs` output as a list of images and paths."""
        if value is None:
            return []
        if isinstance(value, (Image.Image, Path)):
            return [value]
        if isinstance(value, str):
            return [Path(value)]
        if isinstance(value, (list, tuple)):
            refs: list[Image.Image | Path] = []
            for item in value:
                if isinstance(item, (Image.Image, Path)):
                    refs.append(item)
                elif isinstance(item, str):
                    refs.append(Path(item))
                else:
                    raise ValueError(
                        f"{source_name}: create_refs returned an item of type "
                        f"{type(item).__name__}"
                    )
            return refs
        raise ValueError(
            f"{source_name}: create_refs returned {type(value).__name__}; "
            "expected an Image, a Path, a list of either, or None"
        )


def create_dataset(
    sources_dirpath: Path,
    trigger_str: str,
    target_resolution: int,
    reference_resolution: int,
    text_encoder: Any,
    image_encoder: Any,
    *,
    target_script: Path | str | None = None,
    ref_script: Path | str | None = None,
    cache_tag: str | None = None,
    max_length: int = 512,
    cache_text: bool = False,
    cache_images: bool = False,
    cache_location: str = "memory",
    target_upscale: bool = False,
    ref_upscale: bool = False,
    shuffle: bool = False,
    seed: int = 19930625,
) -> Dataset:
    """Index the sources and return the dataset.

    Args:
        sources_dirpath: The folder with images and zipped albums.
        trigger_str: The prompt used when a source has no caption.
        target_resolution: The short side of the targets in pixels.
        reference_resolution: The short side of the refs in pixels.
        text_encoder: The prompt encoder.
        image_encoder: The image encoder.
        target_script: The target script, or None for the default layout.
        ref_script: The ref script, or None for the target script.
        cache_tag: The cache name tag, or None to disable caches.
        max_length: The maximum number of text tokens.
        cache_text: Write the text caches. An existing cache is always read.
        cache_images: Write the image caches. An existing cache is always read.
        cache_location: `"memory"` or `"storage"`.
        target_upscale: Keep targets below `target_resolution`.
        ref_upscale: Keep refs below `reference_resolution`.
        shuffle: Shuffle each pass.
        seed: The seed of the shuffles.

    Returns:
        The dataset.
    """
    sources_dirpath = Path(sources_dirpath)
    print("Loading dataset ...")
    print(f" * Sources DirPath: {sources_dirpath}")
    print(f" * Trigger: {trigger_str}")
    print(f" * Target Resolution: {target_resolution}")
    print(f" * Reference Resolution: {reference_resolution}")
    print(f" * Cache Tag: {cache_tag}")
    print(f" * Cache Text: {cache_text}")
    print(f" * Cache Images: {cache_images}")
    if cache_location == "memory" and cache_tag is not None:
        print(" * Cache Location: memory (existing cache files are ignored)")
    else:
        print(f" * Cache Location: {cache_location}")
    print(f" * Target Upscale: {target_upscale}")
    print(f" * Ref Upscale: {ref_upscale}")

    sources = index_sources(sources_dirpath)
    albums = len({source.path for source in sources if source.kind == "zip"})
    print(f" * Albums: {albums}")
    print(f" * Sources: {len(sources)}")

    return Dataset(
        sources_dirpath,
        sources,
        target_script,
        ref_script,
        trigger_str,
        target_resolution,
        reference_resolution,
        text_encoder,
        image_encoder,
        cache_tag=cache_tag,
        max_length=max_length,
        cache_text=cache_text,
        cache_images=cache_images,
        cache_location=cache_location,
        target_upscale=target_upscale,
        ref_upscale=ref_upscale,
        shuffle=shuffle,
        seed=seed,
    )
