"""Run one stage job from its folder. Every function takes the manager."""

from __future__ import annotations

import os
from pathlib import Path

from manager import models, roots, store
from manager.job import Kind
from manager.paths import resolve_output

PATCH = 16
TEXT_FILE = "text.safetensors"
LATENT_FILE = "latents.safetensors"


class FluxAPI:
    """The five flux3 stage functions, imported on the host that has torch."""

    def encode_text(self, *args, **kwargs):
        from flux3 import stages as flux_stages

        return flux_stages.encode_text(*args, **kwargs)

    def encode_references(self, *args, **kwargs):
        from flux3 import stages as flux_stages

        return flux_stages.encode_references(*args, **kwargs)

    def make_latents(self, *args, **kwargs):
        from flux3 import stages as flux_stages

        return flux_stages.make_latents(*args, **kwargs)

    def denoise_latents(self, *args, **kwargs):
        from flux3 import stages as flux_stages

        return flux_stages.denoise_latents(*args, **kwargs)

    def decode_latents(self, *args, **kwargs):
        from flux3 import stages as flux_stages

        return flux_stages.decode_latents(*args, **kwargs)


class Codec:
    """Read and write stage tensors with safetensors."""

    def save(self, path, tensors) -> None:
        from safetensors.torch import save_file

        save_file(tensors, str(path))

    def load(self, path) -> dict:
        from safetensors.torch import load_file

        return load_file(str(path))


FLUX = FluxAPI()
CODEC = Codec()


def run(job, manager, progress=None, flux=None, codec=None) -> list[Path]:
    flux = flux or FLUX
    codec = codec or CODEC
    if job.kind is Kind.TE:
        return run_te(job, manager, flux=flux, codec=codec)
    if job.kind is Kind.VAE_ENCODE:
        return run_vae_encode(job, manager, flux=flux, codec=codec)
    if job.kind is Kind.DENOISE:
        return run_denoise(job, manager, flux=flux, codec=codec, progress=progress)
    if job.kind is Kind.VAE_DECODE:
        return run_vae_decode(job, manager, flux=flux, codec=codec)
    raise ValueError(f"not a stage kind: {job.kind!r}")


def run_te(job, manager, flux=None, codec=None) -> list[Path]:
    flux = flux or FLUX
    codec = codec or CODEC
    folder = store.dir_of(manager, job.id)
    spec = job.spec
    key = _text_key(spec)
    with manager.text_lock:
        encoded = manager.text_cache.get(key)
        if encoded is not None:
            manager.text_cache.move_to_end(key)
    if encoded is None:
        models.ensure(manager, job)
        encoded = flux.encode_text(
            str(roots.server_root(manager)),
            spec["prompt"],
            negative_prompt=spec.get("negative_prompt", ""),
            max_length=int(spec.get("max_length", 512)),
            text_quant=spec.get("text_quant"),
            use_cfg=spec.get("variant") == "base",
            tokenizer=manager.tokenizer,
            text_encoder=manager.text_encoder,
        )
        with manager.text_lock:
            _cache_put(manager, manager.text_cache, key, encoded)
    path = folder / spec["output"]
    codec.save(path, {name: value for name, value in encoded.items() if value is not None})
    return [path]


def run_vae_encode(job, manager, flux=None, codec=None) -> list[Path]:
    flux = flux or FLUX
    codec = codec or CODEC
    folder = store.dir_of(manager, job.id)
    spec = job.spec
    ref_size = int(spec["ref_size"])
    items = []
    missing = False
    for image, output in zip(spec["images"], spec["outputs"]):
        source = folder / image
        key = _image_key(source, ref_size)
        with manager.image_lock:
            item = manager.image_cache.get(key) if key is not None else None
            if item is not None:
                manager.image_cache.move_to_end(key)
        if item is None:
            missing = True
        items.append((image, output, key, item))
    if missing:
        models.ensure(manager, job)
    paths = []
    for image, output, key, item in items:
        if item is None:
            encoded = flux.encode_references(
                str(roots.server_root(manager)),
                [str(folder / image)],
                ref_size=ref_size,
                vae=manager.vae,
            )[0]
            item = encoded
            if key is not None:
                with manager.image_lock:
                    _cache_put(manager, manager.image_cache, key, item)
        path = folder / output
        payload = {"tokens": item["tokens"]}
        if item.get("ids") is not None:
            payload["ids"] = item["ids"]
        codec.save(path, payload)
        paths.append(path)
    return paths


def run_denoise(job, manager, flux=None, codec=None, progress=None) -> list[Path]:
    flux = flux or FLUX
    codec = codec or CODEC
    folder = store.dir_of(manager, job.id)
    spec = job.spec
    text = codec.load(folder / spec["text"])
    refs = [codec.load(folder / name) for name in spec.get("refs") or ()]
    drops = list(spec.get("ref_drop") or [])
    cond_parts = None
    if refs:
        cond_parts = [
            (item.get("tokens"), item.get("ids"), int(drop) if index < len(drops) else 0)
            for index, (item, drop) in enumerate(zip(refs, drops or [0] * len(refs)))
        ]
    models.ensure(manager, job)
    prepared = flux.make_latents(
        int(spec["width"]), int(spec["height"]), int(spec["seed"]), int(spec["steps"])
    )
    use_cfg = spec.get("variant") == "base" and text.get("negative_embeds") is not None
    latents = flux.denoise_latents(
        manager.denoisers[models.denoise_key(spec)],
        latents=prepared["latents"],
        sigmas=prepared["sigmas"],
        embeds=text.get("embeds"),
        txt_ids=text.get("txt_ids"),
        img_ids=prepared["img_ids"],
        cond_parts=cond_parts,
        neg=(text.get("negative_embeds"), text.get("negative_txt_ids")) if use_cfg else None,
        guidance_scale=3.5 if spec.get("variant") == "base" else 1.0,
        governor=manager.governor,
        progress=progress,
    )
    path = folder / spec["output"]
    codec.save(path, {"latents": _to_cpu(latents)})
    return [path]


def run_vae_decode(job, manager, flux=None, codec=None) -> list[Path]:
    flux = flux or FLUX
    codec = codec or CODEC
    folder = store.dir_of(manager, job.id)
    spec = job.spec
    data = codec.load(folder / spec["latents"])
    grid_h = int(data.get("grid_h") or int(spec["height"]) // PATCH)
    grid_w = int(data.get("grid_w") or int(spec["width"]) // PATCH)
    models.ensure(manager, job)
    image = flux.decode_latents(
        str(roots.server_root(manager)),
        data["latents"],
        grid_h,
        grid_w,
        vae=manager.vae,
        tiling=bool(spec.get("tiling", False)),
    )
    output = resolve_output(roots.server_root(manager), spec["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    part = output.with_name(output.name + ".part")
    image.save(part, format=output.suffix.lstrip(".").upper() or "PNG")
    os.replace(part, output)
    return [output]


def _text_key(spec: dict) -> tuple:
    return (
        spec.get("prompt", ""),
        spec.get("negative_prompt", ""),
        int(spec.get("max_length", 512)),
        spec.get("variant", "distill"),
    )


def _image_key(path: Path, ref_size: int):
    try:
        stat = path.stat()
    except OSError:
        return None
    return (str(path.resolve()), stat.st_mtime_ns, int(ref_size))


def _cache_put(manager, store_map, key, value) -> None:
    store_map[key] = value
    store_map.move_to_end(key)
    while len(store_map) > manager.cache_size:
        store_map.popitem(last=False)


def _to_cpu(value):
    if hasattr(value, "detach"):
        return value.detach().to("cpu").contiguous()
    return value
