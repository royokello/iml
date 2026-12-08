"""The model cache. Every function takes the manager.

A model key names one checkpoint:

- ``te-<quant>`` for the text encoder.
- ``vae`` for the VAE.
- ``<variant>-<quant>`` for a denoiser, for example ``distill-q4-max``.

The LoRA mixture is not part of the key. A denoiser that is loaded with a
mixture records it in ``manager.denoiser_mix``. When a job needs another
mixture, the module is released and loaded again. That keeps one applied
mixture per base key, never a library of them.
"""

from __future__ import annotations

from pathlib import Path

from manager import encoding, roots, specs
from manager.job import Kind, State
from manager.paths import resolve_under
from utils.quant.name import split_quant_name

VAE_KEY = "vae"
TEXT_PREFIX = "te-"
VARIANTS = ("base", "distill")


def text_key(spec: dict) -> str:
    return f"{TEXT_PREFIX}{spec.get('text_quant') or 'q8'}"


def denoise_key(spec: dict) -> str:
    variant = spec.get("variant") or "distill"
    quant = spec.get("denoiser_quant") or "q4-max"
    return f"{variant}-{quant}"


def mix_of(spec: dict) -> tuple:
    return specs.gen_group_key(spec)


def parse_cache(value) -> tuple[str, ...]:
    """Validate a cache list. Accept a comma string or a sequence of strings."""
    if value is None:
        return ()
    if isinstance(value, str):
        items = value.split(",")
    elif isinstance(value, (list, tuple)):
        items = list(value)
    else:
        raise ValueError("cache must be a name or a list of names")
    result: list[str] = []
    for raw in items:
        name = str(raw).strip().lower()
        if not name:
            continue
        if name == VAE_KEY:
            pass
        elif name.startswith(TEXT_PREFIX):
            _check_quant(name, name[len(TEXT_PREFIX) :])
        else:
            variant, separator, quant = name.partition("-")
            if variant not in VARIANTS or not separator:
                raise ValueError(f"unknown cache name {name!r}")
            _check_quant(name, quant)
        if name not in result:
            result.append(name)
    return tuple(result)


def _check_quant(name: str, quant: str) -> None:
    try:
        split_quant_name(quant)
    except ValueError as error:
        raise ValueError(f"unknown cache name {name!r}: {error}") from error


def keys_of(job) -> set:
    if job.kind is Kind.TRAIN:
        return {text_key(job.spec), VAE_KEY}
    if job.kind is Kind.TE:
        return {text_key(job.spec)}
    if job.kind in (Kind.VAE_ENCODE, Kind.VAE_DECODE):
        return {VAE_KEY}
    if job.kind is Kind.DENOISE:
        return {denoise_key(job.spec)}
    return set()


def loaded(manager) -> set:
    with manager.model_lock:
        return set(manager.loaded_models)


def is_cached(manager, key: str) -> bool:
    return key in (manager.config.get("cache") or ())


def ensure(manager, job, loader=None) -> None:
    """Load the models of one job from storage when they are not held."""
    keys = set(keys_of(job))
    if not keys:
        return
    _evict_others(manager, keys, job)
    for key in sorted(keys):
        if key in manager.loaded_models and _stale(manager, job, key):
            release(manager, {key})
    missing = keys - loaded(manager)
    if missing:
        with manager.model_lock:
            missing = keys - manager.loaded_models
            if missing:
                if any(key.startswith(TEXT_PREFIX) for key in missing):
                    release(manager, {key for key in manager.loaded_models if key.startswith(TEXT_PREFIX)})
                (loader or manager.model_loader or load)(manager, job, missing)
                manager.loaded_models |= missing
                mix = mix_of(job.spec) if job.kind is Kind.DENOISE else None
                for key in missing:
                    if job.kind is Kind.DENOISE and key == denoise_key(job.spec):
                        manager.denoiser_mix[key] = mix
                        manager.denoiser_streamed[key] = bool(
                            job.spec.get("stream_denoiser")
                        )
    place(manager, keys)


def _evict_others(manager, keys: set, job) -> None:
    """Keep only the keys this job and the other running jobs need."""
    with manager.lock:
        running = [
            item
            for item in manager.jobs
            if item.state is State.RUNNING and item.id != job.id
        ]
    needed = set(keys)
    for item in running:
        needed |= keys_of(item)
    for key in loaded(manager) - needed:
        if is_cached(manager, key):
            offload(manager, {key})
        else:
            release(manager, {key})


def place(manager, keys) -> None:
    """Move the keys onto the card and attach the encoder services.

    A streamed denoiser keeps its quantized buffers pinned in host memory, but
    every other tensor must be on the card before a step runs. Skipping the
    move leaves the modulation linears and the norms on the CPU, and the first
    multiply fails with a device mismatch.
    """
    for key in keys:
        if _streamed(manager, key):
            module = _module(manager, key)
            if module is not None:
                _stream_to(module, "cuda")
            with manager.model_lock:
                manager.model_devices[key] = "stream"
            continue
        moved = _move(manager, key, "cuda")
        if moved and key.startswith(TEXT_PREFIX):
            _attach_text_service(manager)
        elif moved and key == VAE_KEY:
            _attach_vae_services(manager)
        with manager.model_lock:
            manager.model_devices[key] = "cuda"


def offload(manager, keys) -> set:
    """Move keys back to host memory. The module stays loaded."""
    moved = set()
    keys = set(keys)
    with manager.model_lock:
        for key in keys:
            if _streamed(manager, key):
                module = _module(manager, key)
                if module is not None:
                    _stream_to(module, "cpu")
                manager.model_devices[key] = "stream"
                moved.add(key)
                continue
            if _move(manager, key, "cpu"):
                moved.add(key)
            manager.model_devices[key] = "cpu"
        if any(key.startswith(TEXT_PREFIX) for key in keys):
            encoding.attach_text_encoder(manager, None)
        if VAE_KEY in keys:
            encoding.attach_vae(manager, None, None)
    if moved:
        manager.device.empty_cache()
    return moved


def release(manager, keys) -> set:
    keys = set(keys)
    with manager.model_lock:
        dropped = _release_locked(manager, keys)
    if dropped:
        manager.device.empty_cache()
    return dropped


def retain_after(manager, job, hot=None) -> set:
    """Keep the hot keys on the card. Offload or drop everything else.

    A hot key has a queued job that was just promoted to run next, so moving
    it would only force a copy or a reload.
    """
    hot = set(hot or ())
    released = set()
    for key in keys_of(job):
        if key in hot:
            continue
        with manager.lock:
            running = any(
                item.id != job.id and item.state is State.RUNNING and key in keys_of(item)
                for item in manager.jobs
            )
        if running:
            continue
        if is_cached(manager, key):
            offload(manager, {key})
        else:
            released |= release(manager, {key})
    return released


def trim(manager) -> set:
    """Drop loaded keys that left the cache and no running job needs."""
    with manager.lock:
        running = [
            item for item in manager.jobs if item.state is State.RUNNING
        ]
    needed = set()
    for item in running:
        needed |= keys_of(item)
    dropped = set()
    for key in loaded(manager) - needed:
        if not is_cached(manager, key):
            dropped |= release(manager, {key})
    return dropped


def describe(manager) -> list[dict]:
    with manager.model_lock:
        result = []
        for key in sorted(manager.loaded_models):
            result.append(
                {
                    "key": key,
                    "device": manager.model_devices.get(key, "cpu"),
                    "bytes": _module_bytes(_module(manager, key)),
                    "mix": manager.denoiser_mix.get(key),
                }
            )
        return result


def _stale(manager, job, key: str) -> bool:
    if job.kind is not Kind.DENOISE or key != denoise_key(job.spec):
        return False
    return manager.denoiser_mix.get(key) != mix_of(job.spec)


def _streamed(manager, key: str) -> bool:
    return bool(manager.denoiser_streamed.get(key))


def _stream_to(module, device: str) -> None:
    """Move every tensor of a streamed model that is not a streamed weight.

    The packed quantized buffers stay pinned in host memory, because
    `move_unstreamed_modules_to` skips the streamed linears. Everything else,
    such as the modulation linears, the norms, the embedders, and the LoRA
    factors, follows the device.
    """
    from utils.quant.streaming import move_unstreamed_modules_to

    move_unstreamed_modules_to(module, device)


def _move(manager, key: str, device: str) -> bool:
    module = _module(manager, key)
    if module is None:
        return False
    move = getattr(module, "to", None)
    if not callable(move):
        return False
    move(device)
    return True


def _module(manager, key: str):
    if key == VAE_KEY:
        return manager.vae
    if key.startswith(TEXT_PREFIX):
        return manager.text_encoder
    return manager.denoisers.get(key)


def _module_bytes(module) -> int:
    if module is None:
        return 0
    total = 0
    try:
        for tensor in list(module.parameters()) + list(module.buffers()):
            total += tensor.numel() * tensor.element_size()
    except AttributeError:
        return 0
    return total


def _release_locked(manager, keys: set) -> set:
    dropped = keys & set(manager.loaded_models)
    manager.loaded_models -= set(keys)
    for key in keys:
        if key.startswith(TEXT_PREFIX):
            manager.tokenizer = None
            manager.text_encoder = None
            encoding.attach_text_encoder(manager, None)
        elif key == VAE_KEY:
            manager.vae = None
            encoding.attach_vae(manager, None, None)
        else:
            manager.denoisers.pop(key, None)
            manager.denoiser_mix.pop(key, None)
            manager.denoiser_streamed.pop(key, None)
        manager.model_devices.pop(key, None)
    return dropped


def load(manager, job, keys) -> None:
    """Load the requested keys from storage. The worker calls this on the GPU host."""
    from flux3.config import resolve_model_root

    model_root = resolve_model_root(roots.server_root(manager))
    for key in keys:
        if key == VAE_KEY:
            from flux3.stages import load_vae

            manager.vae = load_vae(model_root / "vae")
        elif key.startswith(TEXT_PREFIX):
            from transformers import Qwen2TokenizerFast

            from flux3.text_encoder.loader import load_flux3_text_encoder

            quant = key[len(TEXT_PREFIX) :]
            print(f"  * loading the text encoder ({quant}) ...")
            manager.tokenizer = Qwen2TokenizerFast.from_pretrained(str(model_root / "text_encoder"))
            manager.text_encoder = load_flux3_text_encoder(model_root / "text_encoder", quant)
        else:
            manager.denoisers[key] = load_denoiser(manager, job.spec)


def load_denoiser(manager, spec: dict):
    """Load the denoiser from storage and inject the LoRA mixture of this job."""
    from flux3.config import resolve_model_root
    from flux3.denoiser.loader import load_flux3_denoiser
    from flux3.lora.inject import apply_loras

    root = roots.server_root(manager)
    print(f"  * loading the gen denoiser for {denoise_key(spec)} ...")
    stream = bool(spec.get("stream_denoiser"))
    if stream:
        print("  * streaming the denoiser blocks from host memory ...")
    transformer = load_flux3_denoiser(
        resolve_model_root(root) / "transformer",
        spec["denoiser_quant"],
        spec["variant"],
        stream_denoiser=stream,
    )
    loras = {
        str(resolve_under(root, path)): strength for path, strength in spec["loras"]
    }
    if loras:
        names = ", ".join(
            f"{path.rsplit('/', 1)[-1]} [{strength:g}]" for path, strength in loras.items()
        )
        print(f"  * injecting loras: {names}")
        apply_loras(transformer, loras)
    return transformer


def _attach_text_service(manager) -> None:
    """Expose the loaded encoder to the trainer through the encoding cache."""
    import torch

    from flux3.inputs import encode_prompt

    tokenizer = manager.tokenizer
    encoder = manager.text_encoder
    device = torch.device("cuda")
    encoder.to(device)

    def service(prompt, max_length):
        embeds, ids = encode_prompt(
            tokenizer, encoder, prompt, device=device, max_length=max_length
        )
        return embeds.to("cpu"), ids.to("cpu")

    encoding.attach_text_encoder(manager, service)


def _attach_vae_services(manager) -> None:
    """Expose the loaded VAE to the trainer through the encoding cache."""
    import torch
    from PIL import Image

    from flux3.inputs import decode_tokens, encode_image_latent, resize_reference

    vae = manager.vae
    device = torch.device("cuda")
    vae.to(device)

    def encoder(image, ref_size):
        if isinstance(image, (str, Path)):
            with Image.open(image) as opened:
                image = opened.convert("RGB")
        tokens, height, width = encode_image_latent(
            vae, resize_reference(image, ref_size), device
        )
        return tokens.to("cpu", torch.bfloat16).contiguous(), height, width

    def decoder(tokens, height, width):
        return decode_tokens(vae, tokens.to(device), height, width)

    encoding.attach_vae(manager, encoder, decoder)
