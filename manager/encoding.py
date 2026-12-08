"""The shared encoders and their host-side caches. Every function takes the manager."""

from __future__ import annotations

import threading
from collections import OrderedDict
from pathlib import Path


def attach(manager, text_encoder_service, vae_encoder_service, vae_decoder_service) -> None:
    attach_text_encoder(manager, text_encoder_service)
    attach_vae(manager, vae_encoder_service, vae_decoder_service)


def attach_text_encoder(manager, service) -> None:
    manager.text_encoder_service = service


def attach_vae(manager, encoder, decoder) -> None:
    manager.vae_encoder_service = encoder
    manager.vae_decoder_service = decoder


def text_encoder_service(manager, prompt: str, max_length: int = 512):
    if manager.text_encoder_service is None:
        raise RuntimeError("the encoders are not attached")
    key = (prompt, max_length)
    with manager.text_lock:
        if key in manager.text_cache:
            manager.text_cache.move_to_end(key)
            manager.cache_stats["text"][0] += 1
            return manager.text_cache[key]
        manager.cache_stats["text"][1] += 1
        value = manager.text_encoder_service(prompt, max_length)
        _put(manager, manager.text_cache, key, value)
        return value


def vae_encoder_service(manager, image, ref_size: int):
    if manager.vae_encoder_service is None:
        raise RuntimeError("the encoders are not attached")
    if not isinstance(image, (str, Path)):
        return manager.vae_encoder_service(image, ref_size)
    resolved = Path(image).resolve()
    key = (str(resolved), resolved.stat().st_mtime_ns, ref_size)
    with manager.image_lock:
        if key in manager.image_cache:
            manager.image_cache.move_to_end(key)
            manager.cache_stats["image"][0] += 1
            return manager.image_cache[key]
        manager.cache_stats["image"][1] += 1
    value = manager.vae_encoder_service(resolved, ref_size)
    with manager.image_lock:
        _put(manager, manager.image_cache, key, value)
    return value


def vae_decoder_service(manager, tokens, height: int, width: int):
    if manager.vae_decoder_service is None:
        raise RuntimeError("the encoders are not attached")
    return manager.vae_decoder_service(tokens, height, width)


def cache_info(manager) -> dict:
    return {
        "text": tuple(manager.cache_stats["text"]),
        "image": tuple(manager.cache_stats["image"]),
    }


def _put(manager, store: OrderedDict, key, value) -> None:
    store[key] = value
    store.move_to_end(key)
    while len(store) > manager.cache_size:
        store.popitem(last=False)
