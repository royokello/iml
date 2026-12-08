"""The manager state. Behaviour lives in functions in the other modules."""

from __future__ import annotations

import threading
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path


def _default_id() -> str:
    return uuid.uuid4().hex[:12]


@dataclass
class Manager:
    config: dict
    device: object
    config_path: Path | None = None
    cache_size: int = 256
    now: object = time.time
    new_id: object = _default_id
    jobs: list = field(default_factory=list)
    requests: dict = field(default_factory=dict)
    text_cache: OrderedDict = field(default_factory=OrderedDict)
    image_cache: OrderedDict = field(default_factory=OrderedDict)
    cache_stats: dict = field(default_factory=lambda: {"text": [0, 0], "image": [0, 0]})
    lock: object = field(default_factory=threading.RLock)
    text_lock: object = field(default_factory=threading.Lock)
    image_lock: object = field(default_factory=threading.Lock)
    text_encoder_service: object = None
    vae_encoder_service: object = None
    vae_decoder_service: object = None
    imports: dict = field(default_factory=dict)
    loaded_models: set = field(default_factory=set)
    model_lock: object = field(default_factory=threading.RLock)
    model_loader: object = None
    tokenizer: object = None
    text_encoder: object = None
    vae: object = None
    denoisers: dict = field(default_factory=dict)
    denoiser_mix: dict = field(default_factory=dict)
    denoiser_streamed: dict = field(default_factory=dict)
    model_devices: dict = field(default_factory=dict)
    governor: object = None
    log_handles: dict = field(default_factory=dict)
    started: bool = False
    thread: object = None
    stop_event: object = field(default_factory=threading.Event)
    runner: object = None
