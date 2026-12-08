"""Flux 3 encoder adapters for the unified dataset.

Build the two adapters from the model folder, then pass them to
`dataset.core.create_dataset`. The dataset knows nothing about flux 3.
"""

from __future__ import annotations

import time
from pathlib import Path

import torch

from dataset.core import Dataset, create_dataset


class Flux3TextEncoder:
    """Encode prompts with the flux 3 Qwen text encoder.

    The tokenizer and the weights load on first use. `free` drops them, which
    is the dataset's startup behavior after the caption pass.
    """

    def __init__(
        self,
        model_root: Path,
        text_quant: str | None,
        max_length: int,
        encode=None,
    ) -> None:
        self.model_root = Path(model_root)
        self.text_quant = text_quant
        self.max_length = max_length
        self._encode = encode
        self._tokenizer = None
        self._encoder = None

    def _load(self) -> None:
        if self._encoder is not None:
            return
        from transformers import Qwen2TokenizerFast

        from flux3.text_encoder.loader import load_flux3_text_encoder

        start = time.perf_counter()
        self._tokenizer = Qwen2TokenizerFast.from_pretrained(str(self.model_root / "text_encoder"))
        self._encoder = load_flux3_text_encoder(self.model_root / "text_encoder", self.text_quant).to("cuda")
        print(f"Text Encoder loaded in {time.perf_counter() - start:.3f}s")

    def encode(self, prompt: str):
        from flux3.inputs import encode_prompt, prepare_text_ids

        if self._encode is not None:
            embeds, _ = self._encode(prompt, self.max_length)
            embed = embeds.squeeze(0).to("cpu", torch.bfloat16).contiguous()
            return embed, prepare_text_ids(embed.shape[0])
        self._load()
        embeds, _ = encode_prompt(
            self._tokenizer,
            self._encoder,
            prompt,
            device=torch.device("cuda"),
            max_length=self.max_length,
        )
        embed = embeds.squeeze(0).to("cpu", torch.bfloat16).contiguous()
        return embed, prepare_text_ids(embed.shape[0])

    def ids(self, length: int):
        from flux3.inputs import prepare_text_ids

        return prepare_text_ids(length)

    def free(self) -> None:
        if self._encode is not None:
            return
        self._tokenizer = None
        self._encoder = None
        torch.cuda.empty_cache()


class Flux3ImageEncoder:
    """Encode images with the flux 3 VAE.

    The VAE loads on first use. It runs on the GPU when the dataset caches
    images, and on the CPU otherwise, so a run without caches uses no extra
    VRAM.
    """

    def __init__(self, model_root: Path, *, use_gpu: bool, encode=None) -> None:
        self._vae_path = Path(model_root) / "vae"
        self._use_gpu = use_gpu
        self._device = torch.device("cuda" if use_gpu else "cpu")
        self._encode = encode
        self._vae = None

    def _load(self):
        if self._vae is None:
            from flux3.gen import _load_vae

            start = time.perf_counter()
            self._vae = _load_vae(self._vae_path).to(self._device)
            print(f"VAE loaded on {self._device.type} in {time.perf_counter() - start:.3f}s")
        return self._vae

    def encode(self, image, short_side: int, role: int):
        from flux3.inputs import encode_image_latent, prepare_image_ids, resize_reference

        if self._encode is not None:
            tokens, height, width = self._encode(image, short_side)
            tokens = tokens.to("cpu", torch.bfloat16).contiguous()
            return tokens, prepare_image_ids(height, width, layer=role), height, width
        vae = self._load()
        resized = resize_reference(image, short_side)
        tokens, height, width = encode_image_latent(vae, resized, self._device)
        tokens = tokens.to("cpu", torch.bfloat16).contiguous()
        return tokens, prepare_image_ids(height, width, layer=role), height, width

    def ids(self, height: int, width: int, role: int):
        from flux3.inputs import prepare_image_ids

        return prepare_image_ids(height, width, layer=role)

    def free(self) -> None:
        if self._encode is not None:
            return
        self._vae = None
        torch.cuda.empty_cache()


def build_flux3_text_encoder(
    model_root: Path, text_quant: str | None, max_length: int, encode=None
) -> Flux3TextEncoder:
    """Return the flux 3 text encoder adapter."""
    return Flux3TextEncoder(model_root, text_quant, max_length, encode=encode)


def build_flux3_image_encoder(model_root: Path, *, use_gpu: bool, encode=None) -> Flux3ImageEncoder:
    """Return the flux 3 image encoder adapter."""
    return Flux3ImageEncoder(model_root, use_gpu=use_gpu, encode=encode)


def create_flux3_dataset(
    model_root: Path,
    text_quant: str | None,
    sources_dirpath: Path,
    trigger: str,
    target_resolution: int,
    reference_resolution: int,
    *,
    target_script: Path | str | None = None,
    ref_script: Path | str | None = None,
    cache_text: bool = False,
    cache_images: bool = False,
    cache_location: str = "memory",
    target_upscale: bool = False,
    ref_upscale: bool = False,
    shuffle: bool = False,
    seed: int = 19930625,
    max_length: int = 512,
    text_encoder_service=None,
    vae_encoder_service=None,
) -> Dataset:
    """Build the flux 3 adapters and return the unified dataset."""
    model_root = Path(model_root)
    text_encoder = build_flux3_text_encoder(
        model_root, text_quant, max_length, encode=text_encoder_service
    )
    image_encoder = build_flux3_image_encoder(
        model_root, use_gpu=cache_images, encode=vae_encoder_service
    )
    return create_dataset(
        sources_dirpath,
        trigger,
        target_resolution,
        reference_resolution,
        text_encoder,
        image_encoder,
        target_script=target_script,
        ref_script=ref_script,
        cache_tag="flux3",
        max_length=max_length,
        cache_text=cache_text,
        cache_images=cache_images,
        cache_location=cache_location,
        target_upscale=target_upscale,
        ref_upscale=ref_upscale,
        shuffle=shuffle,
        seed=seed,
    )
