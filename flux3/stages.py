"""One model per stage. Each function does one step of a Flux 3 generation.

Every torch-dependent import is inside a function, so this module imports on a
machine without torch. The manager imports it from a worker, not at serve start.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import TYPE_CHECKING

from flux3.config import resolve_model_root

if TYPE_CHECKING:
    from PIL import Image

PATCH_PIXELS = 16
LATENT_CHANNELS = 128
VAE_TILE_SIZE = 512


def _device():
    import torch

    return torch.device("cuda")


def _on_device(model, device, *, restore=True):
    from flux2.gen import _on_device as move

    return move(model, device, restore=restore)


def load_vae(vae_path: str | Path):
    """Load the Flux 3 VAE in the dtype of the shipped file."""
    from diffusers import AutoencoderKLFlux2

    print("  * loading vae ...")
    return AutoencoderKLFlux2.from_pretrained(str(vae_path), local_files_only=True)


def enable_vae_tiling(vae) -> int:
    """Turn on tiled decode with a tile size that fits a 6 GB card."""
    levels = len(vae.config.block_out_channels) - 1
    vae.tile_sample_min_size = VAE_TILE_SIZE
    vae.tile_latent_min_size = VAE_TILE_SIZE // (2**levels)
    vae.enable_tiling()
    return VAE_TILE_SIZE


def encode_text(
    root: str | Path,
    prompt: str,
    *,
    negative_prompt: str = "",
    max_length: int = 512,
    text_quant: str | None = None,
    use_cfg: bool = False,
    tokenizer=None,
    text_encoder=None,
) -> dict:
    """Encode one prompt. Returns CPU tensors for the caller to store."""
    import torch
    from transformers import Qwen2TokenizerFast

    from flux3.inputs import encode_prompt
    from flux3.text_encoder.loader import load_flux3_text_encoder

    device = _device()
    model_root = resolve_model_root(root)
    owns_tokenizer = tokenizer is None
    owns_encoder = text_encoder is None

    if owns_tokenizer:
        tokenizer = Qwen2TokenizerFast.from_pretrained(str(model_root / "text_encoder"))
    if owns_encoder:
        print("  * loading text encoder ...")
        print(f"    quantization: {text_quant or 'none'}")
        torch.cuda.empty_cache()
        text_encoder = load_flux3_text_encoder(model_root / "text_encoder", text_quant)

    start = time.perf_counter()
    with _on_device(text_encoder, device, restore=not owns_encoder):
        embeds, txt_ids = encode_prompt(
            tokenizer, text_encoder, prompt, device=device, max_length=max_length
        )
        negative_embeds = None
        negative_txt_ids = None
        if use_cfg:
            negative_embeds, negative_txt_ids = encode_prompt(
                tokenizer, text_encoder, negative_prompt or "", device=device, max_length=max_length
            )
        torch.cuda.synchronize(device)
    print(f"    encode time: {time.perf_counter() - start:.3f}s")

    result = {
        "embeds": embeds.to("cpu"),
        "txt_ids": txt_ids.to("cpu"),
        "negative_embeds": None if negative_embeds is None else negative_embeds.to("cpu"),
        "negative_txt_ids": None if negative_txt_ids is None else negative_txt_ids.to("cpu"),
    }
    if owns_tokenizer:
        del tokenizer
    if owns_encoder:
        print("  * clearing encoder ...")
        del text_encoder
        torch.cuda.empty_cache()
    return result


def encode_references(
    root: str | Path,
    paths,
    *,
    ref_size: int,
    vae=None,
) -> list[dict]:
    """Encode reference images. Returns CPU tokens and the latent height and width."""
    from PIL import Image

    from flux3.inputs import encode_image_latent, prepare_image_ids, resize_reference

    device = _device()
    model_root = resolve_model_root(root)
    owns_vae = vae is None
    if vae is None:
        vae = load_vae(model_root / "vae")

    result = []
    with _on_device(vae, device, restore=not owns_vae):
        for index, path in enumerate(paths):
            with Image.open(path) as opened:
                reference = resize_reference(opened.convert("RGB"), ref_size)
            tokens, height, width = encode_image_latent(vae, reference, device)
            result.append(
                {
                    "tokens": tokens.to("cpu").contiguous(),
                    "ids": prepare_image_ids(int(height), int(width), layer=-(1 + index)),
                    "height": int(height),
                    "width": int(width),
                }
            )
    if owns_vae:
        del vae
    return result


def make_latents(width: int, height: int, seed: int, steps: int = 16) -> dict:
    """Build the noise, the position ids, and the sigmas for one run."""
    import torch

    from flux3.inputs import build_sigmas, prepare_image_ids

    grid_h = int(height) // PATCH_PIXELS
    grid_w = int(width) // PATCH_PIXELS
    if grid_h < 1 or grid_w < 1:
        raise ValueError(f"width and height must be at least {PATCH_PIXELS}.")
    generator = torch.Generator("cpu").manual_seed(int(seed))
    latents = torch.randn(
        (grid_h * grid_w, LATENT_CHANNELS), generator=generator, dtype=torch.float32
    )
    return {
        "latents": latents[None],
        "img_ids": prepare_image_ids(grid_h, grid_w),
        "sigmas": build_sigmas(steps),
        "grid_h": grid_h,
        "grid_w": grid_w,
    }


def denoise_latents(
    denoiser,
    *,
    latents,
    sigmas,
    embeds,
    txt_ids,
    img_ids,
    cond_parts=None,
    neg=None,
    guidance_scale: float = 1.0,
    governor=None,
    progress=None,
):
    """Run the Euler loop on the device. Returns the denoised tokens."""
    from flux3.gen import denoise

    device = _device()
    parts = None
    if cond_parts is not None:
        parts = [
            (tokens.to(device), ids.to(device), drop)
            for tokens, ids, drop in cond_parts
        ]
    return denoise(
        denoiser,
        latents.to(device),
        sigmas.to(device),
        embeds=embeds,
        txt_ids=txt_ids,
        img_ids=img_ids.to(device),
        cond_parts=parts,
        neg=neg,
        guidance_scale=guidance_scale,
        governor=governor,
        progress=progress,
    )


def decode_latents(
    root: str | Path,
    latents,
    grid_h: int,
    grid_w: int,
    *,
    vae=None,
    tiling: bool = False,
) -> "Image.Image":
    """Decode the final token block into an image."""
    from flux3.inputs import decode_tokens

    device = _device()
    model_root = resolve_model_root(root)
    owns_vae = vae is None
    if vae is None:
        vae = load_vae(model_root / "vae")
    if tiling:
        tile = enable_vae_tiling(vae)
        print(f"  * tiling: on, {tile}px tiles")
    with _on_device(vae, device, restore=not owns_vae):
        return decode_tokens(vae, latents.to(device), grid_h, grid_w)
