from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image

from video.character.image import flatten_alpha, resize_long_side

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
_PRECISIONS = {"fp32": "float32", "fp16": "float16"}

__all__ = [
    "Encoder",
    "load_encoder",
]


class Encoder:
    """DINOv2 patch-token encoder."""

    def __init__(self, model: object, device: str, dtype: object) -> None:
        self.model = model
        self.device = device
        self.dtype = dtype
        self.prefix_tokens = 1 + int(
            getattr(getattr(model, "config", None), "num_register_tokens", 0) or 0
        )

    def _tensor_for(self, image: Image.Image, long_side: int) -> object:
        import torch

        resized = resize_long_side(flatten_alpha(image), long_side)
        array = np.asarray(resized, dtype=np.float32) / 255.0
        array = (array - IMAGENET_MEAN) / IMAGENET_STD
        array = np.ascontiguousarray(array.transpose(2, 0, 1))
        return torch.from_numpy(array).to(device=self.device, dtype=self.dtype), resized.size

    def encode(self, images: Sequence[Image.Image], long_side: int) -> np.ndarray:
        """Encode images into L2-normalized patch tokens.

        Args:
            images: Images that all resize to the same shape. Frames from one
                video satisfy this. Encode a reference crop on its own.
            long_side: Target length of the long side in pixels.

        Returns:
            `[B, N, D]` float32 patch tokens, normalized per token.

        Raises:
            ValueError: If the images resize to different shapes.
        """
        import torch

        if not images:
            raise ValueError("encode needs at least one image")
        tensors = []
        shape: tuple[int, int] | None = None
        for image in images:
            tensor, size = self._tensor_for(image, long_side)
            if shape is None:
                shape = size
            elif size != shape:
                raise ValueError(
                    f"batch images resize to different shapes: {shape} and {size}; "
                    "encode them separately"
                )
            tensors.append(tensor)
        batch = torch.stack(tensors)
        with torch.inference_mode():
            hidden = self.model(pixel_values=batch).last_hidden_state
        tokens = hidden[:, self.prefix_tokens :, :].float().cpu().numpy()
        norms = np.linalg.norm(tokens, axis=-1, keepdims=True)
        return (tokens / np.maximum(norms, 1e-12)).astype(np.float32)


def load_encoder(
    model_id: str | Path,
    device: str | None = None,
    precision: str = "fp32",
) -> Encoder:
    """Load a DINOv2 encoder from a local folder or a Hugging Face id.

    Args:
        model_id: Local snapshot folder or model id.
        device: `cuda`, `cpu`, or `None` to prefer CUDA.
        precision: `fp32` or `fp16`.

    Returns:
        An eval-mode `Encoder`.

    Raises:
        ValueError: If `precision` is not `fp32` or `fp16`.
    """
    import torch
    from transformers import AutoModel

    if precision not in _PRECISIONS:
        raise ValueError(
            f"precision must be one of {sorted(_PRECISIONS)}, got {precision!r}"
        )
    dtype = getattr(torch, _PRECISIONS[precision])
    target = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = AutoModel.from_pretrained(str(model_id))
    model = model.to(device=target, dtype=dtype)
    model.eval()
    return Encoder(model, target, dtype)
