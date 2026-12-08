from __future__ import annotations

import numpy as np
from PIL import Image

PATCH_SIZE = 14
MIN_SIDE = PATCH_SIZE * 2

__all__ = [
    "PATCH_SIZE",
    "content_box",
    "crop_region",
    "flatten_alpha",
    "grid_shape",
    "parse_ratio",
    "resize_long_side",
]


def flatten_alpha(image: Image.Image) -> Image.Image:
    """Return an RGB image with transparency composited on white.

    Args:
        image: Any PIL image.

    Returns:
        The image in RGB mode. Transparent pixels become white.
    """
    if image.mode == "RGB":
        return image
    if image.mode == "RGBA" or (image.mode == "P" and "transparency" in image.info):
        rgba = image.convert("RGBA")
        background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        background.alpha_composite(rgba)
        return background.convert("RGB")
    return image.convert("RGB")


def resize_long_side(image: Image.Image, long_side: int) -> Image.Image:
    """Resize so the long side equals `long_side` and both sides fit the patch grid.

    Args:
        image: The source image.
        long_side: Target length of the long side in pixels.

    Returns:
        The resized image. Both sides are multiples of 14 and at least 28.

    Raises:
        ValueError: If `long_side` is below 28 or the image has no pixels.
    """
    if long_side < MIN_SIDE:
        raise ValueError(f"long_side must be at least {MIN_SIDE}, got {long_side}")
    width, height = image.size
    if width <= 0 or height <= 0:
        raise ValueError(f"image has no pixels: {image.size}")
    scale = long_side / max(width, height)
    new_width = max(2, round(width * scale / PATCH_SIZE)) * PATCH_SIZE
    new_height = max(2, round(height * scale / PATCH_SIZE)) * PATCH_SIZE
    if (new_width, new_height) == (width, height):
        return image
    return image.resize((new_width, new_height), Image.Resampling.LANCZOS)


def grid_shape(image: Image.Image) -> tuple[int, int]:
    """Return the patch grid of an image as `(rows, cols)`."""
    width, height = image.size
    return height // PATCH_SIZE, width // PATCH_SIZE


def _mean(image_array: np.ndarray, rows: slice, cols: slice) -> float:
    return float(image_array[rows, cols].mean())


def content_box(
    image: Image.Image,
    threshold: float = 20.0,
    max_fraction: float = 0.2,
) -> tuple[int, int, int, int]:
    """Return the picture area of a frame, ignoring letterbox and pillarbox bars.

    A bar is a run of near-black rows or columns at an edge. A run longer than
    `max_fraction` of the frame is treated as a dark scene, not a bar.

    Args:
        image: The frame.
        threshold: Mean grey level at or below which a row or column is black.
        max_fraction: Largest bar, as a fraction of the frame side.

    Returns:
        `(x0, y0, x1, y1)` of the picture area, in pixels.
    """
    array = np.asarray(image.convert("L"), dtype=np.float32)
    height, width = array.shape
    limit_y = int(height * max_fraction)
    limit_x = int(width * max_fraction)

    top = 0
    while top < limit_y and _mean(array, slice(top, top + 1), slice(None)) <= threshold:
        top += 1
    if top == limit_y and limit_y < height and _mean(array, slice(top, top + 1), slice(None)) <= threshold:
        top = 0

    bottom = 0
    while bottom < limit_y and _mean(array, slice(height - 1 - bottom, height - bottom), slice(None)) <= threshold:
        bottom += 1
    if bottom == limit_y and limit_y < height and _mean(array, slice(height - 1 - bottom, height - bottom), slice(None)) <= threshold:
        bottom = 0

    left = 0
    while left < limit_x and _mean(array, slice(None), slice(left, left + 1)) <= threshold:
        left += 1
    if left == limit_x and limit_x < width and _mean(array, slice(None), slice(left, left + 1)) <= threshold:
        left = 0

    right = 0
    while right < limit_x and _mean(array, slice(None), slice(width - 1 - right, width - right)) <= threshold:
        right += 1
    if right == limit_x and limit_x < width and _mean(array, slice(None), slice(width - 1 - right, width - right)) <= threshold:
        right = 0

    return left, top, width - right, height - bottom


def crop_region(
    face: tuple[int, int, int, int],
    scale: float,
    ratio: float,
    content: tuple[int, int, int, int],
) -> tuple[int, int, int, int]:
    """Return the crop rectangle of a face.

    Args:
        face: `(x0, y0, x1, y1)` of the face box.
        scale: Crop size as a multiple of the face box.
        ratio: Target width divided by height.
        content: `(x0, y0, x1, y1)` the crop must stay inside.

    Returns:
        `(x0, y0, x1, y1)` of the crop, centered on the face when possible.
    """
    if scale <= 0:
        raise ValueError(f"scale must be > 0, got {scale}")
    if ratio <= 0:
        raise ValueError(f"ratio must be > 0, got {ratio}")
    face_w = face[2] - face[0]
    face_h = face[3] - face[1]
    center_x = (face[0] + face[2]) / 2.0
    center_y = (face[1] + face[3]) / 2.0

    width = max(1.0, face_w * scale)
    height = max(1.0, face_h * scale)
    if width / height > ratio:
        height = width / ratio
    else:
        width = height * ratio

    content_w = content[2] - content[0]
    content_h = content[3] - content[1]
    if width > content_w:
        width = float(content_w)
        height = width / ratio
    if height > content_h:
        height = float(content_h)
        width = height * ratio

    left = center_x - width / 2.0
    top = center_y - height / 2.0
    left = min(max(left, float(content[0])), content[2] - width)
    top = min(max(top, float(content[1])), content[3] - height)
    return (
        int(round(left)),
        int(round(top)),
        int(round(left + width)),
        int(round(top + height)),
    )


def parse_ratio(value: str) -> float:
    """Parse a crop ratio such as `1:1`, `4:5`, `16x9`, or `1.5`.

    Args:
        value: The ratio text.

    Returns:
        Width divided by height.

    Raises:
        ValueError: If the text is not a positive ratio.
    """
    text = value.strip().lower()
    try:
        if ":" in text:
            left, right = text.split(":", 1)
            width, height = float(left), float(right)
        elif "x" in text:
            left, right = text.split("x", 1)
            width, height = float(left), float(right)
        else:
            width, height = float(text), 1.0
    except ValueError as exc:
        raise ValueError(f"invalid ratio: {value!r}") from exc
    if width <= 0 or height <= 0:
        raise ValueError(f"ratio must be positive: {value!r}")
    return width / height
