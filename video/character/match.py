from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

__all__ = [
    "Assignment",
    "Box",
    "assign_frame",
    "box_for_mask",
    "choose",
    "components",
    "dilate",
    "pooled_score",
    "similarity_map",
]

_NEIGHBOURS = ((-1, 0), (1, 0), (0, -1), (0, 1))


def _normalize_rows(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.maximum(norms, 1e-12)


def similarity_map(
    frame_patches: np.ndarray,
    reference_patches: np.ndarray,
) -> np.ndarray:
    """Return the best reference match for every frame patch.

    Args:
        frame_patches: `[Nf, D]` frame patch vectors.
        reference_patches: `[Nr, D]` reference patch vectors. Both inputs are
            normalized inside the function, so raw vectors are fine.

    Returns:
        `[Nf]` float32 cosine similarities, each the maximum over the reference
        patches.

    Raises:
        ValueError: If an input is not 2-D, or the vector widths differ.
    """
    if frame_patches.ndim != 2:
        raise ValueError(f"frame_patches must be 2-D, got shape {frame_patches.shape}")
    if reference_patches.ndim != 2:
        raise ValueError(
            f"reference_patches must be 2-D, got shape {reference_patches.shape}"
        )
    if frame_patches.shape[1] != reference_patches.shape[1]:
        raise ValueError(
            "vector width mismatch: "
            f"{frame_patches.shape[1]} != {reference_patches.shape[1]}"
        )
    if reference_patches.shape[0] == 0:
        return np.zeros(frame_patches.shape[0], dtype=np.float32)

    frame = _normalize_rows(frame_patches.astype(np.float32, copy=False))
    reference = _normalize_rows(reference_patches.astype(np.float32, copy=False))
    scores = (frame @ reference.T).max(axis=1)
    return scores.astype(np.float32)


def dilate(grid: np.ndarray, radius: int) -> np.ndarray:
    """Grow every True cell into a square of `radius` cells.

    Args:
        grid: Boolean `[H, W]` mask.
        radius: How many cells to grow in each direction. Zero copies the mask.

    Returns:
        A new boolean mask of the same shape.
    """
    mask = grid.astype(bool, copy=False)
    if radius <= 0:
        return mask.copy()
    height, width = mask.shape
    padded = np.zeros((height + 2 * radius, width + 2 * radius), dtype=bool)
    padded[radius : radius + height, radius : radius + width] = mask
    grown = np.zeros((height, width), dtype=bool)
    for offset_y in range(-radius, radius + 1):
        for offset_x in range(-radius, radius + 1):
            grown |= padded[
                radius + offset_y : radius + offset_y + height,
                radius + offset_x : radius + offset_x + width,
            ]
    return grown


def components(mask: np.ndarray, min_cells: int) -> list[np.ndarray]:
    """Return the 4-connected regions of a boolean mask.

    Args:
        mask: Boolean `[H, W]` mask.
        min_cells: Regions with fewer True cells are dropped.

    Returns:
        One boolean `[H, W]` mask per region, in row-major scan order.
    """
    source = mask.astype(bool, copy=False)
    height, width = source.shape
    visited = np.zeros((height, width), dtype=bool)
    regions: list[np.ndarray] = []

    for start_y in range(height):
        for start_x in range(width):
            if not source[start_y, start_x] or visited[start_y, start_x]:
                continue
            visited[start_y, start_x] = True
            stack = [(start_y, start_x)]
            cells: list[tuple[int, int]] = []
            while stack:
                cell_y, cell_x = stack.pop()
                cells.append((cell_y, cell_x))
                for offset_y, offset_x in _NEIGHBOURS:
                    next_y = cell_y + offset_y
                    next_x = cell_x + offset_x
                    if (
                        0 <= next_y < height
                        and 0 <= next_x < width
                        and source[next_y, next_x]
                        and not visited[next_y, next_x]
                    ):
                        visited[next_y, next_x] = True
                        stack.append((next_y, next_x))
            if len(cells) >= min_cells:
                region = np.zeros((height, width), dtype=bool)
                for cell_y, cell_x in cells:
                    region[cell_y, cell_x] = True
                regions.append(region)
    return regions


@dataclass(frozen=True)
class Box:
    """A matched region in frame pixels. Metadata for the CSV, never a crop."""

    x0: int
    y0: int
    x1: int
    y1: int

    @property
    def width(self) -> int:
        return self.x1 - self.x0

    @property
    def height(self) -> int:
        return self.y1 - self.y0


@dataclass(frozen=True)
class Assignment:
    """One region of a frame matched to one character."""

    character: str
    score: float
    margin: float
    box: Box


def box_for_mask(mask: np.ndarray, frame_w: int, frame_h: int) -> Box:
    """Return the pixel box of the True cells of a grid mask.

    Args:
        mask: Boolean `[H, W]` grid mask.
        frame_w: Frame width in pixels.
        frame_h: Frame height in pixels.

    Returns:
        The clamped box in frame pixels.

    Raises:
        ValueError: If the mask is empty or the frame has no pixels.
    """
    region = mask.astype(bool, copy=False)
    rows, cols = region.shape
    if frame_w <= 0 or frame_h <= 0:
        raise ValueError(f"frame has no pixels: {frame_w}x{frame_h}")
    ys, xs = np.nonzero(region)
    if ys.size == 0:
        raise ValueError("cannot box an empty mask")
    cell_w = frame_w / cols
    cell_h = frame_h / rows
    x0 = int(round(float(xs.min()) * cell_w))
    x1 = int(round(float(xs.max() + 1) * cell_w))
    y0 = int(round(float(ys.min()) * cell_h))
    y1 = int(round(float(ys.max() + 1) * cell_h))
    return Box(
        x0=max(0, min(frame_w, x0)),
        y0=max(0, min(frame_h, y0)),
        x1=max(0, min(frame_w, x1)),
        y1=max(0, min(frame_h, y1)),
    )


def pooled_score(
    frame_patches: np.ndarray,
    reference_patches: np.ndarray,
    mask: np.ndarray,
) -> float:
    """Compare the mean frame vector inside a mask to the mean reference vector.

    Args:
        frame_patches: `[Nf, D]` frame patch vectors.
        reference_patches: `[Nr, D]` reference patch vectors.
        mask: Boolean mask over the frame patches, flat or 2-D.

    Returns:
        The cosine similarity, in `[-1, 1]`. Returns 0.0 for an empty mask.
    """
    flat = mask.reshape(-1).astype(bool, copy=False)
    if flat.shape[0] != frame_patches.shape[0]:
        raise ValueError(
            f"mask covers {flat.shape[0]} patches, frame has {frame_patches.shape[0]}"
        )
    if not flat.any():
        return 0.0
    pooled = frame_patches[flat].astype(np.float32).mean(axis=0, keepdims=True)
    reference = reference_patches.astype(np.float32).mean(axis=0, keepdims=True)
    return float((_normalize_rows(pooled) @ _normalize_rows(reference).T)[0, 0])


def choose(
    scores: dict[str, float],
    threshold: float,
) -> tuple[str | None, float, float]:
    """Pick the highest-scoring character.

    Args:
        scores: One score per character.
        threshold: The minimum score to accept.

    Returns:
        `(name, best, margin)`. `name` is `None` when `scores` is empty or the
        best score is below `threshold`. `margin` is the gap to the second
        score, or the best score when only one character exists.
    """
    if not scores:
        return None, 0.0, 0.0
    ordered = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    name, best = ordered[0]
    margin = best - ordered[1][1] if len(ordered) > 1 else best
    if best < threshold:
        return None, float(best), float(margin)
    return name, float(best), float(margin)


def _grid_for(count: int, grid: tuple[int, int] | None) -> tuple[int, int]:
    if grid is not None:
        rows, cols = grid
        if rows <= 0 or cols <= 0 or rows * cols != count:
            raise ValueError(f"grid {grid} does not cover {count} patches")
        return rows, cols
    root = math.isqrt(count)
    if root * root != count:
        raise ValueError(
            f"cannot infer a square grid for {count} patches; pass grid=(rows, cols)"
        )
    return root, root


def assign_frame(
    heatmaps: dict[str, np.ndarray],
    frame_patches: np.ndarray,
    reference_patches: dict[str, list[np.ndarray]],
    frame_w: int,
    frame_h: int,
    *,
    heat: float,
    min_area: float,
    max_blobs: int,
    threshold: float,
    grid: tuple[int, int] | None = None,
) -> list[Assignment]:
    """Turn per-character heatmaps into assignments for one frame.

    Args:
        heatmaps: One `[Nf]` or `[rows, cols]` similarity map per character.
        frame_patches: `[Nf, D]` frame patch vectors.
        reference_patches: One or more `[Nr, D]` reference arrays per
            character. The best reference for the region sets the score.
        frame_w: Frame width in pixels.
        frame_h: Frame height in pixels.
        heat: Minimum cell value that starts a region.
        min_area: Minimum region area as a fraction of the frame grid.
        max_blobs: Maximum number of regions to assign per frame.
        threshold: Minimum pooled score to accept a character.
        grid: Patch grid as `(rows, cols)`. Inferred when the count is a
            perfect square, which is the case for square frames.

    Returns:
        One `Assignment` per accepted region, largest region first.

    Raises:
        ValueError: If a heatmap size, a reference set, or the grid does not
            match the frame patches.
    """
    if frame_patches.ndim != 2:
        raise ValueError(f"frame_patches must be 2-D, got {frame_patches.shape}")
    count = frame_patches.shape[0]
    rows, cols = _grid_for(count, grid)
    if set(heatmaps) != set(reference_patches):
        raise ValueError(
            "heatmap characters do not match reference characters: "
            f"{sorted(heatmaps)} != {sorted(reference_patches)}"
        )

    regions: list[tuple[int, np.ndarray]] = []
    for heatmap in heatmaps.values():
        flat = np.asarray(heatmap, dtype=np.float32).reshape(-1)
        if flat.shape[0] != count:
            raise ValueError(
                f"heatmap covers {flat.shape[0]} cells, frame has {count}"
            )
        mask = flat.reshape(rows, cols) >= heat
        for region in components(dilate(mask, 1), min_cells=1):
            regions.append((int(region.sum()), region))

    min_cells = min_area * rows * cols
    regions = [item for item in regions if item[0] >= min_cells]
    regions.sort(key=lambda item: item[0], reverse=True)
    regions = regions[: max(0, max_blobs)]

    assignments: list[Assignment] = []
    for _, region in regions:
        scores = {
            name: max(
                pooled_score(frame_patches, patches, region) for patches in references
            )
            for name, references in reference_patches.items()
        }
        name, best, margin = choose(scores, threshold)
        if name is None:
            continue
        assignments.append(
            Assignment(
                character=name,
                score=best,
                margin=margin,
                box=box_for_mask(region, frame_w, frame_h),
            )
        )
    return assignments
