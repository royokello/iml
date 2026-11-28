from __future__ import annotations

from pathlib import Path

TEXT_ENCODER_OUT_LAYERS = (4, 8, 12, 16, 20, 24, 28, 32)
TEXT_ENCODER_LAYERS = 33
TEXT_PAD_MULTIPLE = 80
IMAGE_ROPE_SCALE = 0.5
SCHEDULER_SHIFT = 6.93
MODEL_DIR = "flux3/model"


def resolve_model_root(root: str | Path) -> Path:
    """Return the Flux 3 model folder for a repo root.

    Args:
        root: The root folder that holds the `flux3` folder.

    Returns:
        The absolute path `<root>/flux3/model`.
    """
    return Path(root).expanduser().resolve() / "flux3" / "model"


def resolve_component_dir(
    root: str | Path | None,
    output: str | Path | None,
    component: str,
    variant: str | None = None,
) -> Path:
    """Return the folder that receives a quantized component file.

    An explicit output folder replaces the project hierarchy. It receives the
    variant folder, and nothing else.

    Args:
        root: The project root, or None when `output` is given.
        output: The destination folder. It overrides `root`, so no `flux3` or
            model folder is added under it.
        component: The component folder name, such as `transformer`.
        variant: The checkpoint variant, or None to skip the variant folder.

    Returns:
        The destination folder.

    Raises:
        ValueError: If both `root` and `output` are None.
    """
    if output is not None:
        folder = Path(output).expanduser().resolve()
    elif root is not None:
        folder = resolve_model_root(root) / component
    else:
        raise ValueError("Either a root or an output folder is required.")
    return folder / variant if variant else folder
