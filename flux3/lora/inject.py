"""Inject external LoRA checkpoints into the Flux 3 denoiser.

The base linears stay as they are. A `TrainableLoraLinear` wrapper adds a
rank-limited branch beside each one, which works for `nn.Linear` and for
`QuantizedLinear` alike.

Every checkpoint owns its own block of rank slots. The factors are built at the
sum of the ranks, and block multiplication makes the product the sum of the
checkpoint updates, with no cross terms between them.

Strength and alpha fold into the square root of both factors, and the wrapper
scaling stays 1. That keeps the arithmetic linear in `alpha / rank * strength`.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING

from flux3.lora.config import FLUX3_LORA_TARGETS
from flux3.lora.formats import LoraEntry, LoraFile, read_lora_file
from utils.safetensors_io import TensorFile

if TYPE_CHECKING:
    import torch

    from flux2.lora.model import TrainableLoraLinear

__all__ = ["apply_loras", "load_lora", "resolve_module_name"]


def resolve_module_name(available: Iterable[str], module: str) -> str | None:
    """Return the model module a parsed checkpoint module feeds.

    A checkpoint names the output projection `attn.to_out`, but the model keeps
    it in a `ModuleList` as `attn.to_out.0`.

    Args:
        available: The injected module paths.
        module: The parsed module path.

    Returns:
        The matching model path, or None when the model has no such module.
    """
    names = available.keys() if isinstance(available, Mapping) else available
    names = list(names)
    if module in names:
        return module
    if module.endswith(".attn.to_out"):
        for name in names:
            if name.startswith(f"{module}."):
                return name
    return None


def _wrappers(model: torch.nn.Module) -> dict[str, TrainableLoraLinear]:
    """Return the LoRA modules of a model, keyed by module path.

    Args:
        model: The injected model.

    Returns:
        Module path to wrapper.
    """
    from flux2.lora.model import TrainableLoraLinear

    return {
        name: module
        for name, module in model.named_modules()
        if isinstance(module, TrainableLoraLinear)
    }


def _down_and_up(
    tensor_file: TensorFile,
    entry: LoraEntry,
    wrapper: TrainableLoraLinear,
    path: Path,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Read one module's factors and check them against the base module.

    Args:
        tensor_file: The open checkpoint.
        entry: The parsed module entry.
        wrapper: The injected module.
        path: The checkpoint path, used in error messages.

    Returns:
        The down and up factors, shaped for the base module.

    Raises:
        RuntimeError: If a factor shape does not fit the base module.
    """
    import torch

    down = tensor_file.read(entry.a_key).to(torch.float32)
    up = tensor_file.read(entry.b_key).to(torch.float32)
    rank = int(down.shape[0])
    if int(up.shape[1]) != rank:
        raise RuntimeError(
            f"LoRA factors for {entry.module!r} in {path} have shapes "
            f"{tuple(down.shape)} and {tuple(up.shape)}, which disagree on the rank."
        )
    if int(down.shape[1]) != wrapper.in_features:
        raise RuntimeError(
            f"LoRA module {entry.module!r} in {path} is shaped for "
            f"{down.shape[1]} inputs, but the model reports {wrapper.in_features}."
        )
    if int(up.shape[0]) != wrapper.out_features:
        raise RuntimeError(
            f"LoRA module {entry.module!r} in {path} writes {up.shape[0]} outputs, "
            f"but the model reports {wrapper.out_features}."
        )
    return down, up


def _add_file(
    wrappers: dict[str, TrainableLoraLinear],
    rank: int,
    lora: LoraFile,
    strength: float,
    offset: int = 0,
) -> None:
    """Add one checkpoint into an injected model.

    Args:
        wrappers: The model's LoRA modules, keyed by path.
        rank: The wrapper rank, the sum of the rank of every checkpoint.
        lora: The parsed checkpoint.
        strength: The checkpoint strength.
        offset: The first rank slot of this checkpoint's block.

    Raises:
        RuntimeError: If the model lacks a module, a factor does not fit, or
            the checkpoint block reaches past the wrapper rank.
    """
    import torch

    tensor_file = TensorFile(lora.path)
    for module, entry in lora.entries.items():
        name = resolve_module_name(wrappers, module)
        if name is None:
            raise RuntimeError(
                f"LoRA module {module!r} is not in the model: {lora.path}"
            )
        wrapper = wrappers[name]
        down, up = _down_and_up(tensor_file, entry, wrapper, lora.path)
        module_rank = int(down.shape[0])
        if offset + module_rank > rank:
            raise RuntimeError(
                f"LoRA checkpoint {lora.path} needs rank slots "
                f"{offset} to {offset + module_rank}, but the wrapper rank is {rank}."
            )

        if entry.alpha_key is None:
            alpha = lora.alpha
        else:
            alpha = float(tensor_file.read(entry.alpha_key).reshape(-1)[0])
        factor = (alpha / module_rank) * strength
        if factor == 0.0:
            continue
        root = factor**0.5

        device = wrapper.lora_A.device
        dtype = wrapper.lora_A.dtype
        padded_a = torch.zeros((rank, wrapper.in_features), device=device, dtype=dtype)
        padded_a[offset : offset + module_rank] = down.to(device=device, dtype=dtype) * root
        padded_b = torch.zeros((wrapper.out_features, rank), device=device, dtype=dtype)
        padded_b[:, offset : offset + module_rank] = up.to(device=device, dtype=dtype) * root

        wrapper.lora_A.data.add_(padded_a)
        wrapper.lora_B.data.add_(padded_b)


def load_lora(
    model: torch.nn.Module,
    lora: LoraFile,
    *,
    strength: float = 1.0,
) -> None:
    """Replace the factors of an injected model with one checkpoint.

    Args:
        model: The injected model.
        lora: The parsed checkpoint.
        strength: The checkpoint strength.

    Raises:
        RuntimeError: If the model has no LoRA modules, or the checkpoint rank
            is larger than the injected rank.
    """
    if strength < 0:
        raise ValueError(f"Negative LoRA strength is not supported: {strength}")
    wrappers = _wrappers(model)
    if not wrappers:
        raise RuntimeError("The model has no LoRA modules to load into.")
    rank = int(next(iter(wrappers.values())).lora_A.shape[0])
    if lora.rank > rank:
        raise RuntimeError(
            f"LoRA checkpoint {lora.path} has rank {lora.rank}, "
            f"but the injected modules use rank {rank}."
        )
    for wrapper in wrappers.values():
        wrapper.lora_A.data.zero_()
        wrapper.lora_B.data.zero_()
    _add_file(wrappers, rank, lora, strength)


def apply_loras(
    model: torch.nn.Module,
    loras: Mapping[str, float],
    *,
    training: bool = False,
) -> int:
    """Inject LoRA modules and add one or more checkpoints into them.

    Args:
        model: The denoiser, quantized or not.
        loras: Checkpoint path to strength. The strength multiplies that
            checkpoint's contribution.
        training: Keep the factors in float32. False stores them in the model
            dtype, which halves their footprint and removes a cast from every
            forward call. The branch computes in the model dtype either way.

    Returns:
        The number of injected modules.

    Raises:
        FileNotFoundError: If a checkpoint is missing.
        ValueError: If a strength is negative.
        RuntimeError: If a module is absent from the model, or a factor shape
            does not fit it.
    """
    if not loras:
        return 0

    model_dtype = next(
        (parameter.dtype for parameter in model.parameters() if parameter.is_floating_point()),
        None,
    )

    files: list[tuple[LoraFile, float]] = []
    for raw_path, strength in loras.items():
        path = Path(raw_path).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"LoRA checkpoint not found: {path}")
        if strength < 0:
            raise ValueError(f"Negative LoRA strength is not supported: {strength}")
        files.append((read_lora_file(path), float(strength)))

    from flux2.lora.model import inject_trainable_lora_modules

    rank = sum(lora.rank for lora, _ in files)
    injected = inject_trainable_lora_modules(
        model,
        target_linear_names=FLUX3_LORA_TARGETS,
        rank=rank,
        alpha=rank,
    )
    wrappers = _wrappers(model)
    for wrapper in wrappers.values():
        wrapper.lora_A.data.zero_()
        wrapper.lora_B.data.zero_()
        wrapper.alpha = rank
        wrapper.scaling = 1.0

    offset = 0
    for lora, strength in files:
        print(
            f"    {lora.path.name} [{strength:.2f}] format={lora.format} "
            f"rank={lora.rank} alpha={lora.alpha:g}",
            flush=True,
        )
        _add_file(wrappers, rank, lora, strength, offset=offset)
        offset += lora.rank

    if not training and model_dtype is not None:
        for wrapper in wrappers.values():
            wrapper.lora_A.data = wrapper.lora_A.data.to(model_dtype)
            wrapper.lora_B.data = wrapper.lora_B.data.to(model_dtype)

    return len(injected)
