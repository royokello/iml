"""Parse external LoRA checkpoints into Flux 3 model module names.

Two key layouts are accepted:

- The ComfyUI and ai-toolkit layout, which prefixes every name with
  `diffusion_model.` and spells the modules `q_proj`, `k_proj`, `v_proj`,
  `attn_out`, `mlp_in`, and `mlp_out`.
- The repo layout, which stores bare `lora_A` and `lora_B` keys per module.

Flux 3 needs no SwiGLU fusion. `ff.linear_in` already writes both halves of the
gate into one projection, so the checkpoint's `mlp_in` maps to it one to one.

The header reader does not import torch, so the parser runs without a GPU.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from flux3.lora.config import FLUX3_LORA_TARGETS
from utils.safetensors_io import TensorFile

_PREFIX = "diffusion_model."

# The checkpoint family, mapped to the module name the denoiser builds.
_FAMILY = {
    "content_mode_blocks": "mode_blocks",
    "single_blocks": "single_transformer_blocks",
    "txt_mode_blocks": "txt_mode_blocks",
}

# The checkpoint leaf, mapped to the module path inside a block.
_LEAF = {
    "q_proj": "attn.to_q",
    "k_proj": "attn.to_k",
    "v_proj": "attn.to_v",
    "attn_out": "attn.to_out",
    "mlp_in": "ff.linear_in",
    "mlp_out": "ff.linear_out",
}

_FACTORS = (
    (".lora_A.weight", "lora_A.weight"),
    (".lora_B.weight", "lora_B.weight"),
    (".alpha", "alpha"),
)


@dataclass(frozen=True)
class LoraEntry:
    """One model module and the checkpoint tensors that feed it.

    Attributes:
        module: The model module path, such as
            `single_transformer_blocks.0.attn.to_q`.
        a_key: The checkpoint tensor for the down factor.
        b_key: The checkpoint tensor for the up factor.
        alpha_key: The per-module alpha tensor, or None.
    """

    module: str
    a_key: str
    b_key: str
    alpha_key: str | None = None


@dataclass(frozen=True)
class LoraFile:
    """A parsed LoRA checkpoint.

    Attributes:
        path: The checkpoint path.
        format: `comfy` or `native`.
        rank: The largest module rank in the file.
        alpha: The file alpha. The rank when the file stores none.
        entries: Module path to entry.
    """

    path: Path
    format: str
    rank: int
    alpha: float
    entries: dict[str, LoraEntry]


def _module_name(body: str) -> str | None:
    """Map one checkpoint body to a Flux 3 module path.

    Args:
        body: The key with the prefix and the factor suffix removed.

    Returns:
        The module path, or None when the name is not a Flux 3 module.
    """
    parts = body.split(".")
    if len(parts) < 2:
        return None

    leaf = _LEAF.get(parts[-1])
    if leaf is not None:
        parts = parts[:-1] + leaf.split(".")

    family = _FAMILY.get(parts[0])
    if family is None and parts[0] in _FAMILY.values():
        family = parts[0]
    if family is None:
        return None
    parts[0] = family
    module = ".".join(parts)

    for target in FLUX3_LORA_TARGETS:
        if module.endswith(f".{target}"):
            return module
        head, _, tail = module.rpartition(".")
        if tail.isdigit() and head.endswith(f".{target}"):
            return module
    return None


def parse_lora_keys(keys: list[str] | tuple[str, ...]) -> dict[str, LoraEntry]:
    """Group a checkpoint's tensor names by model module.

    Args:
        keys: The tensor names.

    Returns:
        Module path to entry, in file order.

    Raises:
        ValueError: If a name is unsupported or a module lacks a factor.
    """
    grouped: dict[str, dict[str, str]] = {}
    rejected: list[str] = []

    for key in keys:
        body = key.removeprefix(_PREFIX)
        field = None
        for suffix, field_name in _FACTORS:
            if body.endswith(suffix):
                body = body[: -len(suffix)]
                field = field_name
                break
        if field is None:
            rejected.append(key)
            continue

        module = _module_name(body)
        if module is None:
            rejected.append(key)
            continue

        bucket = grouped.setdefault(module, {})
        if field in bucket:
            raise ValueError(f"LoRA tensor {key!r} names module {module!r} twice.")
        bucket[field] = key

    if rejected:
        listed = ", ".join(sorted(rejected))
        raise ValueError(f"Unsupported LoRA tensors: {listed}")

    entries: dict[str, LoraEntry] = {}
    for module, fields in grouped.items():
        if "lora_A.weight" not in fields or "lora_B.weight" not in fields:
            raise ValueError(f"LoRA module {module!r} lacks a down or up tensor.")
        entries[module] = LoraEntry(
            module=module,
            a_key=fields["lora_A.weight"],
            b_key=fields["lora_B.weight"],
            alpha_key=fields.get("alpha"),
        )
    return entries


def read_lora_file(path: str | Path) -> LoraFile:
    """Read a LoRA checkpoint's names, format, rank, and alpha.

    Args:
        path: The checkpoint path.

    Returns:
        The parsed file.

    Raises:
        FileNotFoundError: If the file is missing.
        ValueError: If a name is unsupported or the file holds no module.
    """
    tensor_file = TensorFile(path)
    keys = tensor_file.keys()
    entries = parse_lora_keys(keys)
    if not entries:
        raise ValueError(f"LoRA checkpoint holds no modules: {path}")

    rank = max(
        int(tensor_file.info(entry.a_key)["shape"][0]) for entry in entries.values()
    )

    metadata = tensor_file.metadata()
    raw_alpha = metadata.get("alpha") or metadata.get("ss_network_alpha")
    alpha = float(rank) if raw_alpha is None else float(raw_alpha)

    checkpoint_format = "comfy" if any(key.startswith(_PREFIX) for key in keys) else "native"
    return LoraFile(
        path=Path(path),
        format=checkpoint_format,
        rank=rank,
        alpha=alpha,
        entries=entries,
    )


__all__ = ["LoraEntry", "LoraFile", "parse_lora_keys", "read_lora_file"]
