"""Job specs as dicts."""

from __future__ import annotations

from manager.job import Kind
from manager.manifest import parse_loras as _parse_loras_text

GEN_DEFAULTS = {
    "prompt": "",
    "images": (),
    "ref_drop": (),
    "loras": (),
    "width": 1024,
    "height": 1024,
    "steps": 16,
    "seed": 0,
    "ref_size": 512,
    "stream_denoiser": False,
    "output": "",
    "variant": "distill",
    "denoiser_quant": "q4-max",
    "text_quant": "q8",
}

TRAIN_DEFAULTS = {
    "project": "",
    "sources": None,
    "trigger": "",
    "steps": 512,
    "rank": 16,
    "alpha": 8,
    "lr": 1e-4,
    "target_res": 512,
    "ref_res": 512,
    "denoiser_quant": "q4-max",
    "text_quant": "q8",
    "checkpoint_steps": 256,
    "shuffle": False,
    "seed": 19930625,
    "max_temp": None,
}

DEFAULTS = {Kind.GEN: GEN_DEFAULTS, Kind.TRAIN: TRAIN_DEFAULTS}

REQUIRED = {Kind.GEN: ("prompt", "output"), Kind.TRAIN: ("project", "trigger")}

INT_FIELDS = {
    Kind.GEN: ("width", "height", "steps", "seed", "ref_size"),
    Kind.TRAIN: (
        "steps",
        "rank",
        "alpha",
        "target_res",
        "ref_res",
        "checkpoint_steps",
        "seed",
        "max_temp",
    ),
}


class SpecError(ValueError):
    """A job spec is missing a field, has an unknown one, or holds a bad value."""


def parse_loras(text: str) -> tuple[tuple[str, float], ...]:
    try:
        return _parse_loras_text(text)
    except ValueError as error:
        raise SpecError(str(error)) from error


def parse_spec(kind: Kind | str, data: dict) -> dict:
    try:
        kind = Kind(kind)
    except ValueError as error:
        raise SpecError(f"unknown job kind {kind!r}") from error
    defaults = DEFAULTS[kind]
    unknown = sorted(set(data) - set(defaults))
    if unknown:
        raise SpecError(f"unknown field {unknown[0]!r} for kind {kind.value!r}")

    spec = dict(defaults)
    spec.update(data)

    for name in REQUIRED[kind]:
        value = spec.get(name)
        if not isinstance(value, str) or not value.strip():
            raise SpecError(f"field {name!r} is required for kind {kind.value!r}")
        spec[name] = value.strip()

    if "images" in data:
        spec["images"] = tuple(str(item) for item in spec["images"])
    if "ref_drop" in data:
        spec["ref_drop"] = tuple(_as_int("ref_drop", item) for item in spec["ref_drop"])
    if "loras" in data:
        spec["loras"] = _coerce_loras(spec["loras"])
    if "stream_denoiser" in data:
        spec["stream_denoiser"] = _as_bool("stream_denoiser", spec["stream_denoiser"])

    for name in INT_FIELDS[kind]:
        if spec.get(name) is not None:
            spec[name] = _as_int(name, spec[name])
    if "lr" in data:
        try:
            spec["lr"] = float(spec["lr"])
        except (TypeError, ValueError) as error:
            raise SpecError("field 'lr' must be a number") from error
    if "shuffle" in data:
        spec["shuffle"] = bool(spec["shuffle"])

    if spec["steps"] < 1:
        raise SpecError("field 'steps' must be at least 1")
    if kind is Kind.TRAIN and spec["rank"] < 1:
        raise SpecError("field 'rank' must be at least 1")
    if kind is Kind.TRAIN and spec["alpha"] < 1:
        raise SpecError("field 'alpha' must be at least 1")
    if kind is Kind.GEN and spec["variant"] not in ("base", "distill"):
        raise SpecError(f"unknown denoiser variant {spec['variant']!r}")
    if kind is Kind.GEN and spec["ref_drop"] and len(spec["ref_drop"]) != len(spec["images"]):
        raise SpecError("field 'ref_drop' must have one value per reference image")

    return spec


def inputs_of(kind: Kind | str, spec: dict) -> list[str]:
    if Kind(kind) is Kind.GEN:
        return [path for path, _ in spec["loras"]]
    sources = spec.get("sources") or f"{spec['project']}/images"
    return [sources]


def gen_group_key(spec: dict) -> tuple:
    """Return the key that decides when a gen denoiser must reload.

    The variant, the denoiser quantization, the LoRA mixture with its
    strengths, and the stream mode change the transformer. Width, height,
    steps, seed, and prompt do not.
    """
    return (
        spec.get("variant", "distill"),
        spec.get("denoiser_quant"),
        tuple((str(path), float(strength)) for path, strength in spec.get("loras", ())),
        bool(spec.get("stream_denoiser", False)),
    )


def _as_bool(name: str, value) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        text = value.strip().lower()
        if text in ("1", "true", "yes", "on"):
            return True
        if text in ("0", "false", "no", "off", ""):
            return False
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    raise SpecError(f"field {name!r} must be a boolean")


def _as_int(name: str, value) -> int:
    try:
        return int(value)
    except (TypeError, ValueError) as error:
        raise SpecError(f"field {name!r} must be an integer") from error


def _coerce_loras(value) -> tuple[tuple[str, float], ...]:
    if isinstance(value, str):
        return parse_loras(value)
    result: list[tuple[str, float]] = []
    for item in value:
        if isinstance(item, str):
            result.extend(parse_loras(item))
            continue
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise SpecError(f"bad lora entry {item!r}")
        path, strength = item
        try:
            strength = float(strength)
        except (TypeError, ValueError) as error:
            raise SpecError(f"bad lora strength {strength!r}") from error
        if strength < 0:
            raise SpecError(f"negative lora strength for {path!r}")
        result.append((str(path), strength))
    return tuple(result)
