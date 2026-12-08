"""Parse .txt and .csv prompt manifests into one dict per gen job."""

from __future__ import annotations

import csv
import hashlib
import io

CSV_COLUMNS = (
    "prompt",
    "image",
    "lora",
    "output",
    "seed",
    "width",
    "height",
    "steps",
    "stream_denoiser",
)

ROW_DEFAULTS = {
    "image": None,
    "loras": (),
    "width": 1024,
    "height": 1024,
    "steps": 16,
    "seed": 0,
    "output_dir": "",
    "stream_denoiser": False,
}

TRUE_WORDS = ("1", "true", "yes", "on")
FALSE_WORDS = ("0", "false", "no", "off")


def derive_seed(base_seed: int, prompt: str, image: str | None) -> int:
    digest = hashlib.sha256(f"{base_seed}:{prompt}:{image or ''}".encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big")


def parse_loras(text: str) -> tuple[tuple[str, float], ...]:
    result = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        if ":" in part:
            path, _, strength_text = part.rpartition(":")
            strength = float(strength_text)
            if strength < 0:
                raise ValueError(f"negative strength in {part!r}")
            result.append((path.strip(), strength))
        else:
            result.append((part, 1.0))
    return tuple(result)


def parse_manifest(filename: str, data: bytes, defaults: dict) -> tuple[list[dict], list[str]]:
    text = data.decode("utf-8-sig")
    lowered = filename.lower()
    if lowered.endswith(".csv"):
        return _parse_csv(text, defaults)
    if lowered.endswith(".txt"):
        return _parse_txt(text, defaults)
    raise ValueError("manifest must be a .txt or .csv file")


def _default_output(defaults: dict, line: int, prompt: str) -> str:
    digest = hashlib.sha1(prompt.encode("utf-8")).hexdigest()[:6]
    name = f"{line:06d}_{digest}.png"
    prefix = str(defaults.get("output_dir") or "").strip("/")
    return f"{prefix}/{name}" if prefix else name


def _duplicate_errors(rows: list[dict]) -> list[str]:
    counts: dict[str, int] = {}
    for row in rows:
        counts[row["output"]] = counts.get(row["output"], 0) + 1
    return [
        f"line {row['line']}: duplicate output {row['output']}"
        for row in rows
        if counts[row["output"]] > 1
    ]


def _row(
    prompt: str,
    image: str | None,
    loras,
    output: str,
    seed: int,
    width: int,
    height: int,
    steps: int,
    line: int,
    stream_denoiser: bool = False,
) -> dict:
    return {
        "prompt": prompt,
        "image": image,
        "loras": loras,
        "output": output,
        "seed": seed,
        "width": width,
        "height": height,
        "steps": steps,
        "stream_denoiser": stream_denoiser,
        "line": line,
    }


def _parse_txt(text: str, defaults: dict) -> tuple[list[dict], list[str]]:
    rows = []
    for line, raw in enumerate(text.splitlines(), start=1):
        prompt = raw.strip()
        if not prompt:
            continue
        image = defaults.get("image")
        rows.append(
            _row(
                prompt,
                image,
                defaults.get("loras", ()),
                _default_output(defaults, line, prompt),
                derive_seed(defaults.get("seed", 0), prompt, image),
                defaults.get("width", 1024),
                defaults.get("height", 1024),
                defaults.get("steps", 16),
                line,
                bool(defaults.get("stream_denoiser", False)),
            )
        )
    return rows, _duplicate_errors(rows)


def _parse_csv(text: str, defaults: dict) -> tuple[list[dict], list[str]]:
    reader = csv.DictReader(io.StringIO(text))
    fieldnames = [(name or "").strip() for name in (reader.fieldnames or [])]
    reader.fieldnames = fieldnames
    if "" in fieldnames:
        return [], ["line 1: empty column name"]
    unknown = [name for name in fieldnames if name not in CSV_COLUMNS]
    if unknown:
        return [], [f"line 1: unknown column {name}" for name in unknown]

    rows: list[dict] = []
    errors: list[str] = []
    for line, raw in enumerate(reader, start=2):
        prompt = (raw.get("prompt") or "").strip()
        image = (raw.get("image") or "").strip() or defaults.get("image")
        if not prompt:
            errors.append(f"line {line}: prompt is empty")

        lora_text = (raw.get("lora") or "").strip()
        loras = defaults.get("loras", ())
        if lora_text:
            try:
                loras = parse_loras(lora_text)
            except ValueError:
                errors.append(f"line {line}: bad lora strength in {lora_text!r}")

        numbers = {}
        for name in ("width", "height", "steps"):
            text_value = (raw.get(name) or "").strip()
            try:
                numbers[name] = int(text_value) if text_value else defaults.get(name, ROW_DEFAULTS[name])
            except ValueError:
                errors.append(f"line {line}: bad number in column {name}")
                numbers[name] = defaults.get(name, ROW_DEFAULTS[name])

        seed_text = (raw.get("seed") or "").strip()
        try:
            seed = int(seed_text) if seed_text else derive_seed(defaults.get("seed", 0), prompt, image)
        except ValueError:
            errors.append(f"line {line}: bad number in column seed")
            seed = derive_seed(defaults.get("seed", 0), prompt, image)

        output = (raw.get("output") or "").strip() or _default_output(defaults, line, prompt)

        stream_text = (raw.get("stream_denoiser") or "").strip().lower()
        stream = bool(defaults.get("stream_denoiser", False))
        if stream_text in TRUE_WORDS:
            stream = True
        elif stream_text in FALSE_WORDS:
            stream = False
        elif stream_text:
            errors.append(f"line {line}: bad value in column stream_denoiser")

        rows.append(
            _row(
                prompt,
                image,
                loras,
                output,
                seed,
                numbers["width"],
                numbers["height"],
                numbers["steps"],
                line,
                stream,
            )
        )
    errors.extend(_duplicate_errors(rows))
    return rows, errors
