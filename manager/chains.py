"""The stage plan of a gen chain, and the coordinator that advances it."""

from __future__ import annotations

from pathlib import Path

from manager import roots, staging, store
from manager.job import Job, Kind, State
from utils.seed import image_seed

TEXT_FILE = "text.safetensors"
LATENT_FILE = "latents.safetensors"
MAX_LENGTH = 512


def effective_seed(spec: dict) -> int:
    """Return the seed that a run uses. A reference mixes in the first file name."""
    images = spec.get("images") or ()
    if not images:
        return int(spec["seed"])
    return image_seed(int(spec["seed"]), Path(images[0]).stem)


def stage_names(plan: list[dict]) -> list[str]:
    return [str(step["step"]) for step in plan]


def plan(spec: dict) -> list[dict]:
    """Return the ordered steps of one generation, with their full args."""
    images = list(spec.get("images") or ())
    ref_names = [f"ref_{index}.png" for index in range(len(images))]
    ref_latents = [f"ref_{index}.safetensors" for index in range(len(images))]
    ref_drop = [int(drop) for drop in spec.get("ref_drop") or ()]

    steps = [
        {
            "step": Kind.TE,
            "job": None,
            "args": {
                "prompt": spec["prompt"],
                "negative_prompt": "",
                "variant": spec["variant"],
                "text_quant": spec["text_quant"],
                "max_length": MAX_LENGTH,
                "output": TEXT_FILE,
            },
        }
    ]
    if images:
        steps.append(
            {
                "step": Kind.VAE_ENCODE,
                "job": None,
                "args": {
                    "images": ref_names,
                    "ref_size": spec["ref_size"],
                    "outputs": ref_latents,
                },
            }
        )
    steps.append(
        {
            "step": Kind.DENOISE,
            "job": None,
            "args": {
                "text": TEXT_FILE,
                "refs": ref_latents,
                "ref_drop": ref_drop,
                "width": spec["width"],
                "height": spec["height"],
                "steps": spec["steps"],
                "seed": effective_seed(spec),
                "variant": spec["variant"],
                "denoiser_quant": spec["denoiser_quant"],
                "stream_denoiser": bool(spec.get("stream_denoiser", False)),
                "loras": [list(item) for item in spec.get("loras") or ()],
                "output": LATENT_FILE,
            },
        }
    )
    steps.append(
        {
            "step": Kind.VAE_DECODE,
            "job": None,
            "args": {
                "latents": LATENT_FILE,
                "width": spec["width"],
                "height": spec["height"],
                "output": spec["output"],
            },
        }
    )
    return steps


def create(manager, spec: dict, priority: int = 5, batch: str | None = None) -> Job:
    """Create the coordinator of one generation."""
    job = Job(
        id=manager.new_id(),
        kind=Kind.GEN,
        spec=spec,
        priority=int(priority),
        index=store.next_index(manager),
        created_at=manager.now(),
        batch=batch,
        plan=plan(spec),
    )
    with manager.lock:
        manager.jobs.append(job)
    store.write(manager, job)
    return job


def advance(manager, job: Job) -> bool:
    """Create the next ready stage and push the coordinator to the bottom."""
    from manager import queue

    with manager.lock:
        index = next((i for i, step in enumerate(job.plan) if not step["job"]), None)
        if index is None:
            return _settle(manager, job)
        if index:
            previous = store.read(manager, job.plan[index - 1]["job"])
            if previous is None:
                return _finish_chain(manager, job, State.FAILED, "a stage folder is missing")
            if previous.state is not State.DONE:
                if previous.state in (State.FAILED, State.CANCELLED):
                    return _finish_chain(manager, job, State.FAILED, previous.error)
                queue.defer(manager, job)
                return False
        step = job.plan[index]
        stage = queue.submit_stage(manager, step["step"], step["args"], job.id)
        step["job"] = stage.id
        store.write(manager, job)
        if step["step"] is Kind.VAE_ENCODE:
            missing = place_refs(manager, job, stage)
            if missing:
                stage.missing = missing
                stage.state = State.WAITING
                store.write(manager, stage)
        place_inputs(manager, job, stage)
        _prune_consumed(manager, job, stage)
        queue.defer(manager, job)
        return True


def _prune_consumed(manager, job: Job, stage: Job) -> None:
    """Delete the producer files now that the new stage holds its own copies."""
    if stage.kind is Kind.DENOISE:
        _prune_step(manager, job, Kind.TE)
        _prune_step(manager, job, Kind.VAE_ENCODE)
    elif stage.kind is Kind.VAE_DECODE:
        _prune_step(manager, job, Kind.DENOISE)


def _prune_step(manager, job: Job, kind: Kind) -> None:
    step = next((item for item in job.plan if item["step"] is kind), None)
    if step is not None and step["job"]:
        store.prune(manager, step["job"])


def place_inputs(manager, job: Job, stage: Job) -> None:
    """Copy the producer outputs into the stage folder so it reads only its own files."""
    folder = store.dir_of(manager, stage.id)
    if stage.kind is Kind.DENOISE:
        _copy(manager, job, Kind.TE, [stage.spec["text"]], folder)
        _copy(manager, job, Kind.VAE_ENCODE, list(stage.spec.get("refs") or ()), folder)
    elif stage.kind is Kind.VAE_DECODE:
        _copy(manager, job, Kind.DENOISE, [stage.spec["latents"]], folder)


def _copy(manager, job: Job, kind: Kind, names, folder) -> None:
    step = next((item for item in job.plan if item["step"] is kind), None)
    if step is None or not step["job"]:
        return
    source_folder = store.dir_of(manager, step["job"])
    for name in names:
        source = source_folder / name
        if source.is_file():
            staging.place(source, folder / name)


def place_refs(manager, job: Job, stage: Job) -> list[str]:
    """Put each reference into the stage folder. Return the targets that are still missing."""
    root = roots.server_root(manager)
    folder = store.dir_of(manager, stage.id)
    missing = []
    for index, source in enumerate(job.spec.get("images") or ()):
        destination = folder / f"ref_{index}.png"
        path = Path(str(source).replace("\\", "/")).expanduser()
        if not (path.is_absolute() or path.drive):
            path = root / path
        if path.is_file():
            staging.place(path, destination)
            continue
        relative = f"manager/jobs/active/{stage.id}/ref_{index}.png"
        staging.request_for(manager, relative, str(source), persist=False)
        missing.append(relative)
    return missing


def cancel(manager, job: Job) -> None:
    """Cancel a chain and every stage it created."""
    from manager import queue

    with manager.lock:
        for step in job.plan:
            stage_id = step["job"]
            if not stage_id:
                continue
            stage = queue.job(manager, stage_id) or store.read(manager, stage_id)
            if stage is None:
                continue
            if stage.state in (State.QUEUED, State.WAITING):
                queue.finish(manager, stage_id, 0, cancelled=True)
                queue.drop_requests(manager, stage)
            elif stage.state is State.RUNNING:
                stage.cancel_requested = True
                store.write(manager, stage)
                queue.drop_requests(manager, stage)
        _finish_chain(manager, job, State.CANCELLED, None)


def _settle(manager, job: Job) -> bool:
    from manager import queue

    stages = [store.read(manager, step["job"]) for step in job.plan if step["job"]]
    if any(stage is None for stage in stages):
        return _finish_chain(manager, job, State.FAILED, "a stage folder is missing")
    failed = next(
        (stage for stage in stages if stage is not None and stage.state in (State.FAILED, State.CANCELLED)),
        None,
    )
    if failed is not None:
        return _finish_chain(manager, job, State.FAILED, failed.error)
    if all(stage is not None and stage.state is State.DONE for stage in stages):
        return _finish_chain(manager, job, State.DONE, None)
    queue.defer(manager, job)
    return False


def _finish_chain(manager, job: Job, state: State, error: str | None) -> bool:
    from manager import queue

    for step in job.plan:
        stage_id = step["job"]
        if not stage_id:
            continue
        stage = queue.job(manager, stage_id) or store.read(manager, stage_id)
        if stage is not None and stage.state is State.RUNNING:
            continue
        store.prune(manager, stage_id)
    job.state = state
    job.error = error
    job.finished_at = manager.now()
    store.finish(manager, job)
    return False

