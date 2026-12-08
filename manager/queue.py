"""Job submission, admission, and completion. Every function takes the manager."""

from __future__ import annotations

from manager import chains, models, specs, staging, store
from manager.job import Job, Kind, State
from manager.paths import PathError, resolve_output
from manager.roots import is_set_up, server_root
from manager.specs import SpecError

ACTIVE_STATES = (State.QUEUED, State.WAITING, State.RUNNING)
GEN_STAGES = (Kind.TE, Kind.VAE_ENCODE, Kind.DENOISE, Kind.VAE_DECODE)

# The cap that bounds each running kind. VAE encode and decode share one cap
# because both load the same VAE model.
CAP_KEY = {
    Kind.TRAIN: "max_training_jobs",
    Kind.TE: "max_te_jobs",
    Kind.VAE_ENCODE: "max_vae_jobs",
    Kind.VAE_DECODE: "max_vae_jobs",
    Kind.DENOISE: "max_denoise_jobs",
}

# Short kinds first. A vae stage takes under a second, a te stage about one
# second, and a denoise tens of seconds on the same card. Running the short
# kinds first drains them early and keeps one model family on the card. A
# coordinator is last because it does no work: the stages it already created
# run first, and it is admitted again when the queue is empty.
KIND_RANK = {
    Kind.VAE_ENCODE: 0,
    Kind.VAE_DECODE: 0,
    Kind.TE: 1,
    Kind.DENOISE: 2,
    Kind.TRAIN: 3,
    Kind.GEN: 4,
}


class ConflictError(SpecError):
    """A job conflicts with an active one: same output or same project."""


def job(manager, job_id: str) -> Job | None:
    for item in manager.jobs:
        if item.id == job_id:
            return item
    return None


def snapshot(manager) -> list[Job]:
    with manager.lock:
        return list(manager.jobs)


def submit(manager, kind: Kind | str, data: dict, priority: int = 5, batch: str | None = None) -> Job:
    if not is_set_up(manager):
        raise SpecError("the roots are not set")
    try:
        kind = Kind(kind)
    except ValueError as error:
        raise SpecError(f"unknown job kind {kind!r}") from error
    if kind is Kind.GEN:
        spec = specs.parse_spec(kind, data)
        if spec["output"]:
            try:
                spec["output"] = str(resolve_output(server_root(manager), spec["output"]))
            except PathError as error:
                raise SpecError(f"bad output path {spec['output']!r}") from error
        with manager.lock:
            check_collisions(manager, kind, spec)
        spec["loras"] = tuple(
            (staging.import_input(manager, path), strength)
            for path, strength in spec["loras"]
        )
        staging.missing(manager, specs.inputs_of(kind, spec))
        job = chains.create(manager, spec, priority=priority, batch=batch)
        staging.stage(manager, job)
        return job
    if kind is not Kind.TRAIN:
        raise SpecError(f"{kind.value!r} is an internal stage; submit 'gen' instead")

    spec = specs.parse_spec(kind, data)
    staging.missing(manager, specs.inputs_of(kind, spec))
    with manager.lock:
        check_collisions(manager, kind, spec)
        item = Job(
            id=manager.new_id(),
            kind=kind,
            spec=spec,
            priority=int(priority),
            index=store.next_index(manager),
            created_at=manager.now(),
            batch=batch,
        )
        manager.jobs.append(item)
    store.write(manager, item)
    staging.stage(manager, item)
    return item


def submit_stage(manager, kind: Kind, args: dict, parent: str) -> Job:
    """Create one stage of a chain. Only ``chains.advance`` calls this."""
    item = Job(
        id=manager.new_id(),
        kind=kind,
        spec=dict(args),
        parent=parent,
        index=store.next_index(manager),
        created_at=manager.now(),
    )
    item.models = tuple(sorted(models.keys_of(item)))
    with manager.lock:
        manager.jobs.append(item)
    store.write(manager, item)
    return item


def admit(manager) -> Job | None:
    """Return the next job. A coordinator is returned, not marked running."""
    with manager.lock:
        if not is_set_up(manager):
            return None
        running = [item for item in manager.jobs if item.state is State.RUNNING]
        if len(running) >= int(manager.config["max_active_jobs"]):
            return None
        running_by_cap = {}
        for item in running:
            cap = CAP_KEY.get(item.kind)
            if cap:
                running_by_cap[cap] = running_by_cap.get(cap, 0) + 1
        loaded = models.loaded(manager)
        candidates = sorted(
            (item for item in manager.jobs if item.state is State.QUEUED),
            key=lambda item: (
                item.turn,
                _rank(manager, item),
                item.priority,
                not (models.keys_of(item) & loaded),
                item.index,
            ),
        )
        for item in candidates:
            if item.kind is Kind.GEN:
                return item
            cap = CAP_KEY.get(item.kind)
            if cap:
                limit = int(manager.config[cap])
                if limit and running_by_cap.get(cap, 0) >= limit:
                    continue
            item.state = State.RUNNING
            item.started_at = manager.now()
            store.write(manager, item)
            return item
        return None


def promote_hot(manager, finished: Job) -> set:
    """Move every queued job that needs the finished job's models to the front.

    The models are already on the card. Running the jobs that need them next
    keeps them there instead of moving them out and loading them again. A
    denoise is matched by its LoRA mix, because another mix needs a reload.

    Returns:
        The model keys that have a queued follower and must stay on the card.
    """
    if finished.state is not State.DONE:
        return set()
    keys = models.keys_of(finished)
    if not keys:
        return set()
    with manager.lock:
        if finished.kind is Kind.DENOISE:
            mix = specs.gen_group_key(finished.spec)
            peers = [
                item
                for item in manager.jobs
                if item.kind is Kind.DENOISE
                and item.state is State.QUEUED
                and specs.gen_group_key(item.spec) == mix
            ]
        else:
            peers = [
                item
                for item in manager.jobs
                if item.state is State.QUEUED and models.keys_of(item) & keys
            ]
        if not peers:
            return set()
        hot = set()
        for item in peers:
            hot |= models.keys_of(item) & keys
            if item.turn > -1:
                item.turn = -1
                store.write(manager, item)
        return hot


def reset_turns(manager) -> int:
    """Clear the hot promotion of a previous run.

    A restart holds no models, so a stale promotion only fights the kind
    order. Every active job goes back to turn 0.

    Returns:
        The number of jobs that changed.
    """
    with manager.lock:
        changed = [
            item
            for item in manager.jobs
            if item.state in ACTIVE_STATES and item.turn != 0
        ]
        for item in changed:
            item.turn = 0
    for item in changed:
        store.write(manager, item)
    return len(changed)


def _rank(manager, item: Job) -> int:
    """Rank one queued job.

    A stage takes its kind rank. A coordinator takes the rank of the stage it
    can create next, so the work it causes is ordered the same way.
    """
    if item.kind is not Kind.GEN:
        return KIND_RANK.get(item.kind, 4)
    return _chain_rank(manager, item)


def _chain_rank(manager, chain: Job) -> int:
    """Rank a coordinator by the stage it can create now, or 5 when it waits."""
    steps = chain.plan
    index = next((i for i, step in enumerate(steps) if not step["job"]), None)
    if index is None:
        return 0 if _settled(manager, steps) else 5
    if index == 0:
        return KIND_RANK.get(steps[0]["step"], 4)
    previous = _stage(manager, steps[index - 1]["job"])
    if previous is None:
        return 0
    if previous.state is State.DONE:
        return KIND_RANK.get(steps[index]["step"], 4)
    if previous.state in (State.FAILED, State.CANCELLED):
        return 0
    return 5


def _settled(manager, steps) -> bool:
    """Return True when the chain has no stage that can still run."""
    for step in steps:
        stage = _stage(manager, step["job"])
        if stage is None:
            return False
        if stage.state not in (State.DONE, State.FAILED, State.CANCELLED):
            return False
    return True


def _stage(manager, job_id):
    if not job_id:
        return None
    return job(manager, job_id) or store.read(manager, job_id)


def defer(manager, item: Job) -> None:
    """Push a coordinator to the bottom of the queue."""
    with manager.lock:
        item.index = store.next_index(manager)
    store.write(manager, item)


def finish(
    manager, job_id: str, peak: int, error: str | None = None, cancelled: bool = False
) -> None:
    with manager.lock:
        item = job(manager, job_id)
        if item is None:
            return
        item.peak = peak
        item.error = error
        item.finished_at = manager.now()
        if cancelled:
            item.state = State.CANCELLED
        else:
            item.state = State.FAILED if error else State.DONE
    store.finish(manager, item)


def cancel(manager, job_id: str) -> bool:
    with manager.lock:
        item = job(manager, job_id)
        if item is None:
            return False
        target = item
        if item.kind in GEN_STAGES and item.parent:
            target = job(manager, item.parent) or item
        if target.kind is Kind.GEN:
            chains.cancel(manager, target)
            return True
        if target.state in (State.QUEUED, State.WAITING):
            target.state = State.CANCELLED
            target.finished_at = manager.now()
            drop_requests(manager, target)
            store.finish(manager, target)
            return True
        if target.state is State.RUNNING:
            target.cancel_requested = True
            if target.kind is Kind.TRAIN:
                stop = server_root(manager) / target.spec["project"] / "models" / "stop.txt"
                stop.unlink(missing_ok=True)
            drop_requests(manager, target)
            return True
        return False


def drop_requests(manager, item: Job) -> None:
    for request_id in list(manager.requests):
        entry = manager.requests[request_id]
        if entry["state"] == "pending" and entry["relative"] in item.missing:
            del manager.requests[request_id]


def mark_waiting(manager, job_id: str) -> None:
    with manager.lock:
        item = job(manager, job_id)
        if item is not None and item.state is State.QUEUED:
            item.state = State.WAITING
    if item is not None:
        store.write(manager, item)


def mark_ready(manager, job_id: str) -> None:
    with manager.lock:
        item = job(manager, job_id)
        if item is not None and item.state is State.WAITING:
            item.state = State.QUEUED
    if item is not None:
        store.write(manager, item)


def check_collisions(manager, kind: Kind, spec: dict) -> None:
    for item in manager.jobs:
        if item.state not in ACTIVE_STATES:
            continue
        if (
            kind is Kind.GEN
            and item.kind is Kind.GEN
            and spec["output"]
            and item.spec["output"] == spec["output"]
        ):
            raise ConflictError(f"output {spec['output']!r} is already used by job {item.id}")
        if kind is Kind.TRAIN and item.kind is Kind.TRAIN and item.spec["project"] == spec["project"]:
            raise ConflictError(f"project {spec['project']!r} is already running as job {item.id}")
