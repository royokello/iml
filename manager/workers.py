"""The worker loop. Every function takes the manager."""

from __future__ import annotations

import threading

from manager import chains, joblogs, models, queue, store
from manager.job import Job, Kind, State


def start(manager, runner=None) -> None:
    if runner is not None:
        manager.runner = runner
    if manager.runner is None:
        from manager.runners import run

        manager.runner = run
    manager.started = True
    _ensure(manager)


def stop(manager) -> None:
    manager.started = False
    manager.stop_event.set()
    if manager.thread is not None:
        manager.thread.join(timeout=5)
        manager.thread = None


def loop(manager) -> None:
    while not manager.stop_event.is_set():
        job = queue.admit(manager)
        if job is None:
            manager.stop_event.wait(0.5)
            continue
        if job.kind is Kind.GEN:
            try:
                created = chains.advance(manager, job)
            except Exception as exc:  # a broken chain must not stop the manager
                queue.finish(manager, job.id, 0, error=str(exc) or type(exc).__name__)
                continue
            if not created:
                manager.stop_event.wait(0.5)
            continue
        threading.Thread(target=work, args=(manager, job), daemon=True).start()


def work(manager, job: Job) -> None:
    error = None
    cancelled = False
    baseline = 0
    joblogs.register(manager, job.id)
    try:
        models.ensure(manager, job)
        if job.cancel_requested:
            raise Cancelled()
        manager.device.reset_peak()
        baseline = manager.device.allocated_bytes()
        manager.runner(
            job,
            manager,
            progress=lambda step, total, note="": on_progress(manager, job, step, total, note),
        )
    except Cancelled:
        cancelled = True
    except Exception as exc:  # one bad job must not stop the manager
        error = str(exc) or type(exc).__name__
    finally:
        peak = max(0, manager.device.peak_bytes() - baseline)
        # Close the log before the folder moves. Windows refuses to rename a
        # folder that holds an open file, and the copy fallback can leave a
        # half-deleted active folder without job.json.
        joblogs.unregister(manager)
        queue.finish(manager, job.id, peak, error, cancelled)
        if cancelled:
            store.prune(manager, job.id)
        hot = set()
        if error is None and not cancelled:
            hot = queue.promote_hot(manager, job)
        models.retain_after(manager, job, hot)
        snapshot = queue.snapshot(manager)
        if not any(item.state is State.RUNNING for item in snapshot):
            manager.device.empty_cache()


class Cancelled(Exception):
    """The job was asked to stop between steps."""


def on_progress(manager, job: Job, step: int, total: int, note: str = "") -> None:
    if job.cancel_requested:
        raise Cancelled()
    set_progress(manager, job, step, total, note)


def set_progress(manager, job: Job, step: int, total: int, note: str = "") -> None:
    with manager.lock:
        job.progress = [int(step), int(total), note]


def _ensure(manager) -> None:
    if not manager.started or manager.thread is not None:
        return
    manager.stop_event.clear()
    manager.thread = threading.Thread(target=loop, args=(manager,), daemon=True)
    manager.thread.start()
