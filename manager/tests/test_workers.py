"""Tests for the worker loop."""

from __future__ import annotations

import time
import unittest

from manager import chains, joblogs, models, queue, store, workers
from manager.job import Kind, State
from manager.tests.fakes import ManagerTestCase


class WorkerTests(ManagerTestCase):
    def setUp(self):
        super().setUp()
        self.loaded = []

    def make(self, **kwargs):
        manager, device = ManagerTestCase.make(self, **kwargs)
        manager.model_loader = lambda mgr, job, keys: self.loaded.append(set(keys))
        return manager, device

    def te_stage(self, manager, output="outputs/a.png"):
        chain = queue.submit(manager, "gen", self.gen(output))
        chains.advance(manager, chain)
        return chain, queue.admit(manager)

    def test_worker_runs_a_stage_and_records_peak(self):
        manager, _ = self.make()
        seen = {}

        def runner(job, mgr, progress=None):
            seen["id"] = job.id
            progress(1, 2)
            mgr.device.peak = 1234

        manager.runner = runner
        chain, stage = self.te_stage(manager)
        workers.work(manager, stage)
        self.assertEqual(seen["id"], stage.id)
        self.assertIs(stage.state, State.DONE)
        self.assertEqual(stage.peak, 1234)
        self.assertEqual(stage.progress[:2], [1, 2])

    def test_worker_stores_the_error_and_finishes(self):
        manager, _ = self.make()

        def runner(job, mgr, progress=None):
            raise RuntimeError("boom")

        manager.runner = runner
        chain, stage = self.te_stage(manager)
        workers.work(manager, stage)
        self.assertIs(stage.state, State.FAILED)
        self.assertEqual(stage.error, "boom")

    def test_the_log_is_closed_before_the_folder_moves(self):
        manager, _ = self.make()
        manager.runner = lambda job, mgr, progress=None: None
        chain, stage = self.te_stage(manager)
        seen = {}
        original = queue.finish

        def finish(*args, **kwargs):
            seen["log_open"] = joblogs.handle(manager) is not None
            return original(*args, **kwargs)

        queue.finish = finish
        self.addCleanup(setattr, queue, "finish", original)
        workers.work(manager, stage)
        self.assertFalse(seen["log_open"])

    def test_a_cancelled_stage_has_its_files_pruned(self):
        manager, _ = self.make()
        chain, stage = self.te_stage(manager)
        folder = store.dir_of(manager, stage.id)
        (folder / "text.safetensors").write_bytes(b"text")
        stage.cancel_requested = True
        workers.work(manager, stage)
        self.assertIs(stage.state, State.CANCELLED)
        self.assertFalse((store.dir_of(manager, stage.id) / "text.safetensors").exists())
        self.assertTrue((store.dir_of(manager, stage.id) / "job.json").is_file())

    def test_models_are_released_when_nothing_is_cached(self):
        manager, _ = self.make()
        manager.runner = lambda job, mgr, progress=None: None
        chain, stage = self.te_stage(manager)
        workers.work(manager, stage)
        self.assertEqual(models.loaded(manager), set())

    def test_a_cached_model_stays_while_a_queued_stage_needs_it(self):
        manager, _ = self.make(cache=["te-q8"], max_active_jobs=4, max_te_jobs=0)
        manager.runner = lambda job, mgr, progress=None: None
        chain_a, stage_a = self.te_stage(manager, "outputs/a.png")
        chain_b, stage_b = self.te_stage(manager, "outputs/b.png")
        workers.work(manager, stage_a)
        self.assertEqual(models.loaded(manager), {"te-q8"})
        self.assertEqual(manager.model_devices["te-q8"], "cuda")

    def test_a_cached_model_is_offloaded_when_the_queue_moves_on(self):
        manager, _ = self.make(cache=["te-q8"])
        manager.runner = lambda job, mgr, progress=None: None
        chain, stage = self.te_stage(manager)
        workers.work(manager, stage)
        self.assertEqual(models.loaded(manager), {"te-q8"})
        self.assertEqual(manager.model_devices["te-q8"], "cpu")

    def test_a_te_run_loads_the_encoder_once(self):
        manager, _ = self.make(max_active_jobs=4, max_te_jobs=1)
        manager.runner = lambda job, mgr, progress=None: None
        for index in range(3):
            queue.submit_stage(
                manager,
                Kind.TE,
                {"prompt": f"prompt {index}", "max_length": 512, "output": "text.safetensors"},
                f"chain{index}",
            )
        for _ in range(3):
            stage = queue.admit(manager)
            workers.work(manager, stage)
        self.assertEqual(self.loaded.count({"te-q8"}), 1)
        self.assertEqual(models.loaded(manager), set())

    def test_a_denoise_run_keeps_the_applied_mix_hot(self):
        manager, _ = self.make(max_active_jobs=4, max_denoise_jobs=1)
        manager.runner = lambda job, mgr, progress=None: None
        spec = {
            "text": "text.safetensors",
            "latents": "a.safetensors",
            "output": "a.png",
            "variant": "distill",
            "denoiser_quant": "q4",
            "loras": [["a.safetensors", 0.8]],
        }
        first = queue.submit_stage(manager, Kind.DENOISE, spec, "chain")
        second = queue.submit_stage(manager, Kind.DENOISE, dict(spec), "chain2")
        workers.work(manager, first)
        self.assertEqual(second.turn, -1)
        self.assertEqual(models.loaded(manager), {"distill-q4"})
        self.assertEqual(manager.model_devices["distill-q4"], "cuda")

    def test_a_run_of_denoise_jobs_loads_the_mix_once(self):
        manager, _ = self.make(max_active_jobs=4, max_denoise_jobs=1)
        manager.runner = lambda job, mgr, progress=None: None
        spec = {
            "text": "text.safetensors",
            "latents": "a.safetensors",
            "output": "a.png",
            "variant": "distill",
            "denoiser_quant": "q4",
            "loras": [["a.safetensors", 0.8]],
        }
        for project in ("a", "b", "c"):
            queue.submit_stage(manager, Kind.DENOISE, {**spec, "output": f"{project}.png"}, project)
        for _ in range(3):
            stage = queue.admit(manager)
            workers.work(manager, stage)
        self.assertEqual(self.loaded.count({"distill-q4"}), 1)
        self.assertEqual(models.loaded(manager), set())

    def test_stop_is_clean(self):
        manager, _ = self.make()
        manager.runner = lambda job, mgr, progress=None: None
        workers.start(manager)
        chain = queue.submit(manager, "gen", self.gen())
        for _ in range(400):
            if store.read(manager, chain.id).state in (State.DONE, State.FAILED):
                break
            time.sleep(0.01)
        workers.stop(manager)
        self.assertIs(store.read(manager, chain.id).state, State.DONE)
        self.assertIsNone(manager.thread)

    def test_coordinator_is_not_run_by_a_worker(self):
        manager, _ = self.make()
        kinds = []

        def runner(job, mgr, progress=None):
            kinds.append(job.kind)

        manager.runner = runner
        workers.start(manager)
        chain = queue.submit(manager, "gen", self.gen())
        for _ in range(400):
            if store.read(manager, chain.id).state in (State.DONE, State.FAILED):
                break
            time.sleep(0.01)
        workers.stop(manager)
        self.assertNotIn(Kind.GEN, kinds)
        self.assertEqual(set(kinds), {Kind.TE, Kind.DENOISE, Kind.VAE_DECODE})


if __name__ == "__main__":
    unittest.main()

def test_loop_sleeps_when_the_coordinator_cannot_advance(self):
    manager, _ = self.make()
    chain = queue.submit(manager, "gen", self.gen(images=["data/missing.png"]))
    chains.advance(manager, chain)
    te = queue.admit(manager)
    queue.mark_waiting(manager, te.id)

    class Stop:
        def __init__(self):
            self.calls = 0
            self.waited = None

        def is_set(self):
            self.calls += 1
            return self.calls > 1

        def wait(self, seconds):
            self.waited = seconds
            return False

    stop = Stop()
    manager.stop_event = stop
    workers.loop(manager)
    self.assertEqual(stop.waited, 0.5)

def test_cancel_before_the_stage_skips_the_runner(self):
    manager, _ = self.make()
    calls = []
    manager.runner = lambda *a, **k: calls.append(1)
    chain, stage = self.te_stage(manager)
    stage.cancel_requested = True
    workers.work(manager, stage)
    self.assertEqual(calls, [])
    self.assertIs(stage.state, State.CANCELLED)
