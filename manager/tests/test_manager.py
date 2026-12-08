"""Tests for the queue and the chain coordinator."""

from __future__ import annotations

import unittest

from manager import chains, queue, roots, store
from manager.config import CONFIG_DEFAULTS, load_config
from manager.job import Job, Kind, State
from manager.manager import Manager
from manager.specs import SpecError
from manager.tests.fakes import FakeDevice, ManagerTestCase


class CoreTests(ManagerTestCase):
    def test_submit_before_setup_is_refused(self):
        manager = Manager(dict(CONFIG_DEFAULTS), FakeDevice(), config_path=self.config)
        with self.assertRaises(SpecError):
            queue.submit(manager, "gen", {"prompt": "x"})

    def test_setup_saves_the_server_root_and_creates_dirs(self):
        manager = Manager(dict(CONFIG_DEFAULTS), FakeDevice(), config_path=self.config)
        roots.setup(manager, self.root)
        self.assertTrue((self.root / ".manager").is_dir())
        self.assertTrue(roots.is_set_up(manager))
        self.assertEqual(load_config(self.config)["server_root"], str(self.root.resolve()))

    def test_gen_submit_creates_a_coordinator_with_a_plan(self):
        manager, _ = self.make()
        job = queue.submit(manager, "gen", self.gen())
        self.assertIs(job.kind, Kind.GEN)
        self.assertEqual(len(job.plan), 3)
        self.assertTrue((store.dir_of(manager, job.id) / "job.json").exists())

    def test_stage_kind_is_refused(self):
        manager, _ = self.make()
        with self.assertRaises(SpecError):
            queue.submit(manager, "te", {})

    def test_admit_returns_the_lowest_index_first(self):
        manager, _ = self.make()
        first = queue.submit(manager, "gen", self.gen("outputs/a.png"))
        second = queue.submit(manager, "gen", self.gen("outputs/b.png"))
        self.assertIs(queue.admit(manager), first)
        queue.defer(manager, first)
        self.assertIs(queue.admit(manager), second)

    def test_admit_runs_a_promoted_job_before_an_earlier_index(self):
        manager, _ = self.make(max_active_jobs=4, max_denoise_jobs=0)
        spec = {"variant": "distill", "denoiser_quant": "q4"}
        first = queue.submit_stage(manager, Kind.DENOISE, dict(spec), "a")
        second = queue.submit_stage(manager, Kind.DENOISE, dict(spec), "b")
        second.turn = -1
        store.write(manager, second)
        self.assertIs(queue.admit(manager), second)

    def test_admit_runs_vae_before_te_before_denoise(self):
        manager, _ = self.make(
            max_active_jobs=4,
            max_te_jobs=0,
            max_vae_jobs=0,
            max_denoise_jobs=0,
        )
        spec = {"variant": "distill", "denoiser_quant": "q4"}
        denoise = queue.submit_stage(manager, Kind.DENOISE, dict(spec), "a")
        te = queue.submit_stage(manager, Kind.TE, {"text_quant": "q8"}, "b")
        vae = queue.submit_stage(manager, Kind.VAE_ENCODE, {}, "c")
        self.assertIs(queue.admit(manager), vae)
        self.assertIs(queue.admit(manager), te)
        self.assertIs(queue.admit(manager), denoise)

    def test_a_promoted_job_beats_the_kind_order(self):
        manager, _ = self.make(
            max_active_jobs=4,
            max_vae_jobs=0,
            max_denoise_jobs=0,
        )
        spec = {"variant": "distill", "denoiser_quant": "q4"}
        denoise = queue.submit_stage(manager, Kind.DENOISE, dict(spec), "a")
        queue.submit_stage(manager, Kind.VAE_ENCODE, {}, "b")
        denoise.turn = -1
        store.write(manager, denoise)
        self.assertIs(queue.admit(manager), denoise)

    def test_a_ready_coordinator_beats_a_queued_stage(self):
        manager, _ = self.make(
            max_active_jobs=4,
            max_vae_jobs=0,
            max_denoise_jobs=0,
        )
        spec = {"variant": "distill", "denoiser_quant": "q4"}
        denoise = queue.submit_stage(manager, Kind.DENOISE, dict(spec), "other")
        chain = Job(
            id="chain",
            kind=Kind.GEN,
            spec={},
            state=State.QUEUED,
            index=denoise.index + 1,
            plan=[{"step": Kind.VAE_DECODE, "job": None, "args": {}}],
        )
        manager.jobs.append(chain)
        self.assertIs(queue.admit(manager), chain)

    def test_a_coordinator_waiting_on_its_stage_runs_after_it(self):
        manager, _ = self.make(
            max_active_jobs=4,
            max_vae_jobs=0,
            max_denoise_jobs=0,
        )
        spec = {"variant": "distill", "denoiser_quant": "q4"}
        denoise = queue.submit_stage(manager, Kind.DENOISE, dict(spec), "chain")
        chain = Job(
            id="chain",
            kind=Kind.GEN,
            spec={},
            state=State.QUEUED,
            index=0,
            plan=[
                {"step": Kind.DENOISE, "job": denoise.id, "args": {}},
                {"step": Kind.VAE_DECODE, "job": None, "args": {}},
            ],
        )
        manager.jobs.append(chain)
        self.assertIs(queue.admit(manager), denoise)

    def test_a_finished_chain_settles_before_the_queue(self):
        manager, _ = self.make(max_active_jobs=4, max_denoise_jobs=0)
        stage = queue.submit_stage(manager, Kind.VAE_DECODE, {}, "chain")
        queue.finish(manager, stage.id, 0)
        denoise = queue.submit_stage(
            manager, Kind.DENOISE, {"variant": "distill", "denoiser_quant": "q4"}, "other"
        )
        chain = Job(
            id="chain",
            kind=Kind.GEN,
            spec={},
            state=State.QUEUED,
            index=denoise.index + 1,
            plan=[{"step": Kind.VAE_DECODE, "job": stage.id, "args": {}}],
        )
        manager.jobs.append(chain)
        self.assertIs(queue.admit(manager), chain)

    def test_reset_turns_clears_a_stale_promotion(self):
        manager, _ = self.make()
        job = queue.submit_stage(manager, Kind.TE, {"text_quant": "q8"}, "a")
        job.turn = -1
        store.write(manager, job)
        self.assertEqual(queue.reset_turns(manager), 1)
        self.assertEqual(store.read(manager, job.id).turn, 0)

    def test_a_denoise_promotes_every_queued_job_with_the_same_mix(self):
        manager, _ = self.make()
        mix = {"variant": "distill", "denoiser_quant": "q4", "loras": [["a", 0.8]]}
        other = {"variant": "distill", "denoiser_quant": "q4", "loras": [["b", 1.0]]}
        finished = Job(id="done", kind=Kind.DENOISE, spec=dict(mix), state=State.DONE)
        first = Job(id="one", kind=Kind.DENOISE, spec=dict(mix), state=State.QUEUED, index=5)
        second = Job(id="two", kind=Kind.DENOISE, spec=dict(mix), state=State.QUEUED, index=6)
        stray = Job(id="stray", kind=Kind.DENOISE, spec=other, state=State.QUEUED, index=2)
        manager.jobs = [finished, first, second, stray]
        self.assertEqual(queue.promote_hot(manager, finished), {"distill-q4"})
        self.assertEqual(first.turn, -1)
        self.assertEqual(second.turn, -1)
        self.assertEqual(store.read(manager, second.id).turn, -1)
        self.assertEqual(stray.turn, 0)

    def test_a_te_job_promotes_every_queued_te_job(self):
        manager, _ = self.make()
        finished = Job(id="done", kind=Kind.TE, spec={}, state=State.DONE)
        first = Job(id="one", kind=Kind.TE, spec={"text_quant": "q8"}, state=State.QUEUED, index=5)
        second = Job(id="two", kind=Kind.TE, spec={"text_quant": "q8"}, state=State.QUEUED, index=6)
        other = Job(id="vae", kind=Kind.VAE_DECODE, spec={}, state=State.QUEUED, index=2)
        manager.jobs = [finished, first, second, other]
        self.assertEqual(queue.promote_hot(manager, finished), {"te-q8"})
        self.assertEqual(first.turn, -1)
        self.assertEqual(second.turn, -1)
        self.assertEqual(other.turn, 0)

    def test_a_vae_job_promotes_every_queued_vae_job(self):
        manager, _ = self.make()
        finished = Job(id="done", kind=Kind.VAE_ENCODE, spec={}, state=State.DONE)
        decode = Job(id="dec", kind=Kind.VAE_DECODE, spec={}, state=State.QUEUED, index=4)
        te = Job(id="te", kind=Kind.TE, spec={}, state=State.QUEUED, index=1)
        manager.jobs = [finished, decode, te]
        self.assertEqual(queue.promote_hot(manager, finished), {"vae"})
        self.assertEqual(decode.turn, -1)
        self.assertEqual(te.turn, 0)

    def test_promotion_without_a_follower_returns_no_hot_key(self):
        manager, _ = self.make()
        finished = Job(id="done", kind=Kind.TE, spec={}, state=State.DONE)
        stray = Job(id="stray", kind=Kind.VAE_DECODE, spec={}, state=State.QUEUED)
        manager.jobs = [finished, stray]
        self.assertEqual(queue.promote_hot(manager, finished), set())
        self.assertEqual(stray.turn, 0)

    def test_a_different_mix_is_not_promoted(self):
        manager, _ = self.make()
        mix = {"variant": "distill", "denoiser_quant": "q4"}
        finished = Job(id="done", kind=Kind.DENOISE, spec=dict(mix), state=State.DONE)
        stray = Job(
            id="stray",
            kind=Kind.DENOISE,
            spec={**mix, "loras": [["b", 1.0]]},
            state=State.QUEUED,
        )
        manager.jobs = [finished, stray]
        self.assertEqual(queue.promote_hot(manager, finished), set())
        self.assertEqual(stray.turn, 0)

    def test_defer_pushes_the_coordinator_to_the_bottom(self):
        manager, _ = self.make()
        first = queue.submit(manager, "gen", self.gen("outputs/a.png"))
        second = queue.submit(manager, "gen", self.gen("outputs/b.png"))
        queue.defer(manager, first)
        self.assertIs(queue.admit(manager), second)

    def test_advance_creates_one_stage_per_visit(self):
        manager, _ = self.make()
        job = queue.submit(manager, "gen", self.gen())
        self.assertTrue(chains.advance(manager, job))
        self.assertFalse(chains.advance(manager, job))
        created = [step for step in job.plan if step["job"]]
        self.assertEqual([step["step"] for step in created], [Kind.TE])

    def test_advance_defers_the_coordinator(self):
        manager, _ = self.make()
        job = queue.submit(manager, "gen", self.gen())
        before = job.index
        chains.advance(manager, job)
        self.assertGreater(job.index, before)
        self.assertIs(queue.admit(manager).kind, Kind.TE)

    def test_advance_waits_for_the_previous_step(self):
        manager, _ = self.make()
        job = queue.submit(manager, "gen", self.gen())
        chains.advance(manager, job)
        te = store.read(manager, job.plan[0]["job"])
        te.state = State.RUNNING
        store.write(manager, te)
        self.assertFalse(chains.advance(manager, job))
        self.assertIsNone(job.plan[1]["job"])

    def test_advance_reads_a_stage_that_moved_to_completed(self):
        manager, _ = self.make()
        job = queue.submit(manager, "gen", self.gen())
        chains.advance(manager, job)
        te = queue.admit(manager)
        queue.finish(manager, te.id, 0)
        self.assertTrue(chains.advance(manager, job))
        self.assertIs(job.plan[1]["step"], Kind.DENOISE)

    def test_chain_is_done_when_every_stage_is_done(self):
        manager, _ = self.make()
        job = queue.submit(manager, "gen", self.gen())
        for _ in range(10):
            if not chains.advance(manager, job):
                break
            stage = queue.admit(manager)
            queue.finish(manager, stage.id, 0)
        self.assertIs(store.read(manager, job.id).state, State.DONE)

    def test_a_failed_stage_fails_the_chain(self):
        manager, _ = self.make()
        job = queue.submit(manager, "gen", self.gen())
        chains.advance(manager, job)
        te = queue.admit(manager)
        queue.finish(manager, te.id, 0, error="boom")
        chains.advance(manager, job)
        self.assertIs(store.read(manager, job.id).state, State.FAILED)

    def test_refuses_duplicate_output(self):
        manager, _ = self.make()
        queue.submit(manager, "gen", self.gen("outputs/same.png"))
        with self.assertRaises(SpecError):
            queue.submit(manager, "gen", self.gen("outputs/same.png"))

    def test_duplicate_output_spelling_is_refused(self):
        manager, _ = self.make()
        queue.submit(manager, "gen", self.gen("outputs/a.png"))
        with self.assertRaises(queue.ConflictError):
            queue.submit(manager, "gen", self.gen("outputs/./a.png"))
        with self.assertRaises(queue.ConflictError):
            queue.submit(manager, "gen", self.gen("outputs/x/../a.png"))

    def test_refuses_second_job_on_project(self):
        manager, _ = self.make()
        queue.submit(manager, "train", {"project": "p", "trigger": "tok"})
        with self.assertRaises(SpecError):
            queue.submit(manager, "train", {"project": "p", "trigger": "tok"})

    def test_respects_max_active_jobs(self):
        manager, _ = self.make(max_active_jobs=1)
        job = queue.submit(manager, "gen", self.gen())
        chains.advance(manager, job)
        first = queue.admit(manager)
        self.assertIs(first.kind, Kind.TE)
        self.assertIsNone(queue.admit(manager))

    def test_respects_max_te_jobs(self):
        manager, _ = self.make(max_active_jobs=4, max_te_jobs=1)
        args = {"prompt": "a cat", "max_length": 512, "output": "text.safetensors"}
        first = queue.submit_stage(manager, Kind.TE, args, "chain")
        queue.submit_stage(manager, Kind.TE, dict(args), "chain2")
        self.assertIs(queue.admit(manager), first)
        self.assertIsNone(queue.admit(manager))

    def test_vae_stages_share_one_cap(self):
        manager, _ = self.make(max_active_jobs=4, max_vae_jobs=1)
        first = queue.submit_stage(manager, Kind.VAE_ENCODE, {"outputs": []}, "chain")
        queue.submit_stage(manager, Kind.VAE_DECODE, {"latents": "a.safetensors"}, "chain2")
        self.assertIs(queue.admit(manager), first)
        self.assertIsNone(queue.admit(manager))

    def test_respects_max_denoise_jobs(self):
        manager, _ = self.make(max_active_jobs=4, max_denoise_jobs=1)
        args = {"latents": "a.safetensors", "text": "text.safetensors", "output": "a.png"}
        first = queue.submit_stage(manager, Kind.DENOISE, args, "chain")
        queue.submit_stage(manager, Kind.DENOISE, dict(args), "chain2")
        self.assertIs(queue.admit(manager), first)
        self.assertIsNone(queue.admit(manager))

    def test_respects_max_training_jobs(self):
        manager, _ = self.make(max_active_jobs=4, max_training_jobs=1)
        for project in ("p", "q"):
            (self.root / project / "images").mkdir(parents=True)
        first = queue.submit(manager, "train", {"project": "p", "trigger": "tok"})
        queue.submit(manager, "train", {"project": "q", "trigger": "tok"})
        self.assertIs(queue.admit(manager), first)
        self.assertIsNone(queue.admit(manager))

    def test_zero_te_cap_means_no_cap(self):
        manager, _ = self.make(max_active_jobs=4, max_te_jobs=0)
        args = {"prompt": "a cat", "max_length": 512, "output": "text.safetensors"}
        first = queue.submit_stage(manager, Kind.TE, args, "chain")
        second = queue.submit_stage(manager, Kind.TE, dict(args), "chain2")
        self.assertIs(queue.admit(manager), first)
        self.assertIs(queue.admit(manager), second)

    def test_waiting_job_is_not_admitted(self):
        manager, _ = self.make()
        job = queue.submit(manager, "gen", self.gen())
        queue.mark_waiting(manager, job.id)
        self.assertIsNone(queue.admit(manager))
        queue.mark_ready(manager, job.id)
        self.assertIs(queue.admit(manager), job)

    def test_cancel_of_a_queued_coordinator(self):
        manager, _ = self.make()
        job = queue.submit(manager, "gen", self.gen())
        self.assertTrue(queue.cancel(manager, job.id))
        self.assertIs(store.read(manager, job.id).state, State.CANCELLED)
        self.assertIsNone(queue.admit(manager))

    def test_cancel_of_a_coordinator_cancels_the_chain(self):
        manager, _ = self.make()
        job = queue.submit(manager, "gen", self.gen())
        chains.advance(manager, job)
        te = queue.admit(manager)
        self.assertTrue(queue.cancel(manager, job.id))
        self.assertTrue(store.read(manager, te.id).cancel_requested)
        self.assertIs(store.read(manager, job.id).state, State.CANCELLED)

    def test_cancel_of_a_stage_cancels_its_chain(self):
        manager, _ = self.make()
        job = queue.submit(manager, "gen", self.gen())
        chains.advance(manager, job)
        te = queue.admit(manager)
        self.assertTrue(queue.cancel(manager, te.id))
        self.assertIs(store.read(manager, job.id).state, State.CANCELLED)

    def test_cancel_running_train_deletes_stop(self):
        manager, _ = self.make()
        (self.root / "p" / "images").mkdir(parents=True)
        job = queue.submit(manager, "train", {"project": "p", "trigger": "tok", "steps": 4})
        (self.root / "p" / "models").mkdir(parents=True)
        stop = self.root / "p" / "models" / "stop.txt"
        stop.write_text("stop")
        self.assertIs(queue.admit(manager), job)
        queue.cancel(manager, job.id)
        self.assertFalse(stop.exists())

    def test_absolute_output_outside_the_root_is_accepted(self):
        manager, _ = self.make()
        target = self.base / "elsewhere" / "a.png"
        job = queue.submit(manager, "gen", self.gen(str(target)))
        self.assertEqual(job.spec["output"], str(target.resolve()))

    def test_submit_rejects_traversal_output(self):
        manager, _ = self.make()
        with self.assertRaises(SpecError):
            queue.submit(manager, "gen", self.gen("../escape.png"))
        self.assertEqual(manager.jobs, [])

    def test_job_dict_is_json_ready(self):
        manager, _ = self.make()
        job = queue.submit(manager, "gen", self.gen())
        data = job.to_dict()
        self.assertEqual(data["kind"], "gen")
        self.assertEqual(data["state"], "queued")
        self.assertEqual(data["plan"][0]["step"], "te")

    def test_kind_enum_values(self):
        self.assertEqual(Kind.GEN.value, "gen")
        self.assertEqual(str(Kind.TRAIN), "train")
        self.assertEqual(str(Kind.VAE_ENCODE), "vae_encode")


if __name__ == "__main__":
    unittest.main()

def test_cancel_drops_pending_requests(self):
    manager, _ = self.make()
    job = queue.submit(manager, "gen", self.gen(images=["data/missing.png"]))
    chains.advance(manager, job)
    te = store.read(manager, job.plan[0]["job"])
    te.state = State.DONE
    store.write(manager, te)
    chains.advance(manager, job)
    self.assertTrue(manager.requests)
    queue.cancel(manager, job.id)
    self.assertEqual(manager.requests, {})

def test_a_missing_stage_folder_fails_the_chain(self):
    import shutil

    manager, _ = self.make()
    job = queue.submit(manager, "gen", self.gen())
    chains.advance(manager, job)
    shutil.rmtree(store.dir_of(manager, job.plan[0]["job"]))
    chains.advance(manager, job)
    self.assertIs(store.read(manager, job.id).state, State.FAILED)
