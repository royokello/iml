"""The stage plan of a gen chain."""

from __future__ import annotations

import unittest

from manager import chains, queue, store
from manager.job import Kind, State
from manager.tests.fakes import ManagerTestCase
from utils.seed import image_seed


class PlanTest(unittest.TestCase):
    spec = {
        "prompt": "a cat",
        "images": ("data/000269.jpg",),
        "ref_drop": (),
        "loras": (("flux3/loras/p/m.safetensors", 0.8),),
        "width": 512,
        "height": 512,
        "steps": 4,
        "seed": 895564540,
        "ref_size": 512,
        "output": "p/h/512x512/000269.png",
        "variant": "distill",
        "denoiser_quant": "q4-max",
        "text_quant": "q8",
    }

    def test_plan_with_a_reference_has_four_steps(self):
        self.assertEqual(
            chains.stage_names(chains.plan(self.spec)),
            ["te", "vae_encode", "denoise", "vae_decode"],
        )

    def test_plan_without_a_reference_skips_vae_encode(self):
        plan = chains.plan({**self.spec, "images": ()})
        self.assertEqual(chains.stage_names(plan), ["te", "denoise", "vae_decode"])

    def test_plan_records_the_effective_seed(self):
        plan = chains.plan(self.spec)
        denoise = [step for step in plan if step["step"] is Kind.DENOISE][0]
        self.assertEqual(denoise["args"]["seed"], image_seed(895564540, "000269"))

    def test_plan_carries_the_stream_mode_to_the_denoise(self):
        plan = chains.plan({**self.spec, "stream_denoiser": True})
        denoise = [step for step in plan if step["step"] is Kind.DENOISE][0]
        self.assertTrue(denoise["args"]["stream_denoiser"])

    def test_plan_defaults_the_denoise_to_resident(self):
        plan = chains.plan(self.spec)
        denoise = [step for step in plan if step["step"] is Kind.DENOISE][0]
        self.assertFalse(denoise["args"]["stream_denoiser"])

    def test_plan_args_use_files_inside_the_stage_folder(self):
        plan = chains.plan(self.spec)
        te = plan[0]["args"]
        encode = plan[1]["args"]
        self.assertEqual(te["output"], "text.safetensors")
        self.assertEqual(encode["images"], ["ref_0.png"])
        self.assertEqual(encode["outputs"], ["ref_0.safetensors"])

    def test_effective_seed_without_a_reference_is_the_plain_seed(self):
        self.assertEqual(chains.effective_seed({**self.spec, "images": ()}), 895564540)


if __name__ == "__main__":
    unittest.main()


class AdvanceTest(ManagerTestCase):
    def test_a_done_stage_with_a_broken_active_folder_does_not_break_the_chain(self):
        manager, _ = self.make()
        job = queue.submit(manager, "gen", self.gen())
        chains.advance(manager, job)
        te_id = job.plan[0]["job"]
        te = store.read(manager, te_id)
        te.state = State.DONE
        store.finish(manager, te)
        broken = store.active_dir(manager) / te_id
        broken.mkdir(parents=True)
        (broken / "log.txt").write_text("still open", encoding="utf-8")
        (broken / "text.safetensors").write_bytes(b"text")

        self.assertTrue(chains.advance(manager, job))
        self.assertIsNotNone(job.plan[1]["job"])
        self.assertIs(store.read(manager, job.id).state, State.QUEUED)

    def test_the_handoff_prunes_the_text_encoder_files(self):
        manager, _ = self.make()
        job = queue.submit(manager, "gen", self.gen())
        chains.advance(manager, job)
        te_id = job.plan[0]["job"]
        te_folder = store.dir_of(manager, te_id)
        (te_folder / "text.safetensors").write_bytes(b"text")
        (te_folder / "log.txt").write_text("log", encoding="utf-8")
        te = store.read(manager, te_id)
        te.state = State.DONE
        store.write(manager, te)

        chains.advance(manager, job)
        denoise_folder = store.dir_of(manager, job.plan[1]["job"])
        self.assertEqual((denoise_folder / "text.safetensors").read_bytes(), b"text")
        self.assertFalse((store.dir_of(manager, te_id) / "text.safetensors").exists())
        self.assertTrue((store.dir_of(manager, te_id) / "job.json").is_file())
        self.assertTrue((store.dir_of(manager, te_id) / "log.txt").is_file())

    def test_the_handoff_prunes_the_vae_encode_files(self):
        manager, _ = self.make()
        source = self.root / "data" / "000269.png"
        source.parent.mkdir(parents=True)
        source.write_bytes(b"img")
        job = queue.submit(manager, "gen", self.gen(images=["data/000269.png"]))

        chains.advance(manager, job)
        te_id = job.plan[0]["job"]
        (store.dir_of(manager, te_id) / "text.safetensors").write_bytes(b"text")
        te = store.read(manager, te_id)
        te.state = State.DONE
        store.write(manager, te)

        chains.advance(manager, job)
        vae_id = job.plan[1]["job"]
        vae_folder = store.dir_of(manager, vae_id)
        (vae_folder / "ref_0.safetensors").write_bytes(b"ref")
        vae = store.read(manager, vae_id)
        vae.state = State.DONE
        store.write(manager, vae)

        chains.advance(manager, job)
        denoise_folder = store.dir_of(manager, job.plan[2]["job"])
        self.assertEqual((denoise_folder / "ref_0.safetensors").read_bytes(), b"ref")
        self.assertFalse((store.dir_of(manager, vae_id) / "ref_0.safetensors").exists())
        self.assertFalse((store.dir_of(manager, vae_id) / "ref_0.png").exists())
        self.assertTrue((store.dir_of(manager, vae_id) / "job.json").is_file())

    def test_settle_prunes_every_stage_tensor(self):
        manager, _ = self.make()
        job = queue.submit(manager, "gen", self.gen())
        chains.advance(manager, job)
        te_id = job.plan[0]["job"]
        (store.dir_of(manager, te_id) / "text.safetensors").write_bytes(b"text")
        te = store.read(manager, te_id)
        te.state = State.DONE
        store.write(manager, te)

        chains.advance(manager, job)
        denoise_id = job.plan[1]["job"]
        (store.dir_of(manager, denoise_id) / "latents.safetensors").write_bytes(b"latent")
        denoise = store.read(manager, denoise_id)
        denoise.state = State.DONE
        store.write(manager, denoise)

        chains.advance(manager, job)
        decode_id = job.plan[2]["job"]
        decode = store.read(manager, decode_id)
        decode.state = State.DONE
        store.write(manager, decode)

        chains.advance(manager, job)
        self.assertIs(store.read(manager, job.id).state, State.DONE)
        for stage_id in (te_id, denoise_id, decode_id):
            folder = store.dir_of(manager, stage_id)
            self.assertFalse(any(child.suffix == ".safetensors" for child in folder.iterdir()))
            self.assertTrue((folder / "job.json").is_file())

    def test_denoise_receives_the_producer_files(self):
        manager, _ = self.make()
        source = self.root / "data" / "000269.png"
        source.parent.mkdir(parents=True)
        source.write_bytes(b"img")
        job = queue.submit(manager, "gen", self.gen(images=["data/000269.png"]))

        chains.advance(manager, job)
        te_folder = store.dir_of(manager, job.plan[0]["job"])
        (te_folder / "text.safetensors").write_bytes(b"text")
        te = store.read(manager, job.plan[0]["job"])
        te.state = State.DONE
        store.write(manager, te)

        chains.advance(manager, job)
        vae_folder = store.dir_of(manager, job.plan[1]["job"])
        (vae_folder / "ref_0.safetensors").write_bytes(b"ref")
        vae = store.read(manager, job.plan[1]["job"])
        vae.state = State.DONE
        store.write(manager, vae)

        chains.advance(manager, job)
        denoise_folder = store.dir_of(manager, job.plan[2]["job"])
        self.assertTrue((denoise_folder / "text.safetensors").is_file())
        self.assertTrue((denoise_folder / "ref_0.safetensors").is_file())
