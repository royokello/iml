"""Run one stage from a job folder."""

from __future__ import annotations

import unittest
from pathlib import Path
from types import SimpleNamespace

from manager import models, stages
from manager.job import Kind
from manager.tests.fakes import ManagerTestCase


class StageRunTest(ManagerTestCase):
    def fake_codec(self, saved):
        class Codec:
            def save(self, path, tensors):
                Path(path).parent.mkdir(parents=True, exist_ok=True)
                Path(path).write_bytes(b"x")
                saved[Path(path).name] = tensors

            def load(self, path):
                return saved[Path(path).name]

        return Codec()

    def test_te_writes_text_tensors(self):
        manager, _ = self.make()
        manager.model_loader = lambda *args: None
        saved = {}
        job = self.stage(
            Kind.TE,
            {"prompt": "a cat", "max_length": 512, "variant": "distill", "output": "text.safetensors"},
        )
        flux = SimpleNamespace(encode_text=lambda *a, **k: {"embeds": "e", "txt_ids": "t"})
        stages.run_te(job, manager, flux=flux, codec=self.fake_codec(saved))
        self.assertEqual(saved["text.safetensors"], {"embeds": "e", "txt_ids": "t"})

    def test_vae_encode_writes_one_file_per_reference(self):
        manager, _ = self.make()
        manager.model_loader = lambda *args: None
        saved = {}
        job = self.stage(
            Kind.VAE_ENCODE,
            {
                "images": ["ref_0.png", "ref_1.png"],
                "ref_size": 512,
                "outputs": ["ref_0.safetensors", "ref_1.safetensors"],
            },
        )
        flux = SimpleNamespace(
            encode_references=lambda *a, **k: [{"tokens": "a"}, {"tokens": "b"}]
        )
        stages.run_vae_encode(job, manager, flux=flux, codec=self.fake_codec(saved))
        self.assertEqual(sorted(saved), ["ref_0.safetensors", "ref_1.safetensors"])

    def test_denoise_writes_latents(self):
        manager, _ = self.make()
        spec = {
            "text": "text.safetensors",
            "refs": ["ref_0.safetensors"],
            "ref_drop": [0],
            "width": 512,
            "height": 512,
            "steps": 4,
            "seed": 7,
            "variant": "distill",
            "denoiser_quant": "q4",
            "loras": [],
            "output": "latents.safetensors",
        }
        manager.model_loader = lambda *args: None
        manager.denoisers[models.denoise_key(spec)] = "transformer"
        manager.governor = "guard"
        saved = {"text.safetensors": {"embeds": "e"}, "ref_0.safetensors": {"tokens": "c"}}
        job = self.stage(Kind.DENOISE, spec)
        seen = {}

        def denoise_latents(denoiser, **kwargs):
            seen.update(kwargs)
            return "out"

        flux = SimpleNamespace(
            make_latents=lambda width, height, seed, steps: {
                "latents": "l",
                "img_ids": "i",
                "sigmas": "s",
            },
            denoise_latents=denoise_latents,
        )
        stages.run_denoise(job, manager, flux=flux, codec=self.fake_codec(saved))
        self.assertEqual(saved["latents.safetensors"]["latents"], "out")
        self.assertEqual(seen["governor"], "guard")

    def test_decode_writes_the_output_atomically(self):
        manager, _ = self.make()
        manager.model_loader = lambda *args: None
        root = Path(manager.config["server_root"])
        (root / "flux3/output/p/h").mkdir(parents=True)

        class FakeImage:
            def __init__(self):
                self.paths = []

            def save(self, path, format=None):
                self.paths.append(Path(path))
                Path(path).write_bytes(b"png")

        image = FakeImage()
        job = self.stage(
            Kind.VAE_DECODE,
            {
                "latents": "latents.safetensors",
                "width": 512,
                "height": 512,
                "output": "p/h/out.png",
            },
        )
        flux = SimpleNamespace(decode_latents=lambda *a, **k: image)
        stages.run_vae_decode(
            job,
            manager,
            flux=flux,
            codec=self.fake_codec({"latents.safetensors": {"latents": "l"}}),
        )
        self.assertTrue((root / "flux3/output/p/h/out.png").exists())
        self.assertEqual(len(image.paths), 1)
        self.assertEqual(list((root / "flux3/output/p/h").glob("*.part")), [])

    def test_te_does_not_save_none_negatives(self):
        manager, _ = self.make()
        manager.model_loader = lambda *args: None
        saved = {}
        job = self.stage(
            Kind.TE,
            {"prompt": "a cat", "max_length": 512, "variant": "distill", "output": "text.safetensors"},
        )
        flux = SimpleNamespace(
            encode_text=lambda *a, **k: {
                "embeds": "e",
                "txt_ids": "t",
                "negative_embeds": None,
                "negative_txt_ids": None,
            }
        )
        stages.run_te(job, manager, flux=flux, codec=self.fake_codec(saved))
        self.assertEqual(saved["text.safetensors"], {"embeds": "e", "txt_ids": "t"})

    def test_vae_encode_saves_no_plain_integers(self):
        manager, _ = self.make()
        manager.model_loader = lambda *args: None
        saved = {}
        job = self.stage(
            Kind.VAE_ENCODE,
            {
                "images": ["ref_0.png"],
                "ref_size": 512,
                "outputs": ["ref_0.safetensors"],
            },
        )
        flux = SimpleNamespace(
            encode_references=lambda *a, **k: [
                {"tokens": "a", "ids": "i", "height": 64, "width": 64}
            ]
        )
        stages.run_vae_encode(job, manager, flux=flux, codec=self.fake_codec(saved))
        self.assertEqual(saved["ref_0.safetensors"], {"tokens": "a", "ids": "i"})

    def test_te_cache_hit_does_not_touch_the_model(self):
        manager, _ = self.make()
        manager.text_cache[("a cat", "", 512, "distill")] = {"embeds": "cached", "txt_ids": "t"}
        loads = []
        manager.model_loader = lambda mgr, job, keys: loads.append(set(keys))
        flux = SimpleNamespace(encode_text=lambda *a, **k: {"embeds": "fresh", "txt_ids": "t"})
        job = self.stage(
            Kind.TE,
            {"prompt": "a cat", "max_length": 512, "variant": "distill", "output": "text.safetensors"},
        )
        saved = {}
        stages.run_te(job, manager, flux=flux, codec=self.fake_codec(saved))
        self.assertEqual(saved["text.safetensors"], {"embeds": "cached", "txt_ids": "t"})
        self.assertEqual(loads, [])


if __name__ == "__main__":
    unittest.main()
