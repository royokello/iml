"""The stage functions and the generate_image wrapper."""

from __future__ import annotations

import contextlib
import importlib.util
import types
import unittest
from pathlib import Path
from unittest import mock

from flux3 import gen, stages

HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_CUDA = False
if HAS_TORCH:
    import torch

    HAS_CUDA = torch.cuda.is_available()


def _tensor(*shape):
    import torch

    return torch.zeros(*shape)


class MakeLatentsTest(unittest.TestCase):
    @unittest.skipUnless(HAS_TORCH, "torch is not installed")
    def test_make_latents_is_deterministic(self):
        first = stages.make_latents(512, 512, 7)
        second = stages.make_latents(512, 512, 7)
        self.assertTrue(torch.equal(first["latents"], second["latents"]))
        self.assertEqual(first["grid_h"], 64)
        self.assertEqual(first["grid_w"], 64)


class GenerateImageStageTest(unittest.TestCase):
    @unittest.skipUnless(HAS_CUDA, "CUDA is not available")
    def test_generate_image_passes_the_repo_root_to_each_stage(self):
        seen = {}
        image = object()

        def fake_encode_text(root, *args, **kwargs):
            seen["root"] = root
            return {
                "embeds": _tensor(1, 1, 1),
                "txt_ids": _tensor(1, 4),
                "negative_embeds": None,
                "negative_txt_ids": None,
            }

        def fake_make_latents(*args, **kwargs):
            return {
                "latents": _tensor(1, 4, 128),
                "img_ids": _tensor(4, 4),
                "sigmas": _tensor(2),
                "grid_h": 32,
                "grid_w": 32,
            }

        denoiser = types.SimpleNamespace(config=types.SimpleNamespace(flow_map=False))
        patches = {
            "encode_text": fake_encode_text,
            "encode_references": lambda *a, **k: [],
            "make_latents": fake_make_latents,
            "denoise_latents": lambda *a, **k: _tensor(1, 4, 128),
            "decode_latents": lambda *a, **k: image,
        }
        with contextlib.ExitStack() as stack:
            for name, function in patches.items():
                stack.enter_context(mock.patch.object(stages, name, function))
            stack.enter_context(
                mock.patch.object(gen, "_denoiser_on_device", lambda *a, **k: contextlib.nullcontext())
            )
            stack.enter_context(mock.patch.object(gen, "resolve_model_root", return_value=Path("/model")))
            gen.generate_image(
                "/repo",
                prompt="a cat",
                width=64,
                height=64,
                num_inference_steps=1,
                denoiser=denoiser,
            )
        self.assertEqual(seen["root"], "/repo")



    @unittest.skipUnless(HAS_CUDA, "CUDA is not available")
    def test_generate_image_calls_the_stages_in_order(self):
        calls = []
        image = object()

        def fake_encode_text(*args, **kwargs):
            calls.append("text")
            return {
                "embeds": _tensor(1, 1, 1),
                "txt_ids": _tensor(1, 4),
                "negative_embeds": None,
                "negative_txt_ids": None,
            }

        def fake_encode_references(*args, **kwargs):
            calls.append("refs")
            return []

        def fake_make_latents(*args, **kwargs):
            calls.append("latents")
            return {
                "latents": _tensor(1, 4, 128),
                "img_ids": _tensor(4, 4),
                "sigmas": _tensor(2),
                "grid_h": 32,
                "grid_w": 32,
            }

        def fake_denoise_latents(*args, **kwargs):
            calls.append("denoise")
            return _tensor(1, 4, 128)

        def fake_decode_latents(*args, **kwargs):
            calls.append("decode")
            return image

        denoiser = types.SimpleNamespace(config=types.SimpleNamespace(flow_map=False))
        patches = {
            "encode_text": fake_encode_text,
            "encode_references": fake_encode_references,
            "make_latents": fake_make_latents,
            "denoise_latents": fake_denoise_latents,
            "decode_latents": fake_decode_latents,
        }
        with contextlib.ExitStack() as stack:
            for name, function in patches.items():
                stack.enter_context(mock.patch.object(stages, name, function))
            stack.enter_context(
                mock.patch.object(gen, "_denoiser_on_device", lambda *a, **k: contextlib.nullcontext())
            )
            stack.enter_context(mock.patch.object(gen, "resolve_model_root", return_value=Path("/model")))
            result = gen.generate_image(
                "root",
                prompt="a cat",
                width=64,
                height=64,
                num_inference_steps=1,
                denoiser=denoiser,
            )
        self.assertEqual(calls, ["text", "refs", "latents", "denoise", "decode"])
        self.assertEqual(result, [image])


if __name__ == "__main__":
    unittest.main()
