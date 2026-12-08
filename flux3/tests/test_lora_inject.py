import tempfile
import unittest
from pathlib import Path

import numpy as np
from safetensors.numpy import save_file

from flux3.lora.formats import read_lora_file
from flux3.lora.inject import apply_loras, load_lora, resolve_module_name

try:
    import torch
except ImportError:  # The Linux venv has no torch.
    torch = None


class ResolveModuleNameTest(unittest.TestCase):
    def test_exact_match(self):
        name = resolve_module_name(
            ["mode_blocks.image.0.attn.to_q"], "mode_blocks.image.0.attn.to_q"
        )
        self.assertEqual(name, "mode_blocks.image.0.attn.to_q")

    def test_output_projection_finds_its_list_index(self):
        name = resolve_module_name(
            ["mode_blocks.image.0.attn.to_out.0"], "mode_blocks.image.0.attn.to_out"
        )
        self.assertEqual(name, "mode_blocks.image.0.attn.to_out.0")

    def test_missing_module_returns_none(self):
        self.assertIsNone(
            resolve_module_name(["mode_blocks.image.0.attn.to_q"], "mode_blocks.image.0.ff.linear_in")
        )


def _tensor(shape: tuple[int, ...], offset: float = 0.0) -> np.ndarray:
    return np.arange(np.prod(shape), dtype=np.float32).reshape(shape) + 1.0 + offset


def _write_lora(
    path: Path, keys: dict[str, tuple[int, ...]], offset: float = 0.0
) -> None:
    tensors = {key: _tensor(shape, offset) for key, shape in keys.items()}
    save_file(tensors, str(path))


def _build_model():
    import torch.nn as nn

    dim = 8

    class Attention(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.to_q = nn.Linear(dim, dim, bias=False)
            self.to_k = nn.Linear(dim, dim, bias=False)
            self.to_v = nn.Linear(dim, dim, bias=False)
            self.to_out = nn.ModuleList([nn.Linear(dim, dim, bias=False), nn.Dropout(0.0)])

    class FeedForward(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.linear_in = nn.Linear(dim, 2 * dim, bias=False)
            self.linear_out = nn.Linear(dim, dim, bias=False)

    class Block(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.attn = Attention()
            self.ff = FeedForward()

    class Model(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.mode_blocks = nn.ModuleDict({"image": nn.ModuleList([Block()])})

    return Model()


@unittest.skipUnless(torch is not None, "torch is not installed")
class ApplyLorasTest(unittest.TestCase):
    def test_loads_an_ai_toolkit_checkpoint(self):
        rank = 2
        keys = {
            "diffusion_model.content_mode_blocks.image.0.q_proj.lora_A.weight": (rank, 8),
            "diffusion_model.content_mode_blocks.image.0.q_proj.lora_B.weight": (8, rank),
            "diffusion_model.content_mode_blocks.image.0.attn_out.lora_A.weight": (rank, 8),
            "diffusion_model.content_mode_blocks.image.0.attn_out.lora_B.weight": (8, rank),
            "diffusion_model.content_mode_blocks.image.0.mlp_in.lora_A.weight": (rank, 8),
            "diffusion_model.content_mode_blocks.image.0.mlp_in.lora_B.weight": (16, rank),
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "quality.safetensors"
            _write_lora(path, keys)
            model = _build_model()
            injected = apply_loras(model, {str(path): 1.0})

        self.assertEqual(injected, 6)
        block = model.mode_blocks["image"][0]
        expected_b = keys["diffusion_model.content_mode_blocks.image.0.q_proj.lora_B.weight"]
        stored = block.attn.to_q.lora_B.detach().numpy()
        self.assertEqual(stored.shape, expected_b)
        self.assertAlmostEqual(float(stored[0, 0]), 1.0, places=5)
        self.assertAlmostEqual(float(stored[-1, -1]), expected_b[0] * expected_b[1], places=5)

    def test_resolves_the_output_projection_module_list(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "quality.safetensors"
            _write_lora(
                path,
                {
                    "diffusion_model.content_mode_blocks.image.0.attn_out.lora_A.weight": (2, 8),
                    "diffusion_model.content_mode_blocks.image.0.attn_out.lora_B.weight": (8, 2),
                },
            )
            model = _build_model()
            apply_loras(model, {str(path): 1.0})

        self.assertEqual(model.mode_blocks["image"][0].attn.to_out[0].lora_B.shape, (8, 2))

    def test_rejects_a_mismatched_output_shape(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.safetensors"
            _write_lora(
                path,
                {
                    "diffusion_model.content_mode_blocks.image.0.mlp_in.lora_A.weight": (2, 8),
                    "diffusion_model.content_mode_blocks.image.0.mlp_in.lora_B.weight": (8, 2),
                },
            )
            model = _build_model()
            with self.assertRaises(RuntimeError):
                apply_loras(model, {str(path): 1.0})

    def test_strength_scales_both_factors(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "quality.safetensors"
            _write_lora(
                path,
                {
                    "diffusion_model.content_mode_blocks.image.0.q_proj.lora_A.weight": (2, 8),
                    "diffusion_model.content_mode_blocks.image.0.q_proj.lora_B.weight": (8, 2),
                },
            )
            model = _build_model()
            apply_loras(model, {str(path): 4.0})

        base = model.mode_blocks["image"][0].attn.to_q
        expected = (2, 8)
        self.assertEqual(tuple(base.lora_A.shape), expected)
        self.assertAlmostEqual(float(base.lora_A[0, 0]), 2.0, places=5)

    def test_two_checkpoints_own_disjoint_rank_blocks(self):
        a_key = "diffusion_model.content_mode_blocks.image.0.q_proj.lora_A.weight"
        b_key = "diffusion_model.content_mode_blocks.image.0.q_proj.lora_B.weight"
        with tempfile.TemporaryDirectory() as tmp:
            first = Path(tmp) / "first.safetensors"
            second = Path(tmp) / "second.safetensors"
            _write_lora(first, {a_key: (2, 8), b_key: (8, 2)})
            _write_lora(second, {a_key: (3, 8), b_key: (8, 3)})
            model = _build_model()
            apply_loras(model, {str(first): 1.0, str(second): 1.0})

        base = model.mode_blocks["image"][0].attn.to_q
        down = base.lora_A.detach().numpy()
        up = base.lora_B.detach().numpy()
        self.assertEqual(down.shape, (5, 8))
        np.testing.assert_allclose(down[:2], _tensor((2, 8)), rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(down[2:], _tensor((3, 8)), rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(up[:, :2], _tensor((8, 2)), rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(up[:, 2:], _tensor((8, 3)), rtol=1e-6, atol=1e-6)
        expected = _tensor((8, 2)) @ _tensor((2, 8)) + _tensor((8, 3)) @ _tensor((3, 8))
        np.testing.assert_allclose(up @ down, expected, rtol=1e-5, atol=1e-5)

    def test_load_lora_replaces_the_previous_checkpoint(self):
        keys = {
            "diffusion_model.content_mode_blocks.image.0.q_proj.lora_A.weight": (2, 8),
            "diffusion_model.content_mode_blocks.image.0.q_proj.lora_B.weight": (8, 2),
        }
        with tempfile.TemporaryDirectory() as tmp:
            first = Path(tmp) / "first.safetensors"
            second = Path(tmp) / "second.safetensors"
            _write_lora(first, keys, offset=0.0)
            _write_lora(second, keys, offset=100.0)
            model = _build_model()
            apply_loras(model, {str(first): 1.0})
            load_lora(model, read_lora_file(second))

        stored = model.mode_blocks["image"][0].attn.to_q.lora_A.detach().numpy()
        self.assertAlmostEqual(float(stored[0, 0]), 101.0, places=5)

    def test_native_checkpoint_round_trips(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "native.safetensors"
            _write_lora(
                path,
                {
                    "mode_blocks.image.0.attn.to_q.lora_A.weight": (2, 8),
                    "mode_blocks.image.0.attn.to_q.lora_B.weight": (8, 2),
                },
            )
            model = _build_model()
            apply_loras(model, {str(path): 1.0})

        self.assertEqual(model.mode_blocks["image"][0].attn.to_q.lora_A.shape, (2, 8))


class FormatReadBackTest(unittest.TestCase):
    def test_read_lora_file_agrees_with_the_parser(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "quality.safetensors"
            _write_lora(
                path,
                {
                    "diffusion_model.content_mode_blocks.image_cond.4.mlp_out.lora_A.weight": (2, 8),
                    "diffusion_model.content_mode_blocks.image_cond.4.mlp_out.lora_B.weight": (8, 2),
                },
            )
            lora = read_lora_file(path)
        self.assertEqual(list(lora.entries), ["mode_blocks.image_cond.4.ff.linear_out"])
