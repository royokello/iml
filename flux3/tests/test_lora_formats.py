import tempfile
import unittest
from pathlib import Path

import numpy as np
from safetensors.numpy import save_file

from flux3.lora.formats import parse_lora_keys, read_lora_file


def _external(module: str) -> list[str]:
    """Return the two factor keys of one module in the ai-toolkit layout."""
    return [
        f"diffusion_model.{module}.lora_A.weight",
        f"diffusion_model.{module}.lora_B.weight",
    ]


def _write_lora(
    path: Path,
    keys: dict[str, tuple[int, ...]],
    metadata: dict | None = None,
) -> None:
    tensors = {key: np.zeros(shape, dtype=np.float32) for key, shape in keys.items()}
    save_file(tensors, str(path), metadata=metadata)


class ParseLoraKeysTest(unittest.TestCase):
    def test_maps_the_ai_toolkit_layout(self):
        entries = parse_lora_keys(_external("content_mode_blocks.image.0.q_proj"))
        self.assertEqual(list(entries), ["mode_blocks.image.0.attn.to_q"])

    def test_maps_every_leaf_name(self):
        leaves = {
            "q_proj": "attn.to_q",
            "k_proj": "attn.to_k",
            "v_proj": "attn.to_v",
            "attn_out": "attn.to_out",
            "mlp_in": "ff.linear_in",
            "mlp_out": "ff.linear_out",
        }
        for leaf, expected in leaves.items():
            with self.subTest(leaf=leaf):
                entries = parse_lora_keys(
                    _external(f"single_blocks.7.{leaf}")
                )
                self.assertEqual(
                    list(entries), [f"single_transformer_blocks.7.{expected}"]
                )

    def test_maps_content_and_single_families(self):
        entries = parse_lora_keys(
            _external("content_mode_blocks.image.2.mlp_in")
            + _external("single_blocks.3.attn_out")
        )
        self.assertEqual(
            sorted(entries),
            [
                "mode_blocks.image.2.ff.linear_in",
                "single_transformer_blocks.3.attn.to_out",
            ],
        )

    def test_keeps_the_txt_family_name(self):
        entries = parse_lora_keys(_external("txt_mode_blocks.4.v_proj"))
        self.assertEqual(list(entries), ["txt_mode_blocks.4.attn.to_v"])

    def test_keeps_the_image_cond_mode(self):
        entries = parse_lora_keys(
            _external("content_mode_blocks.image_cond.1.q_proj")
        )
        self.assertEqual(list(entries), ["mode_blocks.image_cond.1.attn.to_q"])

    def test_accepts_native_keys(self):
        entries = parse_lora_keys(
            [
                "single_transformer_blocks.3.ff.linear_in.lora_A.weight",
                "single_transformer_blocks.3.ff.linear_in.lora_B.weight",
            ]
        )
        self.assertEqual(list(entries), ["single_transformer_blocks.3.ff.linear_in"])

    def test_accepts_a_native_to_out_index(self):
        entries = parse_lora_keys(
            [
                "mode_blocks.image.0.attn.to_out.0.lora_A.weight",
                "mode_blocks.image.0.attn.to_out.0.lora_B.weight",
            ]
        )
        self.assertEqual(list(entries), ["mode_blocks.image.0.attn.to_out.0"])

    def test_unknown_leaf_is_rejected(self):
        with self.assertRaises(ValueError):
            parse_lora_keys(_external("content_mode_blocks.image.0.to_q"))

    def test_unknown_family_is_rejected(self):
        with self.assertRaises(ValueError):
            parse_lora_keys(_external("double_blocks.0.q_proj"))

    def test_missing_factor_is_rejected(self):
        with self.assertRaises(ValueError):
            parse_lora_keys(
                ["diffusion_model.single_blocks.0.q_proj.lora_A.weight"]
            )


class ReadLoraFileTest(unittest.TestCase):
    def test_rank_comes_from_the_down_factor(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "lora.safetensors"
            _write_lora(
                path,
                {
                    "diffusion_model.single_blocks.0.q_proj.lora_A.weight": (16, 3072),
                    "diffusion_model.single_blocks.0.q_proj.lora_B.weight": (3072, 16),
                },
            )
            lora = read_lora_file(path)
        self.assertEqual(lora.rank, 16)

    def test_alpha_defaults_to_rank(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "lora.safetensors"
            _write_lora(
                path,
                {
                    "diffusion_model.single_blocks.0.q_proj.lora_A.weight": (8, 32),
                    "diffusion_model.single_blocks.0.q_proj.lora_B.weight": (32, 8),
                },
                metadata={"ss_base_model_version": "flux3"},
            )
            lora = read_lora_file(path)
        self.assertEqual(lora.alpha, 8.0)

    def test_alpha_comes_from_metadata_when_present(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "lora.safetensors"
            _write_lora(
                path,
                {
                    "mode_blocks.image.0.attn.to_q.lora_A.weight": (8, 32),
                    "mode_blocks.image.0.attn.to_q.lora_B.weight": (32, 8),
                },
                metadata={"alpha": "4"},
            )
            lora = read_lora_file(path)
        self.assertEqual(lora.alpha, 4.0)

    def test_detects_the_external_format(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "lora.safetensors"
            _write_lora(
                path,
                {
                    "diffusion_model.single_blocks.0.q_proj.lora_A.weight": (8, 32),
                    "diffusion_model.single_blocks.0.q_proj.lora_B.weight": (32, 8),
                },
            )
            lora = read_lora_file(path)
        self.assertEqual(lora.format, "comfy")

    def test_detects_the_native_format(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "lora.safetensors"
            _write_lora(
                path,
                {
                    "single_transformer_blocks.0.attn.to_q.lora_A.weight": (8, 32),
                    "single_transformer_blocks.0.attn.to_q.lora_B.weight": (32, 8),
                },
            )
            lora = read_lora_file(path)
        self.assertEqual(lora.format, "native")
