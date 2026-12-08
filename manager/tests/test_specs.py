"""Tests for job spec parsing."""

from __future__ import annotations

import unittest

from manager.job import Kind
from manager.specs import SpecError, gen_group_key, inputs_of, parse_loras, parse_spec


class SpecTests(unittest.TestCase):
    def test_gen_minimal(self):
        spec = parse_spec("gen", {"output": "a.png", "prompt": "a cat"})
        self.assertEqual(spec["prompt"], "a cat")
        self.assertEqual(spec["width"], 1024)
        self.assertEqual(spec["steps"], 16)
        self.assertEqual(spec["variant"], "distill")
        self.assertEqual(spec["denoiser_quant"], "q4-max")

    def test_accepts_kind_enum(self):
        spec = parse_spec(Kind.GEN, {"output": "a.png", "prompt": "a cat"})
        self.assertEqual(spec["prompt"], "a cat")

    def test_gen_group_key_ignores_size_and_steps(self):
        first = parse_spec("gen", {"output": "a.png", "prompt": "a cat", "width": 512, "height": 512, "steps": 4})
        second = parse_spec("gen", {"output": "a.png", "prompt": "a dog", "width": 768, "height": 768, "steps": 8})
        self.assertEqual(gen_group_key(first), gen_group_key(second))

    def test_gen_group_key_tracks_the_lora_strength(self):
        first = parse_spec("gen", {"output": "a.png", "prompt": "a cat", "loras": [("x.safetensors", 0.8)]})
        second = parse_spec("gen", {"output": "a.png", "prompt": "a cat", "loras": [("x.safetensors", 1.0)]})
        self.assertNotEqual(gen_group_key(first), gen_group_key(second))

    def test_stream_denoiser_defaults_off(self):
        spec = parse_spec("gen", {"output": "a.png", "prompt": "a cat"})
        self.assertFalse(spec["stream_denoiser"])

    def test_stream_denoiser_accepts_text(self):
        spec = parse_spec("gen", {"output": "a.png", "prompt": "a cat", "stream_denoiser": "true"})
        self.assertTrue(spec["stream_denoiser"])

    def test_stream_denoiser_rejects_a_bad_value(self):
        with self.assertRaises(SpecError):
            parse_spec("gen", {"output": "a.png", "prompt": "a cat", "stream_denoiser": "maybe"})

    def test_gen_group_key_tracks_the_stream_mode(self):
        first = parse_spec("gen", {"output": "a.png", "prompt": "a cat"})
        second = parse_spec(
            "gen", {"output": "a.png", "prompt": "a cat", "stream_denoiser": True}
        )
        self.assertNotEqual(gen_group_key(first), gen_group_key(second))

    def test_gen_unknown_field_is_named(self):
        with self.assertRaises(SpecError) as caught:
            parse_spec("gen", {"output": "a.png", "prompt": "a cat", "bogus": 1})
        self.assertIn("bogus", str(caught.exception))

    def test_gen_missing_prompt_raises(self):
        with self.assertRaises(SpecError):
            parse_spec("gen", {"output": "a.png"})

    def test_gen_zero_steps_raises(self):
        with self.assertRaises(SpecError):
            parse_spec("gen", {"output": "a.png", "prompt": "a cat", "steps": 0})

    def test_gen_lists_become_tuples(self):
        spec = parse_spec(
            "gen",
            {"output": "a.png", "prompt": "x", "images": ["a.png"], "ref_drop": [1], "loras": [["l.safetensors", 0.5]]},
        )
        self.assertEqual(spec["images"], ("a.png",))
        self.assertEqual(spec["ref_drop"], (1,))
        self.assertEqual(spec["loras"], (("l.safetensors", 0.5),))

    def test_train_defaults(self):
        spec = parse_spec("train", {"project": "p", "trigger": "tok"})
        self.assertEqual(spec["steps"], 512)
        self.assertEqual(spec["rank"], 16)
        self.assertEqual(spec["alpha"], 8)
        self.assertEqual(spec["checkpoint_steps"], 256)
        self.assertIsNone(spec["sources"])

    def test_train_requires_trigger(self):
        with self.assertRaises(SpecError):
            parse_spec("train", {"project": "p"})

    def test_loras_parse(self):
        self.assertEqual(
            parse_loras("a.safetensors:0.8,b.safetensors:1"),
            (("a.safetensors", 0.8), ("b.safetensors", 1.0)),
        )

    def test_negative_strength_raises(self):
        with self.assertRaises(SpecError):
            parse_spec("gen", {"output": "a.png", "prompt": "x", "loras": [["a.safetensors", -1.0]]})

    def test_unknown_kind_raises(self):
        with self.assertRaises(SpecError):
            parse_spec("sample", {"prompt": "x"})

    def test_inputs_of_gen_lists_loras_only(self):
        spec = parse_spec(
            "gen",
            {"output": "a.png", "prompt": "x", "images": ["data/a.png"], "loras": [["l/x.safetensors", 1.0]]},
        )
        self.assertEqual(inputs_of("gen", spec), ["l/x.safetensors"])

    def test_inputs_of_train_defaults_to_project_images(self):
        spec = parse_spec("train", {"project": "data/proj", "trigger": "tok"})
        self.assertEqual(inputs_of("train", spec), ["data/proj/images"])


class RefDropTests(unittest.TestCase):
    def test_ref_drop_must_match_the_reference_count(self):
        with self.assertRaises(SpecError):
            parse_spec(
                "gen",
                {
                    "output": "a.png",
                    "prompt": "x",
                    "output": "a.png",
                    "images": ["a.png", "b.png"],
                    "ref_drop": [0],
                },
            )

    def test_output_is_required(self):
        with self.assertRaises(SpecError):
            parse_spec("gen", {"prompt": "x"})
