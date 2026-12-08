"""Tests for prompt manifest parsing."""

from __future__ import annotations

import unittest

from manager.manifest import derive_seed, parse_manifest


class ManifestTests(unittest.TestCase):
    def test_txt_one_prompt_per_line(self):
        rows, errors = parse_manifest("p.txt", b"a cat\na dog\n", {})
        self.assertEqual(errors, [])
        self.assertEqual([row["prompt"] for row in rows], ["a cat", "a dog"])
        self.assertEqual(rows[0]["width"], 1024)
        self.assertRegex(rows[0]["output"], r"^000001_[0-9a-f]{6}\.png$")

    def test_txt_skips_blank_lines(self):
        rows, errors = parse_manifest("p.txt", b"a\n\n\nb\n", {})
        self.assertEqual(errors, [])
        self.assertEqual([row["line"] for row in rows], [1, 4])

    def test_csv_columns_override_defaults(self):
        data = b"prompt,width,height,steps\nsunset,768,512,24\n"
        rows, errors = parse_manifest("p.csv", data, {"width": 1024, "height": 1024, "steps": 16})
        self.assertEqual(errors, [])
        self.assertEqual((rows[0]["width"], rows[0]["height"], rows[0]["steps"]), (768, 512, 24))

    def test_csv_bom_is_ignored(self):
        rows, errors = parse_manifest("p.csv", b"\xef\xbb\xbfprompt\nhello\n", {})
        self.assertEqual(errors, [])
        self.assertEqual(rows[0]["prompt"], "hello")

    def test_csv_quoted_comma_in_prompt(self):
        rows, errors = parse_manifest("p.csv", b'prompt\n"a cat, asleep"\n', {})
        self.assertEqual(errors, [])
        self.assertEqual(rows[0]["prompt"], "a cat, asleep")

    def test_missing_prompt_reports_line(self):
        rows, errors = parse_manifest("p.csv", b"prompt,image\nok,\n,img.png\n", {})
        self.assertTrue(any("line 3" in error for error in errors))

    def test_bad_strength_reports_line(self):
        data = b"prompt,lora\nhello,a.safetensors:abc\n"
        rows, errors = parse_manifest("p.csv", data, {})
        self.assertTrue(any("line 2" in error for error in errors))

    def test_duplicate_output_reports_both_rows(self):
        data = b"prompt,output\none,same.png\ntwo,same.png\n"
        rows, errors = parse_manifest("p.csv", data, {})
        self.assertTrue(any("line 2" in error and "duplicate" in error for error in errors))
        self.assertTrue(any("line 3" in error and "duplicate" in error for error in errors))

    def test_unknown_column_is_an_error(self):
        rows, errors = parse_manifest("p.csv", b"prompt,bogus\nhello,1\n", {})
        self.assertEqual(rows, [])
        self.assertTrue(any("bogus" in error for error in errors))

    def test_seed_is_deterministic(self):
        first = derive_seed(7, "a cat", "data/cat.png")
        second = derive_seed(7, "a cat", "data/cat.png")
        self.assertEqual(first, second)
        self.assertNotEqual(first, derive_seed(7, "a dog", "data/cat.png"))

    def test_lora_mixture_parses(self):
        data = b'prompt,lora\nhello,"a.safetensors:0.8,b.safetensors"\n'
        rows, errors = parse_manifest("p.csv", data, {})
        self.assertEqual(errors, [])
        self.assertEqual(rows[0]["loras"], (("a.safetensors", 0.8), ("b.safetensors", 1.0)))

    def test_stream_denoiser_column(self):
        data = b"prompt,stream_denoiser\na,1\nb,0\nc,\nd,true\n"
        rows, errors = parse_manifest("p.csv", data, {})
        self.assertEqual(errors, [])
        self.assertEqual(
            [row["stream_denoiser"] for row in rows], [True, False, False, True]
        )

    def test_bad_stream_denoiser_reports_line(self):
        rows, errors = parse_manifest("p.csv", b"prompt,stream_denoiser\na,maybe\n", {})
        self.assertTrue(any("stream_denoiser" in error for error in errors))
