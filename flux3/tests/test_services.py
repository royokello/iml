"""Tests for the shared-callable hooks in flux3.gen."""

from __future__ import annotations

import inspect
import unittest

from flux3.gen import generate_image


class ServicesTests(unittest.TestCase):
    def test_managed_detects_any_service(self):
        from flux3.gen import _managed

        self.assertFalse(_managed(None, None, None))
        self.assertTrue(_managed(object(), None, None))
        self.assertTrue(_managed(None, object(), None))
        self.assertTrue(_managed(None, None, object()))

    def test_generate_image_has_encode_text_parameter(self):
        self.assertIn("text_encoder_service", inspect.signature(generate_image).parameters)

    def test_generate_image_has_encode_image_parameter(self):
        self.assertIn("vae_encoder_service", inspect.signature(generate_image).parameters)

    def test_generate_image_has_decode_image_parameter(self):
        self.assertIn("vae_decoder_service", inspect.signature(generate_image).parameters)

    def test_generate_image_has_progress_parameter(self):
        self.assertIn("progress", inspect.signature(generate_image).parameters)
