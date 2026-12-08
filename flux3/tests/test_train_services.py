"""Tests for the shared-callable hooks in flux3 training."""

from __future__ import annotations

import importlib.util
import inspect
import unittest


@unittest.skipUnless(importlib.util.find_spec("torch"), "torch required")
class TrainServicesTests(unittest.TestCase):
    def test_dataset_accepts_encode_callables(self):
        from flux3.train.sources import create_flux3_dataset

        parameters = inspect.signature(create_flux3_dataset).parameters
        self.assertIn("text_encoder_service", parameters)
        self.assertIn("vae_encoder_service", parameters)

    def test_train_accepts_encoders_and_generator(self):
        from flux3.train.main import main

        parameters = inspect.signature(main).parameters
        self.assertIn("text_encoder_service", parameters)
        self.assertIn("vae_encoder_service", parameters)
        self.assertIn("generator", parameters)
        self.assertIn("progress", parameters)
