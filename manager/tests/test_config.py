"""Tests for the bootstrap config dict."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from manager.config import CONFIG_DEFAULTS, build_governor, load_config, save_config


class ConfigTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.home = Path(self._tmp.name)
        self.config = self.home / "settings.json"

    def test_missing_file_returns_defaults(self):
        config = load_config(self.config)
        self.assertEqual(config, CONFIG_DEFAULTS)
        self.assertIsNone(config["server_root"])

    def test_no_path_returns_defaults_without_reading_a_file(self):
        self.config.write_text('{"port": 1}')
        self.assertEqual(load_config(), CONFIG_DEFAULTS)

    def test_saving_without_a_path_does_nothing(self):
        save_config({"port": 1}, None)
        self.assertFalse(self.config.exists())

    def test_round_trip(self):
        config = dict(CONFIG_DEFAULTS)
        config["server_root"] = "/data/IML"
        config["port"] = 6000
        save_config(config, self.config)
        loaded = load_config(self.config)
        self.assertEqual(loaded["server_root"], "/data/IML")
        self.assertEqual(loaded["port"], 6000)

    def test_no_resident_or_reserve_keys(self):
        config = load_config(self.config)
        self.assertNotIn("resident_text_encoder", config)
        self.assertNotIn("resident_vae", config)
        self.assertNotIn("reserve_bytes", config)

    def test_the_cache_defaults_to_empty(self):
        config = load_config(self.config)
        self.assertEqual(config["cache"], [])

    def test_the_thermal_guard_defaults_to_off(self):
        config = load_config(self.config)
        self.assertIsNone(config["max_temp"])
        self.assertEqual(config["temp_poll"], 4.0)

    def test_build_governor_is_none_when_off(self):
        self.assertIsNone(build_governor({"max_temp": None}))
        self.assertIsNone(build_governor({"max_temp": 0}))

    def test_build_governor_uses_the_config(self):
        governor = build_governor({"max_temp": 80, "temp_poll": 2.0})
        self.assertEqual(governor.limit_c, 80)
        self.assertEqual(governor.poll_s, 2.0)

    def test_concurrent_limits_default_to_one(self):
        config = load_config(self.config)
        self.assertEqual(config["max_active_jobs"], 1)
        self.assertEqual(config["max_training_jobs"], 1)
        self.assertEqual(config["max_te_jobs"], 1)
        self.assertEqual(config["max_vae_jobs"], 1)
        self.assertEqual(config["max_denoise_jobs"], 1)
        self.assertNotIn("max_jobs", config)
        self.assertNotIn("max_heavy_jobs", config)
        self.assertNotIn("max_generation_jobs", config)
