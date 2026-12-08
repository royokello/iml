# video/character/tests/test_cache.py
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

from video.character.cache import (
    load_reference_cache,
    reference_signature,
    save_reference_cache,
)


class ReferenceCacheTest(unittest.TestCase):
    def test_round_trip_returns_the_arrays(self):
        entries = {"a": np.zeros((4, 3), dtype=np.float32)}
        signatures = {"a": "/refs/a.png:10"}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "refs.safetensors")
            save_reference_cache(path, "dinov2", 336, signatures, entries)
            loaded = load_reference_cache(path, "dinov2", 336, signatures)
        self.assertEqual(set(loaded), {"a"})
        np.testing.assert_array_equal(loaded["a"], entries["a"])

    def test_changed_signature_misses(self):
        entries = {"a": np.zeros((2, 3), dtype=np.float32)}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "refs.safetensors")
            save_reference_cache(path, "dinov2", 336, {"a": "x:1"}, entries)
            self.assertIsNone(
                load_reference_cache(path, "dinov2", 336, {"a": "x:2"})
            )

    def test_wrong_encoder_misses(self):
        entries = {"a": np.zeros((2, 3), dtype=np.float32)}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "refs.safetensors")
            save_reference_cache(path, "dinov2", 336, {"a": "x:1"}, entries)
            self.assertIsNone(
                load_reference_cache(path, "other", 336, {"a": "x:1"})
            )


class ReferenceSignatureTest(unittest.TestCase):
    def test_signature_changes_when_the_file_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "a.png")
            path.write_bytes(b"1234")
            first = reference_signature(path)
            stat = path.stat()
            os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000))
            second = reference_signature(path)
        self.assertNotEqual(first, second)


class StaleEntryTest(unittest.TestCase):
    def test_extra_cached_entries_are_dropped(self):
        entries = {
            "a": np.zeros((2, 3), dtype=np.float32),
            "gone": np.ones((2, 3), dtype=np.float32),
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "refs.safetensors")
            save_reference_cache(path, "dinov2", 336, {"a": "x:1"}, entries)
            loaded = load_reference_cache(path, "dinov2", 336, {"a": "x:1"})
        self.assertEqual(set(loaded), {"a"})
