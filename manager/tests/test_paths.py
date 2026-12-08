"""Tests for root-relative path resolution."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from manager.paths import GEN_OUTPUT_DIR, PathError, resolve_output, resolve_under, to_relative


class PathTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name) / "root"
        self.root.mkdir()

    def test_relative_resolves_under_root(self):
        (self.root / "data" / "example").mkdir(parents=True)
        result = resolve_under(self.root, "data/example")
        self.assertEqual(result, (self.root / "data" / "example").resolve())

    def test_backslash_is_normalized(self):
        (self.root / "flux3" / "loras").mkdir(parents=True)
        result = resolve_under(self.root, "flux3\\loras\\x.safetensors")
        self.assertEqual(result, (self.root / "flux3" / "loras" / "x.safetensors").resolve())

    def test_absolute_is_rejected(self):
        with self.assertRaises(PathError):
            resolve_under(self.root, "/etc/passwd")

    def test_parent_escape_is_rejected(self):
        with self.assertRaises(PathError):
            resolve_under(self.root, "../outside.png")

    def test_symlink_escape_is_rejected(self):
        outside = Path(self._tmp.name) / "outside"
        outside.mkdir()
        (self.root / "link").symlink_to(outside)
        with self.assertRaises(PathError):
            resolve_under(self.root, "link/file.png")

    def test_to_relative_uses_forward_slashes(self):
        self.assertEqual(to_relative(self.root, self.root / "a" / "b.png"), "a/b.png")

    def test_relative_output_resolves_under_the_gen_output_folder(self):
        result = resolve_output(self.root, "bbcbjpov/a2dc906e/512x512/a.png")
        self.assertEqual(
            result,
            (self.root / GEN_OUTPUT_DIR / "bbcbjpov" / "a2dc906e" / "512x512" / "a.png").resolve(),
        )

    def test_absolute_output_is_used_as_given(self):
        target = Path(self._tmp.name) / "elsewhere" / "a.png"
        self.assertEqual(resolve_output(self.root, str(target)), target.resolve())

    def test_relative_output_cannot_escape_the_gen_output_folder(self):
        with self.assertRaises(PathError):
            resolve_output(self.root, "../../evil.png")
