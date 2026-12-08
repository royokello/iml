import tempfile
import unittest
from pathlib import Path

from PIL import Image

from image.dedup.grouping import scan_images


class ScanImagesTest(unittest.TestCase):
    def _tree(self, root: Path) -> None:
        Image.new("RGB", (32, 32), (200, 10, 10)).save(root / "top.png")
        nested = root / "nested"
        nested.mkdir()
        Image.new("RGB", (32, 32), (10, 200, 10)).save(nested / "inner.png")

    def test_top_level_only_by_default(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._tree(root)
            items, _ = scan_images(root, 8)
        self.assertEqual([Path(item[0]).name for item in items], ["top.png"])

    def test_recursive_includes_subfolders(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._tree(root)
            items, _ = scan_images(root, 8, recursive=True)
        self.assertEqual(
            sorted(Path(item[0]).name for item in items), ["inner.png", "top.png"]
        )
