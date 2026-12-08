# video/character/tests/test_report.py
import csv
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from video.character.report import SCORE_COLUMNS, write_preview, write_scores


class WriteScoresTest(unittest.TestCase):
    def test_header_is_exact(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "scores.csv")
            write_scores(path, [])
            header = path.read_text().splitlines()[0]
        self.assertEqual(header, ",".join(SCORE_COLUMNS))

    def test_one_row_per_record(self):
        rows = [
            {"frame": 12, "second": 0.5, "character": "a", "score": 0.8,
             "margin": 0.2, "box": "1,2,3,4", "file": "x.png"},
            {"frame": 15, "second": 1.0, "character": "b", "score": 0.7,
             "margin": 0.1, "box": "5,6,7,8", "file": "y.png"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "scores.csv")
            write_scores(path, rows)
            with path.open(newline="") as handle:
                parsed = list(csv.DictReader(handle))
        self.assertEqual(len(parsed), 2)
        self.assertEqual(parsed[0]["box"], "1,2,3,4")
        self.assertEqual(parsed[1]["character"], "b")


class WritePreviewTest(unittest.TestCase):
    def test_counts_the_images_it_uses(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp, "a")
            folder.mkdir()
            for index in range(3):
                Image.new("RGB", (64, 64), (index, 0, 0)).save(folder / f"{index:03d}.png")
            used = write_preview(folder, Path(tmp, "preview.jpg"), limit=10)
        self.assertEqual(used, 3)

    def test_empty_folder_writes_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp, "a")
            folder.mkdir()
            target = Path(tmp, "preview.jpg")
            self.assertEqual(write_preview(folder, target, limit=10), 0)
            self.assertFalse(target.exists())
