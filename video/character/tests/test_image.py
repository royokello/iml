# video/character/tests/test_image.py
import unittest

import numpy as np
from PIL import Image

from video.character.image import content_box, crop_region, parse_ratio


def _letterboxed(width: int = 200, height: int = 100, bar: int = 20) -> Image.Image:
    array = np.full((height, width, 3), 128, dtype=np.uint8)
    array[:bar, :, :] = 0
    array[height - bar :, :, :] = 0
    return Image.fromarray(array)


class ContentBoxTest(unittest.TestCase):
    def test_finds_top_and_bottom_bars(self):
        self.assertEqual(content_box(_letterboxed()), (0, 20, 200, 80))

    def test_finds_pillarbox_bars(self):
        array = np.full((100, 200, 3), 128, dtype=np.uint8)
        array[:, :30, :] = 0
        array[:, 170:, :] = 0
        self.assertEqual(content_box(Image.fromarray(array)), (30, 0, 170, 100))

    def test_no_bars_returns_the_full_frame(self):
        image = Image.fromarray(np.full((100, 200, 3), 128, dtype=np.uint8))
        self.assertEqual(content_box(image), (0, 0, 200, 100))

    def test_a_dark_scene_beyond_the_limit_is_not_trimmed(self):
        array = np.full((100, 200, 3), 128, dtype=np.uint8)
        array[:45, :, :] = 0
        self.assertEqual(content_box(Image.fromarray(array)), (0, 0, 200, 100))


class CropRegionTest(unittest.TestCase):
    def test_scale_expands_around_the_center(self):
        self.assertEqual(
            crop_region((60, 60, 100, 100), 2.0, 1.0, (0, 0, 200, 200)),
            (40, 40, 120, 120),
        )

    def test_ratio_changes_the_shape(self):
        region = crop_region((60, 60, 100, 100), 2.0, 0.8, (0, 0, 200, 200))
        left, top, right, bottom = region
        self.assertEqual((right - left, bottom - top), (80, 100))

    def test_region_is_clamped_to_the_content(self):
        left, top, right, bottom = crop_region(
            (5, 5, 45, 45), 4.0, 1.0, (0, 20, 200, 80)
        )
        self.assertGreaterEqual(left, 0)
        self.assertGreaterEqual(top, 20)
        self.assertLessEqual(right, 200)
        self.assertLessEqual(bottom, 80)


class ParseRatioTest(unittest.TestCase):
    def test_accepts_colon_and_x_and_decimal(self):
        self.assertAlmostEqual(parse_ratio("1:1"), 1.0)
        self.assertAlmostEqual(parse_ratio("4:5"), 0.8)
        self.assertAlmostEqual(parse_ratio("16x9"), 16 / 9)
        self.assertAlmostEqual(parse_ratio("1.5"), 1.5)

    def test_rejects_bad_values(self):
        with self.assertRaises(ValueError):
            parse_ratio("0")
        with self.assertRaises(ValueError):
            parse_ratio("a:b")
