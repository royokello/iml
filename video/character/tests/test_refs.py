# video/character/tests/test_refs.py
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from video.character.image import flatten_alpha, grid_shape, resize_long_side
from video.character.refs import (
    ReferenceError,
    parse_reference_list,
    parse_references,
    safe_name,
)


class ImageHelpersTest(unittest.TestCase):
    def test_resize_long_side_stays_on_the_patch_grid(self):
        image = Image.new("RGB", (1000, 700))
        out = resize_long_side(image, 336)
        self.assertEqual(max(out.size), 336)
        self.assertEqual(out.size[0] % 14, 0)
        self.assertEqual(out.size[1] % 14, 0)

    def test_alpha_is_flattened_on_white(self):
        image = Image.new("RGBA", (4, 4), (0, 0, 0, 0))
        out = flatten_alpha(image)
        self.assertEqual(out.mode, "RGB")
        self.assertEqual(out.getpixel((0, 0)), (255, 255, 255))

    def test_grid_shape_counts_14_pixel_cells(self):
        self.assertEqual(grid_shape(Image.new("RGB", (518, 336))), (24, 37))

    def test_safe_name_normalizes_punctuation(self):
        self.assertEqual(safe_name("Blue Guy!"), "blue_guy")
        self.assertEqual(safe_name("A_b-2"), "a_b-2")


class ParseReferencesTest(unittest.TestCase):
    def test_name_equals_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "a.png")
            path.write_bytes(b"x")
            groups = parse_references([f"woman={path}"])
        self.assertEqual([g.name for g in groups], ["woman"])
        self.assertEqual(groups[0].paths, (path,))

    def test_plain_path_uses_the_file_stem(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "Blue Guy.png")
            path.write_bytes(b"x")
            groups = parse_references([str(path)])
        self.assertEqual(groups[0].name, "blue_guy")

    def test_repeated_name_groups_the_references(self):
        with tempfile.TemporaryDirectory() as tmp:
            first = Path(tmp, "a.png")
            second = Path(tmp, "b.png")
            first.write_bytes(b"x")
            second.write_bytes(b"x")
            groups = parse_references([f"woman={first}", f"woman={second}"])
        self.assertEqual(len(groups), 1)
        self.assertEqual(groups[0].paths, (first, second))

    def test_missing_file_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ReferenceError):
                parse_references([f"woman={Path(tmp, 'missing.png')}"])

    def test_non_image_suffix_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "notes.txt")
            path.write_text("x")
            with self.assertRaises(ReferenceError):
                parse_references([str(path)])

    def test_no_entries_raise(self):
        with self.assertRaises(ReferenceError):
            parse_references([])


class ParseReferenceListTest(unittest.TestCase):
    def test_strips_quotes_and_spaces(self):
        with tempfile.TemporaryDirectory() as tmp:
            first = Path(tmp, "a.png")
            second = Path(tmp, "b.png")
            first.write_bytes(b"x")
            second.write_bytes(b"x")
            paths = parse_reference_list(f' "{first}", \'{second}\' ')
        self.assertEqual(paths, [first, second])

    def test_empty_value_raises(self):
        with self.assertRaises(ReferenceError):
            parse_reference_list(' "", " " ')


class CommandLineQuotingTest(unittest.TestCase):
    def test_literal_outer_single_quotes_are_stripped(self):
        with tempfile.TemporaryDirectory() as tmp:
            first = Path(tmp, "a.png")
            second = Path(tmp, "b.png")
            first.write_bytes(b"x")
            second.write_bytes(b"x")
            value = f"\'\"{first}\", \"{second}\"\'"
            paths = parse_reference_list(value)
        self.assertEqual(paths, [first, second])
