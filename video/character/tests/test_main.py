# video/character/tests/test_main.py
import io
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from PIL import Image

from video.character.main import (
    _clean_folders,
    _record_frame,
    build_parser,
    main,
    options_from_args,
)
from video.character.frames import Frame
from video.character.match import Assignment, Box


class ParserTest(unittest.TestCase):
    def test_defaults(self):
        options = options_from_args(build_parser().parse_args(
            ["-i", "a.mp4", "-o", "out", "--ref", "woman=ref.png"]
        ))
        self.assertEqual(options.ref_entries, ("woman=ref.png",))
        self.assertEqual(options.fps, 2.0)
        self.assertEqual(options.heat, 0.40)
        self.assertEqual(options.threshold, 0.40)
        self.assertEqual(options.matcher, "faces")
        self.assertFalse(options.clean)
        self.assertFalse(options.crop_face)
        self.assertEqual(options.crop_scale, 2.5)
        self.assertEqual(options.crop_ratio, 1.0)
        self.assertEqual(options.min_area, 0.02)
        self.assertEqual(options.max_blobs, 4)
        self.assertEqual(options.frame_size, 518)
        self.assertEqual(options.ref_size, 336)
        self.assertEqual(options.preview, 20)
        self.assertEqual(options.batch, 4)
        self.assertEqual(options.precision, "fp32")
        self.assertIsNone(options.limit)

    def test_at_least_one_reference_source_is_required(self):
        with self.assertRaises(ValueError):
            options_from_args(build_parser().parse_args(["-i", "a.mp4", "-o", "out"]))

    def test_fps_must_be_positive(self):
        with self.assertRaises(SystemExit):
            build_parser().parse_args(
                ["-i", "a.mp4", "-o", "out", "--ref", "woman=ref.png", "--fps", "0"]
            )


class DryRunTest(unittest.TestCase):
    def test_lists_references_without_importing_torch(self):
        with tempfile.TemporaryDirectory() as tmp:
            first = Path(tmp, "blue_guy.png")
            second = Path(tmp, "red.png")
            Image.new("RGB", (64, 64)).save(first)
            Image.new("RGB", (64, 64)).save(second)
            video = Path(tmp, "clip.mp4")
            video.write_bytes(b"")
            out = Path(tmp, "out")
            buffer = io.StringIO()
            with redirect_stdout(buffer):
                main([
                    "-i", str(video),
                    "-o", str(out),
                    "--ref", f"blue_guy={first}",
                    "--ref", f"red={second}",
                    "--dry-run",
                ])
            text = buffer.getvalue()
        self.assertIn("blue_guy", text)
        self.assertIn("red", text)
        self.assertNotIn("torch", sys.modules)

    def test_missing_reference_file_exits_with_an_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            video = Path(tmp, "clip.mp4")
            video.write_bytes(b"")
            with self.assertRaises(SystemExit):
                main([
                    "-i", str(video),
                    "-o", str(Path(tmp, "out")),
                    "--ref", f"woman={Path(tmp, 'missing.png')}",
                    "--dry-run",
                ])


class RefsListTest(unittest.TestCase):
    def test_dry_run_accepts_a_comma_separated_refs_value(self):
        with tempfile.TemporaryDirectory() as tmp:
            first = Path(tmp, "one.jpg")
            second = Path(tmp, "two.jpg")
            Image.new("RGB", (64, 64)).save(first)
            Image.new("RGB", (64, 64)).save(second)
            video = Path(tmp, "clip.mp4")
            video.write_bytes(b"")
            buffer = io.StringIO()
            with redirect_stdout(buffer):
                main([
                    "-i", str(video),
                    "-o", str(Path(tmp, "out")),
                    "--refs", f'"{first}", "{second}"',
                    "--name", "woman",
                    "--dry-run",
                ])
            text = buffer.getvalue()
        self.assertIn("2 images in 1 characters (woman: 2)", text)
        self.assertNotIn("torch", sys.modules)

    def test_refs_entries_are_kept_for_the_run(self):
        options = options_from_args(build_parser().parse_args(
            ["-i", "a.mp4", "-o", "out", "--refs", '"a.jpg", "b.jpg"']
        ))
        self.assertEqual(options.ref_lists, ('"a.jpg", "b.jpg"',))
        self.assertEqual(options.name, "character")

    def test_refs_accepts_the_tokens_cmd_produces(self):
        tokens = ["'D:\\a.jpg\",", "D:\\b.jpg,", "D:\\c.jpg\"'"]
        options = options_from_args(build_parser().parse_args(
            ["-i", "a.mp4", "-o", "out", "--refs", *tokens]
        ))
        self.assertEqual(options.ref_lists, tuple(tokens))


class CleanFoldersTest(unittest.TestCase):
    def test_removes_png_and_keeps_other_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            folder = output / "woman"
            folder.mkdir()
            (folder / "000001.png").write_bytes(b"x")
            (folder / "notes.txt").write_text("keep")
            _clean_folders(output, ["woman"])
            self.assertFalse((folder / "000001.png").exists())
            self.assertTrue((folder / "notes.txt").exists())


class MatcherTest(unittest.TestCase):
    def test_dinov2_matcher_is_accepted(self):
        options = options_from_args(build_parser().parse_args(
            ["-i", "a.mp4", "-o", "out", "--ref", "woman=ref.png", "--matcher", "dinov2"]
        ))
        self.assertEqual(options.matcher, "dinov2")


class RecordFrameTest(unittest.TestCase):
    def _assignment(self, name, box):
        return Assignment(character=name, score=0.9, margin=0.8, box=box)

    def test_full_frame_is_saved_once_per_character(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            frame = Frame(7, 0.1, Image.new("RGB", (100, 80), (10, 10, 10)))
            rows = _record_frame(
                frame,
                [
                    self._assignment("a", Box(10, 10, 40, 40)),
                    self._assignment("a", Box(50, 10, 90, 50)),
                ],
                output,
                "000007",
            )
            with Image.open(output / "a" / "000007.png") as saved:
                size = saved.size
        self.assertEqual(size, (100, 80))
        self.assertEqual(len(rows), 2)

    def test_face_crop_scale_expands_around_the_center(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            frame = Frame(7, 0.1, Image.new("RGB", (200, 200), (10, 10, 10)))
            rows = _record_frame(
                frame,
                [self._assignment("a", Box(60, 60, 100, 100))],
                output,
                "000007",
                crop_face=True,
                crop_scale=2.0,
            )
            with Image.open(output / "a" / "000007.png") as saved:
                size = saved.size
        self.assertEqual(size, (80, 80))
        self.assertEqual(rows[0]["box"], "40,40,120,120")

    def test_face_crop_scale_is_clamped_to_the_frame(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            frame = Frame(7, 0.1, Image.new("RGB", (100, 100), (10, 10, 10)))
            _record_frame(
                frame,
                [self._assignment("a", Box(5, 5, 45, 45))],
                output,
                "000007",
                crop_face=True,
                crop_scale=4.0,
            )
            with Image.open(output / "a" / "000007.png") as saved:
                size = saved.size
        self.assertEqual(size, (100, 100))

    def test_face_crop_names_each_face(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            frame = Frame(7, 0.1, Image.new("RGB", (100, 80)))
            _record_frame(
                frame,
                [
                    self._assignment("a", Box(10, 10, 40, 40)),
                    self._assignment("b", Box(50, 10, 80, 40)),
                ],
                output,
                "000007",
                crop_face=True,
                crop_scale=1.0,
            )
            names = sorted(path.name for path in output.rglob("*.png"))
        self.assertEqual(names, ["000007_f0.png", "000007_f1.png"])

    def test_crop_scale_must_be_positive(self):
        with self.assertRaises(ValueError):
            options_from_args(build_parser().parse_args(
                ["-i", "a.mp4", "-o", "out", "--ref", "a=r.png", "--crop-scale", "0"]
            ))


class CropRatioTest(unittest.TestCase):
    def test_ratio_text_is_parsed(self):
        options = options_from_args(build_parser().parse_args(
            ["-i", "a.mp4", "-o", "out", "--ref", "a=r.png", "--crop-ratio", "4:5"]
        ))
        self.assertAlmostEqual(options.crop_ratio, 0.8)

    def test_bad_ratio_is_rejected(self):
        with self.assertRaises(ValueError):
            options_from_args(build_parser().parse_args(
                ["-i", "a.mp4", "-o", "out", "--ref", "a=r.png", "--crop-ratio", "0"]
            ))
