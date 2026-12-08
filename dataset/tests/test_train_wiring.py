import unittest
from pathlib import Path
from unittest import mock

from flux3.train import main as train_main


BASE_ARGV = ["flux3.train.main", "--root", "data/models", "--project", "data/project", "--trigger", "a photo"]


class ParseArgsTest(unittest.TestCase):
    def test_dataset_flags_are_parsed(self) -> None:
        argv = [
            *BASE_ARGV,
            "--sources-dir", "data/sources",
            "--target-script", "crop",
            "--ref-script", "default",
            "--cache-location", "storage",
        ]
        with mock.patch("sys.argv", argv):
            args = train_main.parse_args()

        self.assertEqual(args.sources_dir, Path("data/sources"))
        self.assertEqual(args.target_script, "crop")
        self.assertEqual(args.ref_script, "default")
        self.assertEqual(args.cache_location, "storage")

    def test_sources_dir_defaults_to_none(self) -> None:
        with mock.patch("sys.argv", BASE_ARGV):
            args = train_main.parse_args()
        self.assertIsNone(args.sources_dir)
        self.assertIsNone(args.target_script)
        self.assertIsNone(args.ref_script)
        self.assertEqual(args.cache_location, "memory")

    def test_cache_location_rejects_unknown_values(self) -> None:
        argv = [*BASE_ARGV, "--cache-location", "disk"]
        with mock.patch("sys.argv", argv), self.assertRaises(SystemExit):
            train_main.parse_args()


if __name__ == "__main__":
    unittest.main()
