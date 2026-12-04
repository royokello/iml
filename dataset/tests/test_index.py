import hashlib
import tempfile
import unittest
import zipfile
from pathlib import Path

from PIL import Image

from dataset.index import (
    image_size,
    index_sources,
    load_scripts,
    open_source_image,
    read_caption,
    ref_cache_path,
    target_cache_path,
    text_cache_path,
    trigger_cache_path,
)
from dataset.scripts import default as default_scripts


def _make_image(path: Path, size=(64, 48), color="red") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color).save(path)


class IndexSourcesTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_lists_files_and_zip_members_in_name_order(self) -> None:
        _make_image(self.root / "img_b.png")
        _make_image(self.root / "img_a.jpg", size=(40, 30))
        (self.root / "notes.txt").write_text("not an image")
        (self.root / "sub").mkdir()
        with zipfile.ZipFile(self.root / "album.zip", "w") as archive:
            archive.writestr("photos/", "")
            _make_image(self.root / "build" / "tmp_c.png")
            archive.write(self.root / "build" / "tmp_c.png", "photos/img_c.png")
            _make_image(self.root / "build" / "tmp_d.png")
            archive.write(self.root / "build" / "tmp_d.png", "photos/img_d.png")

        sources = index_sources(self.root)

        self.assertEqual([source.name for source in sources], ["album/img_c", "album/img_d", "img_a", "img_b"])
        self.assertEqual([source.kind for source in sources], ["zip", "zip", "file", "file"])
        zip_source = sources[0]
        self.assertEqual(zip_source.path, self.root / "album.zip")
        self.assertEqual(zip_source.member, "photos/img_c.png")
        self.assertEqual(zip_source.ref, f"{self.root / 'album.zip'}:photos/img_c.png")
        self.assertEqual(sources[2].member, None)

    def test_image_size_reads_file_and_zip_member(self) -> None:
        _make_image(self.root / "img_a.png", size=(64, 48))
        with zipfile.ZipFile(self.root / "album.zip", "w") as archive:
            archive.write(self.root / "img_a.png", "nested/img_a.png")

        sources = index_sources(self.root)

        self.assertEqual(image_size(self.root / "img_a.png"), (64, 48))
        zip_source = next(source for source in sources if source.kind == "zip")
        self.assertEqual(image_size(zip_source), (64, 48))

    def test_open_source_image_is_rgb(self) -> None:
        _make_image(self.root / "img_a.png", size=(20, 10), color="blue")
        with zipfile.ZipFile(self.root / "album.zip", "w") as archive:
            archive.write(self.root / "img_a.png", "img_a.png")

        sources = index_sources(self.root)
        file_source = next(source for source in sources if source.kind == "file")
        zip_source = next(source for source in sources if source.kind == "zip")

        for source in (file_source, zip_source):
            image = open_source_image(source)
            self.assertEqual(image.mode, "RGB")
            self.assertEqual(image.size, (20, 10))

    def test_corrupt_zip_is_skipped(self) -> None:
        _make_image(self.root / "img_a.png")
        (self.root / "broken.zip").write_bytes(b"not a zip")
        self.assertEqual([source.name for source in index_sources(self.root)], ["img_a"])

    def test_read_caption_strips_and_handles_missing(self) -> None:
        _make_image(self.root / "img_a.png")
        _make_image(self.root / "img_b.png")
        (self.root / "img_a.txt").write_text("  a red fox \n")
        (self.root / "img_b.txt").write_text("   \n")
        with zipfile.ZipFile(self.root / "album.zip", "w") as archive:
            archive.write(self.root / "img_a.png", "img_a.png")

        by_name = {source.name: source for source in index_sources(self.root)}

        self.assertEqual(read_caption(by_name["img_a"]), "a red fox")
        self.assertIsNone(read_caption(by_name["img_b"]))
        self.assertIsNone(read_caption(next(source for source in by_name.values() if source.kind == "zip")))


class CachePathTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        _make_image(self.root / "img_a.png")
        with zipfile.ZipFile(self.root / "album.zip", "w") as archive:
            archive.write(self.root / "img_a.png", "photos/img_c.png")
        self.by_name = {source.name: source for source in index_sources(self.root)}

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_target_cache_path_for_file(self) -> None:
        self.assertEqual(
            target_cache_path(self.by_name["img_a"], "flux3", 512),
            self.root / "img_a.flux3.512.safetensors",
        )

    def test_target_cache_path_for_zip_member(self) -> None:
        digest = hashlib.sha1(b"photos/img_c.png").hexdigest()[:8]
        self.assertEqual(
            target_cache_path(self.by_name["album/img_c"], "flux3", 512),
            self.root / "album.cache" / f"photos__img_c_{digest}.flux3.512.safetensors",
        )

    def test_zip_cache_keys_stay_unique_for_colliding_names(self) -> None:
        _make_image(self.root / "build" / "one.png")
        _make_image(self.root / "build" / "two.png")
        with zipfile.ZipFile(self.root / "album.zip", "w") as archive:
            archive.write(self.root / "build" / "one.png", "a/b.png")
            archive.write(self.root / "build" / "two.png", "a__b.png")
        by_name = {source.name: source for source in index_sources(self.root)}
        self.assertNotEqual(
            target_cache_path(by_name["album/b"], "flux3", 512),
            target_cache_path(by_name["album/a__b"], "flux3", 512),
        )

    def test_ref_text_and_trigger_paths(self) -> None:
        ref_path = self.root / "img_a" / "one.png"
        self.assertEqual(
            ref_cache_path(ref_path, "flux3", 512),
            self.root / "img_a" / "one.flux3.512.safetensors",
        )
        self.assertEqual(
            text_cache_path(self.by_name["img_a"], "flux3"),
            self.root / "img_a.flux3.text.safetensors",
        )
        self.assertEqual(
            trigger_cache_path(self.root, "flux3"),
            self.root / ".trigger.flux3.text.safetensors",
        )


class LoadScriptsTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        _make_image(self.root / "img_a.png")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_defaults_load_the_packaged_script(self) -> None:
        create_target, create_refs = load_scripts(None, None)

        self.assertIs(create_target, default_scripts.create_target)
        self.assertIs(create_refs, default_scripts.create_refs)

    def test_bare_name_resolves_against_the_scripts_folder(self) -> None:
        create_target, create_refs = load_scripts("default", None)

        self.assertIs(create_target, default_scripts.create_target)
        self.assertIs(create_refs, default_scripts.create_refs)

    def test_target_script_without_create_refs_fails_with_both_fixes(self) -> None:
        script_path = self.root / "target_only.py"
        script_path.write_text("def create_target(source, image):\n    return image\n")

        with self.assertRaises(ValueError) as raised:
            load_scripts(script_path, None)

        message = str(raised.exception)
        self.assertIn("create_refs", message)
        self.assertIn("--ref-script", message)

    def test_separate_ref_script(self) -> None:
        target_path = self.root / "custom.py"
        target_path.write_text("def create_target(source, image):\n    return image\n")
        ref_path = self.root / "custom_refs.py"
        ref_path.write_text("def create_refs(source, image):\n    return []\n")

        create_target, create_refs = load_scripts(target_path, ref_path)
        image = Image.new("RGB", (8, 8))
        source = index_sources(self.root)[0]

        self.assertIs(create_target(source, image), image)
        self.assertEqual(create_refs(source, image), [])
        self.assertIsNot(create_target, default_scripts.create_target)
        self.assertIsNot(create_refs, default_scripts.create_refs)

    def test_custom_ref_script_makes_the_pair_non_default(self) -> None:
        _make_image(self.root / "img_a.png")
        ref_path = self.root / "custom_refs.py"
        ref_path.write_text("def create_refs(source, image):\n    return []\n")

        create_target, create_refs = load_scripts(None, ref_path)

        self.assertIs(create_target, default_scripts.create_target)
        self.assertIsNot(create_refs, default_scripts.create_refs)

    def test_default_refs_return_folder_files(self) -> None:
        _make_image(self.root / "img_a" / "one.png")
        _make_image(self.root / "img_a" / "two.jpg")
        _make_image(self.root / "img_b.png")
        by_name = {source.name: source for source in index_sources(self.root)}
        image = Image.new("RGB", (8, 8))

        refs = default_scripts.create_refs(by_name["img_a"], image)
        self.assertEqual(
            refs,
            [self.root / "img_a" / "one.png", self.root / "img_a" / "two.jpg"],
        )
        self.assertEqual(default_scripts.create_refs(by_name["img_b"], image), [])
        self.assertIs(default_scripts.create_target(by_name["img_a"], image), image)


if __name__ == "__main__":
    unittest.main()
