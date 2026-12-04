import hashlib
import tempfile
import unittest
import zipfile
from pathlib import Path

import torch
from PIL import Image
from safetensors import safe_open

from dataset.core import create_dataset

TARGET_RES = 32
REF_RES = 32


def _make_image(path: Path, size=(64, 48), color="red") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color).save(path)


class FakeTextEncoder:
    def __init__(self) -> None:
        self.prompts: list[str] = []
        self.freed = False

    def encode(self, prompt):
        self.prompts.append(prompt)
        return torch.full((3, 8), float(len(prompt))), torch.zeros(3, 4)

    def ids(self, length):
        return torch.zeros(length, 4)

    def free(self) -> None:
        self.freed = True


class FakeImageEncoder:
    def __init__(self, patch: int = 16) -> None:
        self.patch = patch
        self.calls: list[tuple[tuple[int, int], int, int]] = []

    def encode(self, image, short_side, role):
        self.calls.append((image.size, short_side, role))
        width, height = image.size
        scale = short_side / min(width, height)
        out_w = max(self.patch, round(width * scale / self.patch) * self.patch)
        out_h = max(self.patch, round(height * scale / self.patch) * self.patch)
        h, w = out_h // self.patch, out_w // self.patch
        return torch.zeros(h * w, 8), torch.zeros(h * w, 2), h, w

    def ids(self, height, width, role):
        return torch.zeros(height * width, 2)

    def free(self) -> None:
        pass


def _write_script(path: Path, body: str) -> Path:
    path.write_text("from PIL import Image\n\n" + body)
    return path


class CoreDatasetTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.text_encoder = FakeTextEncoder()
        self.image_encoder = FakeImageEncoder()

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _dataset(self, **overrides):
        params = dict(
            sources_dirpath=self.root,
            trigger_str="a photo",
            target_resolution=TARGET_RES,
            reference_resolution=REF_RES,
            text_encoder=self.text_encoder,
            image_encoder=self.image_encoder,
            cache_tag="flux3",
            seed=7,
        )
        params.update(overrides)
        return create_dataset(**params)

    def test_len_counts_files_and_zip_members(self) -> None:
        _make_image(self.root / "a.png")
        _make_image(self.root / "b.png")
        _make_image(self.root / "c.png")
        dataset = self._dataset()
        self.assertEqual(len(dataset), 3)

        with zipfile.ZipFile(self.root / "album.zip", "w") as archive:
            _make_image(self.root / "build" / "x.png")
            archive.write(self.root / "build" / "x.png", "x.png")
            _make_image(self.root / "build" / "y.png")
            archive.write(self.root / "build" / "y.png", "y.png")

        dataset = self._dataset()
        self.assertEqual(len(dataset), 5)

    def test_name_order_iteration(self) -> None:
        _make_image(self.root / "img_b.png")
        _make_image(self.root / "img_a.png")
        names = [sample.name for sample in self._dataset().iter_epoch(0)]
        self.assertEqual(names, ["img_a", "img_b"])

    def test_shuffle_order_is_seeded_and_differs(self) -> None:
        for index in range(6):
            _make_image(self.root / f"img_{index}.png")
        first = self._dataset(shuffle=True)
        second = self._dataset(shuffle=True)
        self.assertEqual(first.epoch_order(0), second.epoch_order(0))
        self.assertNotEqual(first.epoch_order(0), list(range(len(first))))

    def test_prompt_is_trigger_without_caption(self) -> None:
        _make_image(self.root / "img_a.png")
        sample = next(iter(self._dataset().iter_epoch(0)))
        self.assertEqual(float(sample.prompt[0][0, 0]), float(len("a photo")))

    def test_prompt_is_caption_when_present(self) -> None:
        _make_image(self.root / "img_a.png")
        (self.root / "img_a.txt").write_text("a red fox")
        sample = next(iter(self._dataset().iter_epoch(0)))
        self.assertEqual(float(sample.prompt[0][0, 0]), float(len("a red fox")))
        self.assertIn("a red fox", self.text_encoder.prompts)

    def test_empty_caption_falls_back_to_trigger(self) -> None:
        _make_image(self.root / "img_a.png")
        (self.root / "img_a.txt").write_text("   \n")
        sample = next(iter(self._dataset().iter_epoch(0)))
        self.assertEqual(float(sample.prompt[0][0, 0]), float(len("a photo")))

    def test_ratio_is_derived_target_ratio(self) -> None:
        _make_image(self.root / "img_a.png", size=(64, 48))
        sample = next(iter(self._dataset().iter_epoch(0)))
        self.assertAlmostEqual(sample.ratio, 64 / 48)

    def test_target_none_drops_source(self) -> None:
        _make_image(self.root / "keep.png")
        _make_image(self.root / "drop.png")
        script = _write_script(
            self.root / "targets.py",
            "def create_target(source, image):\n"
            "    return None if source.name == 'drop' else image\n\n"
            "def create_refs(source, image):\n"
            "    return []\n",
        )
        names = [sample.name for sample in self._dataset(target_script=script).iter_epoch(0)]
        self.assertEqual(names, ["keep"])

    def test_target_below_floor_drops_unless_upscale(self) -> None:
        _make_image(self.root / "small.png", size=(16, 16))
        self.assertEqual(len(self._dataset(target_resolution=64, target_upscale=False)), 0)
        self.assertEqual(len(self._dataset(target_resolution=64, target_upscale=True)), 1)
        script = _write_script(
            self.root / "identity.py",
            "def create_target(source, image):\n"
            "    return image\n\n"
            "def create_refs(source, image):\n"
            "    return []\n",
        )
        self.assertEqual(
            [sample.name for sample in self._dataset(target_script=script, target_resolution=64, target_upscale=False).iter_epoch(0)],
            [],
        )

    def test_refs_from_script_are_encoded_with_negative_role(self) -> None:
        _make_image(self.root / "img_a.png")
        script = _write_script(
            self.root / "refs.py",
            "def create_target(source, image):\n"
            "    return image\n\n"
            "def create_refs(source, image):\n"
            "    return [image.resize((64, 64))]\n",
        )
        sample = next(iter(self._dataset(target_script=script).iter_epoch(0)))
        self.assertIsNotNone(sample.refs)
        self.assertIn((64, 64), [call[0] for call in self.image_encoder.calls])
        self.assertIn(-1, [call[2] for call in self.image_encoder.calls])

    def test_empty_refs_mean_no_conditioning(self) -> None:
        _make_image(self.root / "img_a.png")
        script = _write_script(
            self.root / "no_refs.py",
            "def create_target(source, image):\n"
            "    return image\n\n"
            "def create_refs(source, image):\n"
            "    return []\n",
        )
        sample = next(iter(self._dataset(target_script=script).iter_epoch(0)))
        self.assertIsNone(sample.refs)

    def test_refs_below_floor_drop_source(self) -> None:
        _make_image(self.root / "img_a.png")
        _make_image(self.root / "img_a" / "tiny.png", size=(16, 16))
        dataset = self._dataset(reference_resolution=64)
        self.assertEqual(len(dataset), 0)

    def test_start_position_skips_that_many(self) -> None:
        for index in range(5):
            _make_image(self.root / f"img_{index}.png")
        dataset = self._dataset()
        self.assertEqual([sample.name for sample in dataset.iter_epoch(0, 2)], ["img_2", "img_3", "img_4"])

    def test_wrong_refs_shape_names_the_source(self) -> None:
        _make_image(self.root / "img_a.png")
        script = _write_script(
            self.root / "bad_refs.py",
            "def create_target(source, image):\n"
            "    return image\n\n"
            "def create_refs(source, image):\n"
            "    return 42\n",
        )
        with self.assertRaises(ValueError) as raised:
            list(self._dataset(target_script=script).iter_epoch(0))
        self.assertIn("img_a", str(raised.exception))

    def test_corrupt_image_is_dropped_and_pass_continues(self) -> None:
        _make_image(self.root / "good.png")
        (self.root / "broken.png").write_bytes(b"not an image")
        names = [sample.name for sample in self._dataset().iter_epoch(0)]
        self.assertEqual(names, ["good"])

    def test_text_encoder_is_freed_after_startup(self) -> None:
        _make_image(self.root / "img_a.png")
        self._dataset()
        self.assertTrue(self.text_encoder.freed)


class CacheTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.text_encoder = FakeTextEncoder()
        self.image_encoder = FakeImageEncoder()

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _dataset(self, **overrides):
        params = dict(
            sources_dirpath=self.root,
            trigger_str="a photo",
            target_resolution=TARGET_RES,
            reference_resolution=REF_RES,
            text_encoder=self.text_encoder,
            image_encoder=self.image_encoder,
            cache_tag="flux3",
            seed=7,
        )
        params.update(overrides)
        return create_dataset(**params)

    def test_memory_cache_avoids_reencoding_and_writes_no_files(self) -> None:
        _make_image(self.root / "img_a.png")
        dataset = self._dataset(cache_images=True, cache_location="memory")
        list(dataset.iter_epoch(0))
        self.assertEqual(len(self.image_encoder.calls), 1)
        list(dataset.iter_epoch(1))
        self.assertEqual(len(self.image_encoder.calls), 1)
        self.assertEqual(list(self.root.glob("*.safetensors")), [])

    def test_storage_cache_is_read_by_a_new_instance(self) -> None:
        _make_image(self.root / "img_a.png")
        list(self._dataset(cache_images=True, cache_location="storage").iter_epoch(0))
        self.assertTrue((self.root / "img_a.flux3.32.safetensors").is_file())
        self.image_encoder.calls.clear()
        list(self._dataset(cache_images=True, cache_location="storage").iter_epoch(0))
        self.assertEqual(self.image_encoder.calls, [])

    def test_existing_cache_is_read_when_writes_are_off(self) -> None:
        _make_image(self.root / "a.png")
        _make_image(self.root / "b.png")
        list(self._dataset(cache_images=True, cache_location="storage").iter_epoch(0))
        (self.root / "b.flux3.32.safetensors").unlink()
        self.image_encoder.calls.clear()
        list(self._dataset(cache_images=False, cache_location="storage").iter_epoch(0))
        self.assertEqual(len(self.image_encoder.calls), 1)
        self.assertFalse((self.root / "b.flux3.32.safetensors").exists())

    def test_cache_hit_does_not_open_the_source(self) -> None:
        source = self.root / "img_a.png"
        _make_image(source)
        dataset = self._dataset(cache_images=True, cache_location="storage")
        list(dataset.iter_epoch(0))
        source.unlink()
        self.assertEqual([sample.name for sample in dataset.iter_epoch(0)], ["img_a"])

    def test_no_tag_disables_every_cache(self) -> None:
        _make_image(self.root / "img_a.png")
        dataset = self._dataset(cache_tag=None, cache_images=True, cache_text=True)
        list(dataset.iter_epoch(0))
        list(dataset.iter_epoch(0))
        self.assertEqual(len(self.image_encoder.calls), 2)
        self.assertEqual(list(self.root.glob("*.safetensors")), [])
        self.assertFalse((self.root / ".trigger.flux3.text.safetensors").exists())

    def test_zip_member_cache_goes_beside_the_zip(self) -> None:
        with zipfile.ZipFile(self.root / "album.zip", "w") as archive:
            _make_image(self.root / "build" / "x.png")
            archive.write(self.root / "build" / "x.png", "photos/x.png")
        list(self._dataset(cache_images=True, cache_location="storage").iter_epoch(0))
        digest = hashlib.sha1(b"photos/x.png").hexdigest()[:8]
        cache_path = self.root / "album.cache" / f"photos__x_{digest}.flux3.32.safetensors"
        self.assertTrue(cache_path.is_file())
        self.image_encoder.calls.clear()
        list(self._dataset(cache_images=True, cache_location="storage").iter_epoch(0))
        self.assertEqual(self.image_encoder.calls, [])

    def test_text_cache_metadata_and_trigger_miss(self) -> None:
        _make_image(self.root / "img_a.png")
        (self.root / "img_a.txt").write_text("a red fox")

        list(self._dataset(cache_text=True, cache_location="storage").iter_epoch(0))
        trigger_cache = self.root / ".trigger.flux3.text.safetensors"
        caption_cache = self.root / "img_a.flux3.text.safetensors"
        self.assertTrue(trigger_cache.is_file())
        self.assertTrue(caption_cache.is_file())
        with safe_open(str(caption_cache), framework="pt") as handle:
            metadata = handle.metadata() or {}
        self.assertEqual(metadata["prompt"], "a red fox")
        self.assertEqual(metadata["max_length"], "512")

        self.text_encoder.prompts.clear()
        list(self._dataset(cache_text=True, cache_location="storage").iter_epoch(0))
        self.assertEqual(self.text_encoder.prompts, [])

        list(self._dataset(trigger_str="another", cache_text=True, cache_location="storage").iter_epoch(0))
        self.assertEqual(self.text_encoder.prompts, ["another"])

    def test_cache_text_false_writes_nothing(self) -> None:
        _make_image(self.root / "img_a.png")
        (self.root / "img_a.txt").write_text("a red fox")

        list(self._dataset(cache_text=False, cache_location="storage").iter_epoch(0))
        self.assertFalse((self.root / "img_a.flux3.text.safetensors").exists())
        self.assertFalse((self.root / ".trigger.flux3.text.safetensors").exists())

        self.text_encoder.prompts.clear()
        list(self._dataset(cache_text=False, cache_location="storage").iter_epoch(0))
        self.assertEqual(len(self.text_encoder.prompts), 2)

    def test_cache_text_false_keeps_captions_in_ram(self) -> None:
        _make_image(self.root / "img_a.png")
        (self.root / "img_a.txt").write_text("a red fox")
        dataset = self._dataset(cache_text=False)
        self.text_encoder.prompts.clear()
        list(dataset.iter_epoch(0))
        self.assertEqual(self.text_encoder.prompts, [])

    def test_custom_ref_script_survives_a_target_cache_hit(self) -> None:
        _make_image(self.root / "img_a.png")
        refs_script = _write_script(
            self.root / "refs.py",
            "def create_refs(source, image):\n"
            "    return [image.resize((64, 64))]\n",
        )
        list(self._dataset(ref_script=refs_script, cache_images=True, cache_location="storage").iter_epoch(0))
        sample = next(
            iter(self._dataset(ref_script=refs_script, cache_images=True, cache_location="storage").iter_epoch(0))
        )
        self.assertIsNotNone(sample.refs)

    def test_corrupt_zip_container_is_skipped(self) -> None:
        _make_image(self.root / "img_a.png")
        (self.root / "broken.zip").write_bytes(b"not a zip")
        self.assertEqual([sample.name for sample in self._dataset().iter_epoch(0)], ["img_a"])

    def test_bad_crc_member_is_dropped(self) -> None:
        _make_image(self.root / "build" / "one.png", size=(64, 64))
        zip_path = self.root / "album.zip"
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_STORED) as archive:
            archive.write(self.root / "build" / "one.png", "one.png")
        data = bytearray(zip_path.read_bytes())
        start = data.find(b"PNG")
        data[start + 20] ^= 0xFF
        zip_path.write_bytes(data)
        self.assertEqual([sample.name for sample in self._dataset().iter_epoch(0)], [])


if __name__ == "__main__":
    unittest.main()
