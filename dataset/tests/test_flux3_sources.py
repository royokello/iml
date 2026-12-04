import ast
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import flux3.train.sources as sources


class Flux3SourcesTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _call(self, recorded, **overrides):
        def _record(*args, **kwargs):
            recorded["_args"] = args
            recorded.update(kwargs)
            return "DATASET"

        with mock.patch.object(sources, "build_flux3_text_encoder", return_value="TEXT") as build_text, \
                mock.patch.object(sources, "build_flux3_image_encoder", return_value="IMAGE") as build_image, \
                mock.patch.object(sources, "create_dataset", side_effect=_record):
            params = dict(
                model_root=self.root,
                text_quant=None,
                sources_dirpath=self.root,
                trigger="a photo",
                target_resolution=512,
                reference_resolution=512,
            )
            params.update(overrides)
            result = sources.create_flux3_dataset(**params)
        return result, build_text, build_image

    def test_wires_cache_tag_and_storage_location(self) -> None:
        recorded: dict = {}
        result, _build_text, _build_image = self._call(recorded, cache_images=True, cache_location="storage")

        self.assertEqual(result, "DATASET")
        self.assertEqual(recorded["cache_tag"], "flux3")
        self.assertEqual(recorded["cache_location"], "storage")
        self.assertEqual(recorded["_args"][4], "TEXT")
        self.assertEqual(recorded["_args"][5], "IMAGE")
        self.assertEqual(recorded["target_script"], None)

    def test_image_encoder_uses_gpu_only_when_image_caching_is_on(self) -> None:
        recorded: dict = {}
        _result, _build_text, build_image = self._call(recorded, cache_images=True)
        self.assertTrue(build_image.call_args.kwargs["use_gpu"])

        _result, _build_text, build_image = self._call({}, cache_images=False)
        self.assertFalse(build_image.call_args.kwargs["use_gpu"])

    def test_text_encoder_gets_the_text_quant_and_max_length(self) -> None:
        recorded: dict = {}
        _result, build_text, _build_image = self._call(recorded, text_quant="q8-mini", max_length=256)
        args = build_text.call_args
        self.assertEqual(args.args[0], self.root)
        self.assertEqual(args.args[1], "q8-mini")
        self.assertEqual(args.args[2], 256)

    def test_module_parses(self) -> None:
        ast.parse(Path(sources.__file__).read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
