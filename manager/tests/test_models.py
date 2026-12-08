"""The model cache, its key names, and what stays loaded."""

from __future__ import annotations

import unittest
from unittest import mock

from manager import models
from manager.job import Job, Kind, State
from manager.tests.fakes import ManagerTestCase


class FakeModule:
    def __init__(self):
        self.moves = []

    def to(self, device):
        self.moves.append(device)
        return self


class CacheNameTest(unittest.TestCase):
    def test_parse_accepts_names_separated_by_commas_and_spaces(self):
        self.assertEqual(
            models.parse_cache("te-q8, vae, base-q4-max, distill-q4-max"),
            ("te-q8", "vae", "base-q4-max", "distill-q4-max"),
        )

    def test_parse_accepts_a_list(self):
        self.assertEqual(models.parse_cache(["te-q8", "vae"]), ("te-q8", "vae"))

    def test_parse_accepts_an_empty_value(self):
        self.assertEqual(models.parse_cache(""), ())
        self.assertEqual(models.parse_cache(None), ())

    def test_parse_rejects_an_unknown_name(self):
        with self.assertRaises(ValueError):
            models.parse_cache("bogus")

    def test_parse_rejects_a_bad_text_quant(self):
        with self.assertRaises(ValueError):
            models.parse_cache("te-q9")

    def test_parse_rejects_a_bad_variant(self):
        with self.assertRaises(ValueError):
            models.parse_cache("large-q4")

    def test_parse_rejects_a_denoiser_without_a_quant(self):
        with self.assertRaises(ValueError):
            models.parse_cache("distill")


class ModelKeyTest(ManagerTestCase):
    def test_keys_of_a_te_job_name_the_quant(self):
        job = Job(id="a", kind=Kind.TE, spec={"text_quant": "q6"})
        self.assertEqual(models.keys_of(job), {"te-q6"})

    def test_keys_of_a_train_job_lists_both_encoders(self):
        job = Job(id="t", kind=Kind.TRAIN, spec={})
        self.assertEqual(models.keys_of(job), {"te-q8", "vae"})

    def test_keys_of_a_denoise_job_name_the_variant_and_quant(self):
        job = Job(
            id="d",
            kind=Kind.DENOISE,
            spec={"variant": "distill", "denoiser_quant": "q4-max", "loras": []},
        )
        self.assertEqual(models.keys_of(job), {"distill-q4-max"})

    def test_two_lora_mixes_share_one_base_key(self):
        base = {"variant": "distill", "denoiser_quant": "q4", "loras": [["a.safetensors", 0.8]]}
        other = {"variant": "distill", "denoiser_quant": "q4", "loras": [["a.safetensors", 1.0]]}
        self.assertEqual(models.denoise_key(base), models.denoise_key(other))


class EnsureTest(ManagerTestCase):
    def test_ensure_loads_once_and_keeps_loaded(self):
        manager, _ = self.make()
        loads = []
        manager.model_loader = lambda mgr, job, keys: loads.append(set(keys))
        job = Job(id="aaaa", kind=Kind.TE, spec={})
        models.ensure(manager, job)
        models.ensure(manager, job)
        self.assertEqual(loads, [{"te-q8"}])
        self.assertEqual(models.loaded(manager), {"te-q8"})

    def test_ensure_reloads_a_denoiser_when_the_lora_mix_changes(self):
        manager, _ = self.make()
        loads = []
        manager.model_loader = lambda mgr, job, keys: loads.append(set(keys))
        first = Job(
            id="aaaa",
            kind=Kind.DENOISE,
            spec={"variant": "distill", "denoiser_quant": "q4", "loras": [["a.safetensors", 0.8]]},
        )
        second = Job(
            id="bbbb",
            kind=Kind.DENOISE,
            spec={"variant": "distill", "denoiser_quant": "q4", "loras": [["a.safetensors", 1.0]]},
        )
        models.ensure(manager, first)
        models.ensure(manager, second)
        self.assertEqual(loads, [{"distill-q4"}, {"distill-q4"}])
        self.assertEqual(manager.denoiser_mix["distill-q4"], models.mix_of(second.spec))

    def test_ensure_keeps_the_same_mix(self):
        manager, _ = self.make()
        loads = []
        manager.model_loader = lambda mgr, job, keys: loads.append(set(keys))
        spec = {"variant": "distill", "denoiser_quant": "q4", "loras": [["a.safetensors", 0.8]]}
        models.ensure(manager, Job(id="a", kind=Kind.DENOISE, spec=spec))
        models.ensure(manager, Job(id="b", kind=Kind.DENOISE, spec=spec))
        self.assertEqual(loads, [{"distill-q4"}])

    def test_ensure_offloads_a_cached_family_before_loading_another(self):
        manager, _ = self.make(cache=["te-q8", "vae"])
        manager.loaded_models = {"te-q8"}
        manager.model_devices["te-q8"] = "cuda"
        manager.model_loader = lambda mgr, job, keys: None
        models.ensure(manager, Job(id="d", kind=Kind.VAE_DECODE, spec={}))
        self.assertEqual(manager.model_devices["te-q8"], "cpu")
        self.assertIn("vae", models.loaded(manager))

    def test_ensure_releases_an_uncached_family_before_loading_another(self):
        manager, _ = self.make()
        manager.loaded_models = {"te-q8"}
        manager.model_loader = lambda mgr, job, keys: None
        models.ensure(manager, Job(id="d", kind=Kind.VAE_DECODE, spec={}))
        self.assertNotIn("te-q8", models.loaded(manager))

    def test_ensure_places_the_model_on_the_device(self):
        manager, _ = self.make()
        manager.model_loader = lambda mgr, job, keys: None
        job = Job(id="d", kind=Kind.DENOISE, spec={"variant": "distill", "denoiser_quant": "q4"})
        models.ensure(manager, job)
        self.assertEqual(manager.model_devices["distill-q4"], "cuda")

    def test_ensure_reloads_a_denoiser_when_the_stream_mode_changes(self):
        manager, _ = self.make()
        loads = []
        manager.model_loader = lambda mgr, job, keys: loads.append(set(keys))
        base = {"variant": "distill", "denoiser_quant": "q4", "loras": []}
        first = Job(id="a", kind=Kind.DENOISE, spec={**base, "stream_denoiser": False})
        second = Job(id="b", kind=Kind.DENOISE, spec={**base, "stream_denoiser": True})
        models.ensure(manager, first)
        models.ensure(manager, second)
        self.assertEqual(loads, [{"distill-q4"}, {"distill-q4"}])
        self.assertTrue(manager.denoiser_streamed["distill-q4"])

    def test_place_moves_the_unstreamed_parts_of_a_streamed_denoiser(self):
        manager, _ = self.make()
        manager.loaded_models = {"distill-q4"}
        manager.denoiser_streamed["distill-q4"] = True
        module = FakeModule()
        manager.denoisers["distill-q4"] = module
        with mock.patch.object(models, "_stream_to") as stream_to:
            models.place(manager, {"distill-q4"})
        stream_to.assert_called_once_with(module, "cuda")
        self.assertEqual(module.moves, [])
        self.assertEqual(manager.model_devices["distill-q4"], "stream")

    def test_offload_leaves_a_streamed_denoiser_alone(self):
        manager, _ = self.make()
        manager.loaded_models = {"distill-q4"}
        manager.denoiser_streamed["distill-q4"] = True
        manager.model_devices["distill-q4"] = "stream"
        module = FakeModule()
        manager.denoisers["distill-q4"] = module
        with mock.patch.object(models, "_stream_to") as stream_to:
            models.offload(manager, {"distill-q4"})
        stream_to.assert_called_once_with(module, "cpu")
        self.assertEqual(module.moves, [])
        self.assertEqual(manager.model_devices["distill-q4"], "stream")


class RetainTest(ManagerTestCase):
    def test_retain_drops_an_uncached_model_that_is_not_hot(self):
        manager, _ = self.make()
        manager.loaded_models = {"te-q8"}
        models.retain_after(manager, Job(id="old", kind=Kind.TE, spec={}), set())
        self.assertEqual(models.loaded(manager), set())

    def test_retain_offloads_a_cached_model_that_is_not_hot(self):
        manager, _ = self.make(cache=["te-q8"])
        manager.loaded_models = {"te-q8"}
        models.retain_after(manager, Job(id="old", kind=Kind.TE, spec={}), set())
        self.assertEqual(models.loaded(manager), {"te-q8"})
        self.assertEqual(manager.model_devices["te-q8"], "cpu")

    def test_retain_leaves_a_hot_model_on_the_device(self):
        manager, _ = self.make()
        manager.loaded_models = {"te-q8"}
        manager.model_devices["te-q8"] = "cuda"
        models.retain_after(manager, Job(id="old", kind=Kind.TE, spec={}), {"te-q8"})
        self.assertEqual(models.loaded(manager), {"te-q8"})
        self.assertEqual(manager.model_devices["te-q8"], "cuda")

    def test_retain_keeps_a_hot_denoiser(self):
        manager, _ = self.make()
        spec = {"variant": "distill", "denoiser_quant": "q4", "loras": [["a.safetensors", 0.8]]}
        manager.loaded_models = {"distill-q4"}
        manager.model_devices["distill-q4"] = "cuda"
        models.retain_after(manager, Job(id="old", kind=Kind.DENOISE, spec=spec), {"distill-q4"})
        self.assertEqual(models.loaded(manager), {"distill-q4"})
        self.assertEqual(manager.model_devices["distill-q4"], "cuda")

    def test_retain_drops_a_denoiser_that_is_not_hot(self):
        manager, _ = self.make()
        spec = {"variant": "distill", "denoiser_quant": "q4", "loras": [["a.safetensors", 0.8]]}
        manager.loaded_models = {"distill-q4"}
        models.retain_after(manager, Job(id="old", kind=Kind.DENOISE, spec=spec), set())
        self.assertEqual(models.loaded(manager), set())

    def test_retain_does_not_drop_a_model_a_running_job_uses(self):
        manager, _ = self.make()
        manager.loaded_models = {"te-q8"}
        manager.jobs = [Job(id="live", kind=Kind.TE, spec={}, state=State.RUNNING)]
        models.retain_after(manager, Job(id="old", kind=Kind.TE, spec={}), set())
        self.assertEqual(models.loaded(manager), {"te-q8"})


class TrimTest(ManagerTestCase):
    def test_trim_drops_a_key_that_left_the_cache(self):
        manager, _ = self.make()
        manager.loaded_models = {"te-q8"}
        models.trim(manager)
        self.assertEqual(models.loaded(manager), set())

    def test_trim_keeps_a_cached_key(self):
        manager, _ = self.make(cache=["te-q8"])
        manager.loaded_models = {"te-q8"}
        models.trim(manager)
        self.assertEqual(models.loaded(manager), {"te-q8"})

    def test_trim_keeps_a_key_a_running_job_uses(self):
        manager, _ = self.make()
        manager.loaded_models = {"te-q8"}
        manager.jobs = [Job(id="live", kind=Kind.TE, spec={}, state=State.RUNNING)]
        models.trim(manager)
        self.assertEqual(models.loaded(manager), {"te-q8"})


class DescribeTest(ManagerTestCase):
    def test_describe_reports_the_key_device_bytes_and_mix(self):
        manager, _ = self.make()
        manager.loaded_models = {"distill-q4"}
        manager.model_devices["distill-q4"] = "cpu"
        manager.denoiser_mix["distill-q4"] = models.mix_of(
            {"variant": "distill", "denoiser_quant": "q4", "loras": [["a", 0.8]]}
        )
        row = models.describe(manager)[0]
        self.assertEqual(row["key"], "distill-q4")
        self.assertEqual(row["device"], "cpu")
        self.assertEqual(row["bytes"], 0)
        self.assertEqual(row["mix"][0], "distill")


if __name__ == "__main__":
    unittest.main()
