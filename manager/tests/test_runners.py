"""Tests for the train runner and the stage dispatch."""

from __future__ import annotations

import unittest
from unittest import mock

from manager import encoding, runners
from manager.job import Job, Kind
from manager.specs import parse_spec
from manager.tests.fakes import ManagerTestCase


class RunnerTests(ManagerTestCase):
    def test_train_passes_encoders_and_generator(self):
        manager, _ = self.make()
        calls = {}
        marker = object()

        def train(**kwargs):
            calls.update(kwargs)

        spec = parse_spec("train", {"project": "data/proj", "trigger": "tok"})
        runners.run_train(spec, manager, generator=marker, train=train)
        self.assertIs(calls["generator"], marker)
        self.assertEqual(calls["project_dir"], self.root / "data" / "proj")
        self.assertEqual(calls["model_root"], self.root / "flux3" / "model")
        self.assertEqual(calls["text_encoder_service"].func, encoding.text_encoder_service)
        self.assertEqual(calls["vae_encoder_service"].func, encoding.vae_encoder_service)

    def test_run_dispatches_a_stage(self):
        manager, _ = self.make()
        seen = []
        job = Job(id="j1", kind=Kind.TE, spec={"output": "text.safetensors"})
        with mock.patch("manager.stages.run", lambda item, mgr, progress=None: seen.append(item.id)):
            runners.run(job, manager)
        self.assertEqual(seen, ["j1"])

    def test_run_dispatches_train(self):
        manager, _ = self.make()
        job = Job(
            id="t1",
            kind=Kind.TRAIN,
            spec=parse_spec("train", {"project": "data/proj", "trigger": "tok"}),
        )
        seen = []
        with mock.patch("manager.runners.run_train", lambda spec, mgr, **k: seen.append(spec["project"])):
            runners.run(job, manager)
        self.assertEqual(seen, ["data/proj"])


if __name__ == "__main__":
    unittest.main()
