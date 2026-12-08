"""Tests for the command line entry point."""

from __future__ import annotations

import contextlib
import io
import tempfile
import unittest
from pathlib import Path

from manager import main as cli, roots, store
from manager.job import Job, Kind, State
from manager.config import CONFIG_DEFAULTS, load_config, save_config
from manager.tests.fakes import FakeDevice


class MainTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.home = Path(self._tmp.name)
        self.config = self.home / "settings.json"
        self.root = self.home / "root"

    def serve(self, **kwargs):
        return cli.serve(
            device_factory=lambda: FakeDevice(),
            run_server=kwargs.pop("run_server", lambda manager: None),
            **kwargs,
        )

    def test_serve_without_roots_returns_2(self):
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(self.serve(), 2)

    def test_serve_takes_the_root_from_the_flag(self):
        seen = {}

        def run_server(manager):
            seen["server"] = roots.server_root(manager)
            seen["started"] = manager.started

        code = self.serve(root=self.root, run_server=run_server)
        self.assertEqual(code, 0)
        self.assertEqual(seen["server"], self.root.resolve())
        self.assertTrue(seen["started"])

    def test_serve_reads_the_given_config(self):
        config = dict(CONFIG_DEFAULTS)
        config["server_root"] = str(self.root)
        save_config(config, self.config)
        self.assertEqual(self.serve(config_path=self.config), 0)
        self.assertEqual(load_config(self.config)["server_root"], str(self.root))

    def test_serve_limit_flags_override_the_config(self):
        seen = {}

        def run_server(manager):
            seen.update(manager.config)

        code = self.serve(
            root=self.root,
            max_active_jobs=3,
            max_training_jobs=2,
            max_te_jobs=2,
            max_vae_jobs=3,
            max_denoise_jobs=1,
            run_server=run_server,
        )
        self.assertEqual(code, 0)
        self.assertEqual(seen["max_active_jobs"], 3)
        self.assertEqual(seen["max_training_jobs"], 2)
        self.assertEqual(seen["max_te_jobs"], 2)
        self.assertEqual(seen["max_vae_jobs"], 3)
        self.assertEqual(seen["max_denoise_jobs"], 1)

    def test_serve_cache_flag_overrides_the_config(self):
        seen = {}

        def run_server(manager):
            seen["cache"] = manager.config["cache"]

        code = self.serve(root=self.root, cache="te-q8, vae", run_server=run_server)
        self.assertEqual(code, 0)
        self.assertEqual(seen["cache"], ["te-q8", "vae"])

    def test_serve_rejects_a_bad_cache_name(self):
        with contextlib.redirect_stderr(io.StringIO()):
            code = self.serve(root=self.root, cache="bogus")
        self.assertEqual(code, 2)

    def test_serve_rejects_a_zero_active_limit(self):
        with contextlib.redirect_stderr(io.StringIO()):
            code = self.serve(root=self.root, max_active_jobs=0)
        self.assertEqual(code, 2)

    def test_serve_max_temp_builds_a_governor(self):
        seen = {}

        def run_server(manager):
            seen["max_temp"] = manager.config["max_temp"]
            seen["governor"] = manager.governor

        code = self.serve(root=self.root, max_temp=80, run_server=run_server)
        self.assertEqual(code, 0)
        self.assertEqual(seen["max_temp"], 80)
        self.assertEqual(seen["governor"].limit_c, 80)

    def test_serve_leaves_the_guard_off_by_default(self):
        seen = {}

        def run_server(manager):
            seen["governor"] = manager.governor

        code = self.serve(root=self.root, run_server=run_server)
        self.assertEqual(code, 0)
        self.assertIsNone(seen["governor"])

    def test_serve_rejects_a_negative_max_temp(self):
        with contextlib.redirect_stderr(io.StringIO()):
            code = self.serve(root=self.root, max_temp=-1)
        self.assertEqual(code, 2)

    def test_serve_rejects_a_zero_temp_poll(self):
        with contextlib.redirect_stderr(io.StringIO()):
            code = self.serve(root=self.root, temp_poll=0)
        self.assertEqual(code, 2)

    def test_recover_requeues_a_running_stage_in_memory(self):
        manager = __import__("manager.manager", fromlist=["Manager"]).Manager(
            dict(CONFIG_DEFAULTS), FakeDevice(), config_path=self.config
        )
        roots.setup(manager, self.root)
        store.write(manager, Job(id="aaaa", kind=Kind.TE, spec={}, state=State.RUNNING))
        cli._recover(manager)
        self.assertIs(manager.jobs[0].state, State.QUEUED)

    def test_recover_resets_a_stale_turn(self):
        manager = __import__("manager.manager", fromlist=["Manager"]).Manager(
            dict(CONFIG_DEFAULTS), FakeDevice(), config_path=self.config
        )
        roots.setup(manager, self.root)
        store.write(
            manager,
            Job(id="aaaa", kind=Kind.TE, spec={}, state=State.QUEUED, turn=-1),
        )
        cli._recover(manager)
        self.assertEqual(manager.jobs[0].turn, 0)

    def test_watch_needs_a_local_root(self):
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(cli.main(["watch", "--host", "box"]), 2)

    def test_missing_subcommand_returns_2(self):
        self.assertEqual(cli.main([]), 2)
