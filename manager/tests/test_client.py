"""Tests for the local client."""

from __future__ import annotations

import tempfile
import threading
import unittest
from pathlib import Path

from manager import client


class ClientTests(unittest.TestCase):
    def test_tunnel_argv(self):
        self.assertEqual(
            client.tunnel_argv("box", 5054),
            ["ssh", "-N", "-L", "5054:127.0.0.1:5054", "box"],
        )

    def test_push_argv(self):
        argv = client.push_argv(Path("C:/IML/a.png"), "/data/IML", "_imports/a.png", "box")
        self.assertEqual(argv[-1], "box:/data/IML/_imports/a.png")
        self.assertIn("--partial", argv)

    def test_config_defaults(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = client.load_client_config(Path(tmp) / "missing.toml")
        self.assertEqual(config, {"host": "localhost", "port": 5054, "local_root": None})

    def test_no_config_path_uses_defaults(self):
        self.assertEqual(client.load_client_config(), {"host": "localhost", "port": 5054, "local_root": None})

    def test_config_file_overrides_the_defaults(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "client.toml"
            path.write_text('host = "box"\nport = 6000\n')
            config = client.load_client_config(path)
        self.assertEqual(config, {"host": "box", "port": 6000, "local_root": None})

    def test_watch_starts_tunnel_and_agent(self):
        tunnel_started = threading.Event()
        agent_started = threading.Event()

        def runner(argv, check=True):
            tunnel_started.set()

        class FakeAgent:
            def run_forever(self, poll_s=2.0):
                agent_started.set()

        threads = client.watch(
            "box",
            5054,
            "C:/datasets",
            runner=runner,
            agent_factory=lambda host, port, local_root: FakeAgent(),
            out=lambda text: None,
        )
        for thread in threads:
            thread.join(timeout=2)
        self.assertTrue(tunnel_started.is_set())
        self.assertTrue(agent_started.is_set())

    def test_watch_needs_a_local_root(self):
        with self.assertRaises(ValueError):
            client.watch("box", 5054)

    def test_push_rejects_traversal(self):
        with self.assertRaises(Exception):
            client.push_argv(Path("C:/IML/a.png"), "/data/IML", "../../a.png", "box")
