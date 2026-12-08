"""Tests for the local sync agent."""

from __future__ import annotations

import hashlib
import tempfile
import unittest
from pathlib import Path

from manager.agent import Agent
from manager.paths import PathError


class FakeResponse:
    def __init__(self, data):
        self._data = data

    def json(self):
        return self._data


class FakeHttp:
    def __init__(self, requests):
        self.requests = requests
        self.posts = []

    def get(self, url):
        if url.endswith("/api/artifacts/requests"):
            return FakeResponse(self.requests)
        raise AssertionError(url)

    def post(self, url, json=None):
        self.posts.append((url, json))
        return FakeResponse({})


class AgentTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)

    def test_rsync_argv_shape(self):
        agent = Agent("http://api", FakeHttp([]), self.root)
        (self.root / "data").mkdir()
        (self.root / "data" / "a.png").write_bytes(b"x")
        argv = agent.rsync_argv(self.root, "data/a.png", Path("/data/.manager/staging/abc"), "box")
        self.assertEqual(argv[:5], ["rsync", "-a", "--partial", "--info=progress2", "--relative"])
        self.assertEqual(argv[5], f"{self.root}/./data/a.png")
        self.assertEqual(argv[6], "box:/data/.manager/staging/abc/")

    def test_rsync_rejects_traversal(self):
        agent = Agent("http://api", FakeHttp([]), self.root)
        with self.assertRaises(PathError):
            agent.rsync_argv(self.root, "../outside.png", Path("/staging"), "box")

    def test_run_once_posts_manifest(self):
        (self.root / "data").mkdir()
        (self.root / "data" / "a.png").write_bytes(b"hello")
        http = FakeHttp(
            [{"id": "r1", "relative": "data/a.png", "staging": "/data/.manager/staging/r1"}]
        )
        calls = []

        def rsync(argv, check=True):
            calls.append(argv)

        agent = Agent("http://api", http, self.root, rsync=rsync, sleep=lambda seconds: None)
        self.assertEqual(agent.run_once(), 1)
        self.assertEqual(len(calls), 1)
        self.assertEqual(http.posts[0][0], "http://api/api/artifacts/requests/r1")
        self.assertEqual(http.posts[0][1]["files"][0]["path"], "data/a.png")

    def test_manifest_hashes_the_file(self):
        (self.root / "a.txt").write_bytes(b"hello")
        agent = Agent("http://api", FakeHttp([]), self.root)
        (entry,) = agent.manifest_for(self.root, "a.txt")
        self.assertEqual(entry["size"], 5)
        self.assertEqual(entry["sha256"], hashlib.sha256(b"hello").hexdigest())

    def test_manifest_walks_a_directory(self):
        dataset = self.root / "data" / "ds"
        dataset.mkdir(parents=True)
        (dataset / "a.png").write_bytes(b"a")
        (dataset / "b.txt").write_bytes(b"b")
        agent = Agent("http://api", FakeHttp([]), self.root)
        entries = agent.manifest_for(self.root, "data/ds")
        self.assertEqual([entry["path"] for entry in entries], ["data/ds/a.png", "data/ds/b.txt"])
        self.assertEqual(entries[0]["size"], 1)

    def test_run_once_places_an_absolute_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "cat.png"
            source.write_bytes(b"cat")
            http = FakeHttp(
                [
                    {
                        "id": "r1",
                        "relative": ".manager/imports/x-cat.png",
                        "source": str(source),
                        "staging": "/data/.manager/staging/r1",
                    }
                ]
            )
            agent = Agent(
                "http://api", http, self.root, rsync=lambda argv, check=True: None
            )
            self.assertEqual(agent.run_once(), 1)
        placed = self.root / ".manager" / "imports" / "x-cat.png"
        self.assertEqual(placed.read_bytes(), b"cat")
        self.assertEqual(http.posts[0][1]["files"][0]["path"], ".manager/imports/x-cat.png")

    def test_staging_path_is_normalised(self):
        agent = Agent("http://api", FakeHttp([]), self.root)
        (self.root / "a.png").write_bytes(b"x")
        argv = agent.rsync_argv(self.root, "a.png", "\\data\\.manager\\staging\\r1", "box")
        self.assertEqual(argv[-1], "box:/data/.manager/staging/r1/")
