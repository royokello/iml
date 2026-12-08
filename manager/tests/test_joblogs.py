"""Tests for the per-job log files."""

from __future__ import annotations

import io
import unittest

from manager import joblogs, roots
from manager.joblogs import TaggedStdout
from manager.tests.fakes import ManagerTestCase


class JobLogTests(ManagerTestCase):
    def test_writes_route_by_thread(self):
        manager, _ = self.make()
        fallback = io.StringIO()
        joblogs.register(manager, "j1")
        try:
            TaggedStdout(fallback, manager).write("hello")
        finally:
            joblogs.unregister(manager)
        self.assertEqual(joblogs.tail(manager, "j1"), ["hello"])
        self.assertEqual(fallback.getvalue(), "")

    def test_unregistered_thread_uses_fallback(self):
        manager, _ = self.make()
        fallback = io.StringIO()
        TaggedStdout(fallback, manager).write("bye")
        self.assertEqual(fallback.getvalue(), "bye")

    def test_tail_returns_last_lines(self):
        manager, _ = self.make()
        joblogs.register(manager, "j1")
        try:
            joblogs.write(manager, "a\nb\nc\n")
        finally:
            joblogs.unregister(manager)
        self.assertEqual(joblogs.tail(manager, "j1", 2), ["b", "c"])

    def test_log_file_is_inside_the_job_folder(self):
        manager, _ = self.make()
        self.assertEqual(
            joblogs.log_path(manager, "j1"),
            roots.server_root(manager) / "manager" / "jobs" / "active" / "j1" / "log.txt",
        )
