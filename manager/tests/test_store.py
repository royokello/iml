"""Job folders, the index counter, and restart state."""

from __future__ import annotations

import os
import shutil
import unittest

from manager import store
from manager.job import Job, Kind, State
from manager.tests.fakes import ManagerTestCase


class StoreTest(ManagerTestCase):
    def test_write_then_read_round_trip(self):
        manager, _ = self.make()
        job = Job(
            id="a1b2c3d4e5f6",
            kind=Kind.GEN,
            spec={"prompt": "x"},
            index=7,
            plan=[{"step": Kind.TE, "job": None, "args": {"prompt": "x"}}],
        )
        store.write(manager, job)
        again = store.read(manager, job.id)
        self.assertEqual(again.index, 7)
        self.assertEqual(again.kind, Kind.GEN)
        self.assertEqual(again.plan, job.plan)

    def test_next_index_starts_at_one_and_persists(self):
        manager, _ = self.make()
        self.assertEqual(store.next_index(manager), 1)
        self.assertEqual(store.next_index(manager), 2)
        self.assertEqual(store.next_index(manager), 3)

    def test_finish_moves_the_folder_to_completed(self):
        manager, _ = self.make()
        job = Job(id="a1b2c3d4e5f6", kind=Kind.TE, spec={})
        store.write(manager, job)
        job.state = State.DONE
        path = store.finish(manager, job)
        self.assertEqual(path.parent, store.completed_dir(manager))
        self.assertFalse((store.active_dir(manager) / job.id).exists())
        self.assertTrue(path.exists())

    def test_read_finds_the_completed_copy_when_the_active_folder_has_no_job_json(self):
        manager, _ = self.make()
        job = Job(id="a1b2c3d4e5f6", kind=Kind.TE, spec={}, state=State.DONE)
        store.write(manager, job)
        active = store.active_dir(manager) / job.id
        completed = store.completed_dir(manager) / job.id
        shutil.copytree(active, completed)
        (active / "job.json").unlink()
        (active / "log.txt").write_text("still open", encoding="utf-8")
        self.assertIs(store.read(manager, job.id).state, State.DONE)

    def test_load_reads_a_broken_active_folder_from_the_completed_copy(self):
        manager, _ = self.make()
        job = Job(id="a1b2c3d4e5f6", kind=Kind.TE, spec={}, state=State.DONE)
        store.write(manager, job)
        active = store.active_dir(manager) / job.id
        completed = store.completed_dir(manager) / job.id
        shutil.copytree(active, completed)
        (active / "job.json").unlink()
        self.assertEqual([item.id for item in store.load(manager)], [job.id])

    def test_prune_keeps_the_record_and_the_log(self):
        manager, _ = self.make()
        job = Job(id="a1b2c3d4e5f6", kind=Kind.TE, spec={})
        store.write(manager, job)
        folder = store.dir_of(manager, job.id)
        (folder / "text.safetensors").write_bytes(b"t")
        (folder / "prompt.txt").write_text("a cat", encoding="utf-8")
        (folder / "log.txt").write_text("log", encoding="utf-8")

        removed = store.prune(manager, job.id)
        self.assertEqual(sorted(removed), ["prompt.txt", "text.safetensors"])
        self.assertTrue((folder / "job.json").is_file())
        self.assertTrue((folder / "log.txt").is_file())
        self.assertEqual(store.prune(manager, job.id), [])

    def test_load_reads_active_only(self):
        manager, _ = self.make()
        done = Job(id="aaaa", kind=Kind.TE, spec={}, state=State.DONE)
        store.write(manager, done)
        store.finish(manager, done)
        live = Job(id="bbbb", kind=Kind.TE, spec={})
        store.write(manager, live)
        self.assertEqual([item.id for item in store.load(manager)], ["bbbb"])

    def test_sweep_deletes_old_completed_folders(self):
        manager, _ = self.make()
        job = Job(id="aaaa", kind=Kind.TE, spec={}, state=State.DONE)
        store.write(manager, job)
        path = store.finish(manager, job)
        old = 1_000_000.0
        os.utime(path, (old, old))
        self.assertEqual(store.sweep(manager, days=7, now=old + 8 * 86400), 1)
        self.assertFalse(path.exists())

    def test_requeue_running_puts_the_stage_back(self):
        manager, _ = self.make()
        job = Job(id="aaaa", kind=Kind.DENOISE, spec={}, state=State.RUNNING)
        store.write(manager, job)
        self.assertEqual(store.requeue_running(manager), 1)
        self.assertIs(store.read(manager, "aaaa").state, State.QUEUED)

    def test_write_leaves_no_part_file(self):
        manager, _ = self.make()
        store.write(manager, Job(id="aaaa", kind=Kind.TE, spec={}))
        self.assertEqual(list(store.dir_of(manager, "aaaa").glob("*.part")), [])


if __name__ == "__main__":
    unittest.main()
