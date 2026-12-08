"""Tests for artifact staging."""

from __future__ import annotations

import hashlib
import unittest

from manager import chains, queue, staging, store
from manager.job import State
from manager.tests.fakes import ManagerTestCase


class StagingTests(ManagerTestCase):
    def test_missing_lists_absent_files(self):
        (self.root / "a").mkdir()
        (self.root / "a" / "x.png").write_bytes(b"x")
        manager, _ = self.make()
        self.assertEqual(staging.missing(manager, ["a/x.png", "a/y.png"]), ["a/y.png"])

    def test_request_creates_staging_dir(self):
        manager, _ = self.make()
        entry = staging.request(manager, "data/example")
        self.assertTrue((staging.staging_path(manager, entry["id"]) / "data").is_dir())
        self.assertEqual(entry["state"], "pending")

    def test_request_carries_the_original_source(self):
        manager, _ = self.make()
        outside = self.base / "outside" / "cat.png"
        relative = staging.import_input(manager, str(outside))
        entry = staging.request(manager, relative)
        self.assertEqual(entry["source"], str(outside.resolve()))

    def test_import_input_copies_a_file_outside_the_root(self):
        manager, _ = self.make()
        outside = self.base / "outside" / "cat.png"
        outside.parent.mkdir(parents=True)
        outside.write_bytes(b"cat")
        relative = staging.import_input(manager, str(outside))
        self.assertTrue(relative.startswith(".manager/imports/"))
        self.assertEqual((self.root / relative).read_bytes(), b"cat")
        self.assertEqual(manager.imports[relative], str(outside.resolve()))

    def test_import_input_keeps_a_root_relative_path(self):
        manager, _ = self.make()
        (self.root / "data").mkdir()
        (self.root / "data" / "cat.png").write_bytes(b"cat")
        self.assertEqual(staging.import_input(manager, "data/cat.png"), "data/cat.png")

    def test_complete_moves_file_into_place(self):
        manager, _ = self.make()
        entry = staging.request(manager, "data/cat.png")
        manifest = self.stage_file(manager, entry, "data/cat.png", b"hello")
        staging.complete(manager, entry["id"], [manifest])
        self.assertEqual((self.root / "data" / "cat.png").read_bytes(), b"hello")
        self.assertTrue(staging.is_present(manager, "data/cat.png"))
        self.assertEqual(entry["state"], "done")
        self.assertFalse(staging.staging_path(manager, entry["id"]).exists())

    def test_sha_mismatch_fails_and_leaves_missing(self):
        manager, _ = self.make()
        entry = staging.request(manager, "data/cat.png")
        manifest = self.stage_file(manager, entry, "data/cat.png", b"hello")
        manifest["sha256"] = "0" * 64
        with self.assertRaises(staging.StagingError):
            staging.complete(manager, entry["id"], [manifest])
        self.assertEqual(entry["state"], "pending")
        self.assertIn("sha256", entry["error"])
        self.assertFalse((self.root / "data" / "cat.png").exists())

    def test_complete_a_directory_manifest(self):
        manager, _ = self.make()
        job = manager_submit_directory(manager, "data/ds")
        entry = staging.pending(manager)[0]
        entries = []
        for name, data in (("a.png", b"a"), ("b.txt", b"b")):
            entries.append(self.stage_file(manager, entry, f"data/ds/{name}", data))
        staging.complete(manager, entry["id"], entries)
        self.assertEqual((self.root / "data" / "ds" / "a.png").read_bytes(), b"a")
        staging.on_artifact_done(manager, "data/ds")
        self.assertIs(job.state, State.QUEUED)

    def test_size_mismatch_fails(self):
        manager, _ = self.make()
        entry = staging.request(manager, "data/cat.png")
        manifest = self.stage_file(manager, entry, "data/cat.png", b"hello")
        manifest["size"] = 99
        with self.assertRaises(staging.StagingError):
            staging.complete(manager, entry["id"], [manifest])

    def test_traversal_is_rejected(self):
        manager, _ = self.make()
        entry = staging.request(manager, "data/cat.png")
        with self.assertRaises(staging.StagingError):
            staging.complete(
                manager, entry["id"], [{"path": "../evil", "size": 0, "sha256": ""}]
            )

    def test_submit_missing_input_marks_waiting(self):
        manager, _ = self.make()
        job = queue.submit(
            manager,
            "train",
            {"project": "p", "trigger": "tok", "sources": "data/cat.png"},
        )
        self.assertIs(job.state, State.WAITING)
        self.assertEqual(job.missing, ["data/cat.png"])
        self.assertEqual(len(staging.pending(manager)), 1)
        self.assertIsNone(queue.admit(manager))

    def test_artifact_completion_moves_job_to_queued(self):
        manager, _ = self.make()
        job = queue.submit(
            manager,
            "train",
            {"project": "p", "trigger": "tok", "sources": "data/cat.png"},
        )
        entry = staging.pending(manager)[0]
        manifest = self.stage_file(manager, entry, "data/cat.png", b"hello")
        staging.complete(manager, entry["id"], [manifest])
        staging.on_artifact_done(manager, "data/cat.png")
        self.assertIs(job.state, State.QUEUED)
        self.assertIs(queue.admit(manager), job)

    def test_place_links_a_file(self):
        manager, _ = self.make()
        source = self.root / "data" / "000269.png"
        source.parent.mkdir(parents=True)
        source.write_bytes(b"img")
        destination = self.root / "manager" / "jobs" / "active" / "aaaa" / "ref_0.png"
        staging.place(source, destination)
        self.assertEqual(destination.read_bytes(), b"img")

    def test_missing_gen_ref_requests_the_stage_folder(self):
        manager, _ = self.make()
        job = queue.submit(manager, "gen", self.gen(images=["data/000269.png"]))
        chains.advance(manager, job)
        te = store.read(manager, job.plan[0]["job"])
        te.state = State.DONE
        store.write(manager, te)
        chains.advance(manager, job)
        vae = store.read(manager, job.plan[1]["job"])
        relative = f"manager/jobs/active/{vae.id}/ref_0.png"
        self.assertIn(relative, [entry["relative"] for entry in manager.requests.values()])
        self.assertIs(vae.state, State.WAITING)
        self.assertEqual(vae.missing, [relative])

    def test_gen_refs_do_not_land_in_imports(self):
        manager, _ = self.make()
        source = self.root / "data" / "000269.png"
        source.parent.mkdir(parents=True)
        source.write_bytes(b"img")
        job = queue.submit(manager, "gen", self.gen(images=[str(source)]))
        chains.advance(manager, job)
        te = store.read(manager, job.plan[0]["job"])
        te.state = State.DONE
        store.write(manager, te)
        chains.advance(manager, job)
        vae = store.read(manager, job.plan[1]["job"])
        self.assertTrue((store.dir_of(manager, vae.id) / "ref_0.png").exists())
        self.assertFalse((self.root / ".manager" / "imports").exists())

    def test_restart_restores_a_missing_ref_request(self):
        manager, _ = self.make()
        job = queue.submit(manager, "gen", self.gen(images=["data/000269.png"]))
        chains.advance(manager, job)
        te = store.read(manager, job.plan[0]["job"])
        te.state = State.DONE
        store.write(manager, te)
        chains.advance(manager, job)
        vae = store.read(manager, job.plan[1]["job"])
        relative = f"manager/jobs/active/{vae.id}/ref_0.png"
        manager.requests.clear()
        manager.jobs = store.load(manager)
        staging.restore(manager)
        pending = staging.pending(manager)
        self.assertEqual([entry["relative"] for entry in pending], [relative])
        self.assertEqual(pending[0]["source"], "data/000269.png")

    def stage_file(self, manager, entry, relative, data):
        staged = staging.staging_path(manager, entry["id"]) / relative
        staged.parent.mkdir(parents=True, exist_ok=True)
        staged.write_bytes(data)
        return {"path": relative, "size": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def manager_submit_directory(manager, sources):
    return queue.submit(manager, "train", {"project": "p", "trigger": "tok", "sources": sources})

def test_artifact_completion_persists_the_queued_state(self):
    manager, _ = self.make()
    job = queue.submit(
        manager, "train", {"project": "p", "trigger": "tok", "sources": "data/cat.png"}
    )
    entry = staging.pending(manager)[0]
    manifest = self.stage_file(manager, entry, "data/cat.png", b"hello")
    staging.complete(manager, entry["id"], [manifest])
    staging.on_artifact_done(manager, "data/cat.png")
    self.assertIs(store.read(manager, job.id).state, State.QUEUED)

def test_restore_promotes_a_delivered_waiting_ref(self):
    manager, _ = self.make()
    job = queue.submit(manager, "gen", self.gen(images=["data/000269.png"]))
    chains.advance(manager, job)
    te = store.read(manager, job.plan[0]["job"])
    te.state = State.DONE
    store.write(manager, te)
    chains.advance(manager, job)
    vae = store.read(manager, job.plan[1]["job"])
    target = store.dir_of(manager, vae.id) / "ref_0.png"
    target.write_bytes(b"img")
    manager.requests.clear()
    manager.jobs = store.load(manager)
    staging.restore(manager)
    self.assertIs(store.read(manager, vae.id).state, State.QUEUED)

def test_a_ref_request_does_not_write_imports_json(self):
    manager, _ = self.make()
    job = queue.submit(manager, "gen", self.gen(images=["data/000269.png"]))
    chains.advance(manager, job)
    te = store.read(manager, job.plan[0]["job"])
    te.state = State.DONE
    store.write(manager, te)
    chains.advance(manager, job)
    self.assertFalse((self.root / ".manager" / "imports.json").exists())
