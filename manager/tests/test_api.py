"""Tests for the HTTP API."""

from __future__ import annotations

import io
import json

from manager import chains, models, queue, store
from manager.api import _current_stage, create_app
from manager.config import CONFIG_DEFAULTS, load_config
from manager.job import Kind, State
from manager.manager import Manager
from manager.tests.fakes import FakeDevice, ManagerTestCase


class ApiTests(ManagerTestCase):
    def setUp(self):
        super().setUp()
        self.manager, self.device = self.make()
        self.client = create_app(self.manager).test_client()

    def bare(self):
        manager = Manager(dict(CONFIG_DEFAULTS), FakeDevice(), config_path=self.config)
        return manager, create_app(manager).test_client()

    def submit(self, spec=None, **fields):
        body = {"kind": "gen", "spec": {"prompt": "a cat", "output": "outputs/a.png", **(spec or {}), **fields}}
        return self.client.post("/api/jobs", json=body)

    def test_healthz(self):
        response = self.client.get("/healthz")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json(), {"ok": True})

    def test_submit_before_setup_is_409(self):
        manager, client = self.bare()
        response = client.post(
            "/api/jobs", json={"kind": "gen", "spec": {"prompt": "a cat", "output": "a.png"}}
        )
        self.assertEqual(response.status_code, 409)

    def test_submit_gen_returns_job(self):
        response = self.submit()
        self.assertEqual(response.status_code, 201)
        data = response.get_json()
        self.assertEqual(data["kind"], "gen")
        self.assertEqual(data["state"], "queued")

    def test_unknown_kind_is_400(self):
        response = self.client.post("/api/jobs", json={"kind": "bogus", "spec": {"prompt": "x"}})
        self.assertEqual(response.status_code, 400)

    def test_unknown_field_is_400(self):
        response = self.submit({"bogus": 1})
        self.assertEqual(response.status_code, 400)
        self.assertIn("bogus", response.get_json()["error"])

    def test_path_escape_is_400(self):
        response = self.submit({"output": "../evil.png"})
        self.assertEqual(response.status_code, 400)

    def test_duplicate_output_is_409(self):
        self.submit()
        response = self.submit()
        self.assertEqual(response.status_code, 409)

    def test_cancel(self):
        job = self.submit().get_json()
        response = self.client.post(f"/api/jobs/{job['id']}/cancel")
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.get_json()["cancelled"])
        self.assertIs(queue.job(self.manager, job["id"]).state, State.CANCELLED)

    def test_batch_upload_creates_jobs(self):
        data = b"prompt\nfirst\nsecond\n"
        response = self.client.post(
            "/api/batches",
            data={"file": (io.BytesIO(data), "p.csv"), "defaults": json.dumps({})},
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 201)
        body = response.get_json()
        self.assertEqual(len(body["jobs"]), 2)
        self.assertTrue(body["batch"])

    def test_batch_stream_denoiser_reaches_the_spec(self):
        data = b"prompt,stream_denoiser\nfirst,1\nsecond,0\n"
        response = self.client.post(
            "/api/batches",
            data={"file": (io.BytesIO(data), "p.csv"), "defaults": json.dumps({})},
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 201)
        specs = [
            queue.job(self.manager, item["id"]).spec for item in response.get_json()["jobs"]
        ]
        self.assertEqual([spec["stream_denoiser"] for spec in specs], [True, False])

    def test_batch_over_row_limit_is_400(self):
        data = b"prompt\n" + b"".join(f"p{index}\n".encode() for index in range(5001))
        response = self.client.post(
            "/api/batches",
            data={"file": (io.BytesIO(data), "p.csv"), "defaults": "{}"},
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 400)

    def test_batch_over_file_limit_is_400(self):
        data = b"prompt\n" + b"x" * (2 * 1024 * 1024)
        response = self.client.post(
            "/api/batches",
            data={"file": (io.BytesIO(data), "p.csv"), "defaults": "{}"},
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 400)

    def test_state_has_no_services_or_estimate(self):
        body = self.client.get("/api/state").get_json()
        self.assertNotIn("reserve_bytes", body)
        self.assertNotIn("services_bytes", body)
        self.assertNotIn("resident", body)
        self.assertIn("loaded_models", body)
        self.assertEqual(body["cache"], [])
        self.assertEqual(body["models"], [])

    def test_a_failed_stage_is_named_instead_of_the_next_pending_one(self):
        stages = [
            {"kind": "te", "state": "done"},
            {"kind": "denoise", "state": "failed"},
            {"kind": "vae_decode", "state": "pending"},
        ]
        self.assertEqual(_current_stage(stages), "denoise")

    def test_a_running_stage_is_named(self):
        stages = [
            {"kind": "te", "state": "done"},
            {"kind": "denoise", "state": "running"},
            {"kind": "vae_decode", "state": "pending"},
        ]
        self.assertEqual(_current_stage(stages), "denoise")

    def test_services_endpoint_is_gone(self):
        self.assertEqual(self.client.get("/api/services").status_code, 404)
        self.assertEqual(self.client.post("/api/services", json={}).status_code, 404)

    def test_state_lists_the_running_stage(self):
        stage = queue.submit_stage(
            self.manager,
            Kind.TE,
            {"prompt": "a cat", "max_length": 512, "output": "text.safetensors"},
            "chain",
        )
        queue.admit(self.manager)
        body = self.client.get("/api/state").get_json()
        self.assertEqual([item["kind"] for item in body["active_jobs"]], ["te"])
        self.assertEqual(body["active_jobs"][0]["id"], stage.id)
        self.assertEqual(body["active_jobs"][0]["models"], ["te-q8"])

    def test_jobs_lists_coordinators_only(self):
        job = self.submit().get_json()
        chains.advance(self.manager, queue.job(self.manager, job["id"]))
        body = self.client.get("/api/jobs").get_json()
        self.assertEqual([row["kind"] for row in body], ["gen"])
        self.assertEqual(len(body[0]["stages"]), 3)
        self.assertEqual(body[0]["stages"][0]["kind"], "te")

    def test_job_detail_has_the_stage_list(self):
        job = self.submit().get_json()
        body = self.client.get(f"/api/jobs/{job['id']}").get_json()
        self.assertEqual([stage["kind"] for stage in body["stages"]], ["te", "denoise", "vae_decode"])
        self.assertEqual(body["index"], 1)

    def test_config_state(self):
        body = self.client.get("/api/config").get_json()
        self.assertEqual(
            body,
            {
                "max_active_jobs": 1,
                "max_training_jobs": 1,
                "max_te_jobs": 1,
                "max_vae_jobs": 1,
                "max_denoise_jobs": 1,
                "cache": [],
                "max_temp": None,
                "temp_poll": 4.0,
            },
        )

    def test_config_update_accepts_the_cache(self):
        response = self.client.post("/api/config", json={"cache": "te-q8, vae, distill-q4-max"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.get_json()["cache"], ["te-q8", "vae", "distill-q4-max"]
        )
        self.assertEqual(
            self.manager.config["cache"], ["te-q8", "vae", "distill-q4-max"]
        )
        self.assertEqual(
            self.client.get("/api/state").get_json()["cache"],
            ["te-q8", "vae", "distill-q4-max"],
        )

    def test_config_rejects_a_bad_cache_name(self):
        response = self.client.post("/api/config", json={"cache": "bogus"})
        self.assertEqual(response.status_code, 400)
        self.assertIn("bogus", response.get_json()["error"])

    def test_config_update_accepts_the_thermal_guard(self):
        response = self.client.post("/api/config", json={"max_temp": 80})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(self.manager.config["max_temp"], 80)
        self.assertEqual(self.manager.governor.limit_c, 80)

    def test_config_update_rejects_a_bad_temperature(self):
        for body in ({"max_temp": -1}, {"max_temp": "hot"}, {"temp_poll": 0}):
            self.assertEqual(self.client.post("/api/config", json=body).status_code, 400)

    def test_turning_the_thermal_guard_off_drops_the_governor(self):
        self.client.post("/api/config", json={"max_temp": 80})
        self.client.post("/api/config", json={"max_temp": None})
        self.assertIsNone(self.manager.governor)

    def test_config_update_is_saved(self):
        response = self.client.post("/api/config", json={"max_vae_jobs": 3})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json()["max_vae_jobs"], 3)
        self.assertEqual(self.manager.config["max_vae_jobs"], 3)
        self.assertEqual(load_config(self.config)["max_vae_jobs"], 3)
        self.assertEqual(self.client.get("/api/state").get_json()["max_vae_jobs"], 3)

    def test_config_rejects_zero_active_jobs(self):
        response = self.client.post("/api/config", json={"max_active_jobs": 0})
        self.assertEqual(response.status_code, 400)

    def test_config_rejects_a_negative_cap(self):
        response = self.client.post("/api/config", json={"max_training_jobs": -1})
        self.assertEqual(response.status_code, 400)

    def test_config_rejects_a_non_integer(self):
        response = self.client.post("/api/config", json={"max_denoise_jobs": "2"})
        self.assertEqual(response.status_code, 400)

    def test_config_rejects_an_unknown_key(self):
        response = self.client.post("/api/config", json={"max_jobs": 4})
        self.assertEqual(response.status_code, 400)
