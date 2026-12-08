"""The HTTP API. Paths resolve under the root before the manager sees them."""

from __future__ import annotations

import json
import re
import time
from collections import OrderedDict

from flask import Flask, Response, jsonify, render_template, request, stream_with_context

from manager import joblogs, metrics, models, queue, roots, staging, store
from manager.config import LIMIT_KEYS, THERMAL_KEYS, build_governor, save_config
from manager.job import Kind, State
from manager.manifest import parse_manifest
from manager.paths import PathError, resolve_output
from manager.specs import SpecError
from manager.staging import StagingError

MAX_MANIFEST_BYTES = 2 * 1024 * 1024
MAX_MANIFEST_ROWS = 5000

BATCH_DEFAULTS = {
    "image": None,
    "loras": (),
    "width": 1024,
    "height": 1024,
    "steps": 16,
    "seed": 0,
    "output_dir": "",
    "stream_denoiser": False,
}

ACTIVE_STATES = (State.QUEUED, State.WAITING, State.RUNNING)


def create_app(manager) -> Flask:
    app = Flask(__name__, template_folder="templates", static_folder="static")

    from utils.web.sheet import mount

    mount(app)

    @app.get("/")
    def index():
        return render_template("index.html")

    @app.get("/healthz")
    def healthz():
        return jsonify(ok=True)

    @app.get("/api/setup")
    def get_setup():
        return jsonify(
            server_root=_str_or_none(roots.server_root(manager)),
            is_set_up=roots.is_set_up(manager),
        )

    @app.get("/api/state")
    def get_state():
        return jsonify(
            server_root=_str_or_none(roots.server_root(manager)),
            is_set_up=roots.is_set_up(manager),
            port=manager.config["port"],
            max_active_jobs=manager.config["max_active_jobs"],
            max_training_jobs=manager.config["max_training_jobs"],
            max_te_jobs=manager.config["max_te_jobs"],
            max_vae_jobs=manager.config["max_vae_jobs"],
            max_denoise_jobs=manager.config["max_denoise_jobs"],
            max_temp=manager.config["max_temp"],
            temp_poll=manager.config["temp_poll"],
            free_bytes=manager.device.free_bytes(),
            peak_bytes=manager.device.peak_bytes(),
            loaded_models=sorted(models.loaded(manager)),
            models=models.describe(manager),
            cache=list(manager.config.get("cache") or ()),
            active_jobs=[
                {
                    "id": item.id,
                    "kind": item.kind.value,
                    "parent": item.parent,
                    "progress": item.progress,
                    "models": sorted(models.keys_of(item)),
                }
                for item in queue.snapshot(manager)
                if item.state is State.RUNNING
            ],
            jobs=len(manager.jobs),
        )

    @app.get("/api/config")
    def get_config():
        return jsonify(_limits(manager))

    @app.post("/api/config")
    def post_config():
        data = request.get_json(force=True, silent=True) or {}
        unknown = sorted(set(data) - set(LIMIT_KEYS) - set(THERMAL_KEYS) - {"cache"})
        if unknown:
            return jsonify(error=f"unknown setting {unknown[0]!r}"), 400
        updates = {}
        if "cache" in data:
            try:
                updates["cache"] = list(models.parse_cache(data["cache"]))
            except ValueError as error:
                return jsonify(error=str(error)), 400
        for name, value in data.items():
            if name == "cache":
                continue
            if name == "max_temp":
                if value is not None and (
                    isinstance(value, bool) or not isinstance(value, int) or value < 0
                ):
                    return jsonify(error="max_temp must be an integer of at least 0, or null"), 400
                updates[name] = value
                continue
            if name == "temp_poll":
                if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
                    return jsonify(error="temp_poll must be a number greater than 0"), 400
                updates[name] = value
                continue
            if isinstance(value, bool) or not isinstance(value, int):
                return jsonify(error=f"{name} must be an integer"), 400
            minimum = 1 if name == "max_active_jobs" else 0
            if value < minimum:
                return jsonify(error=f"{name} must be at least {minimum}"), 400
            updates[name] = value
        manager.config.update(updates)
        if "max_temp" in updates or "temp_poll" in updates:
            manager.governor = build_governor(manager.config)
        models.trim(manager)
        save_config(manager.config, manager.config_path)
        return jsonify(_limits(manager))

    @app.get("/api/jobs")
    def get_jobs():
        return jsonify(
            [
                _job_body(manager, item)
                for item in queue.snapshot(manager)
                if item.kind in (Kind.GEN, Kind.TRAIN)
            ]
        )

    @app.get("/api/jobs/<job_id>")
    def get_job(job_id):
        item = queue.job(manager, job_id) or store.read(manager, job_id)
        if item is None:
            return jsonify(error=f"unknown job {job_id!r}"), 404
        if item.kind in (Kind.GEN, Kind.TRAIN):
            return jsonify(_job_body(manager, item))
        return jsonify(item.to_dict())

    @app.post("/api/jobs")
    def post_job():
        if not roots.is_set_up(manager):
            return jsonify(error="the roots are not set"), 409
        data = request.get_json(force=True, silent=True) or {}
        kind = data.get("kind")
        spec = data.get("spec")
        if not isinstance(spec, dict):
            return jsonify(error="spec must be an object"), 400
        try:
            item = queue.submit(manager, kind, spec, data.get("priority", 5))
        except queue.ConflictError as error:
            return jsonify(error=str(error)), 409
        except StagingError as error:
            return jsonify(error=str(error)), 400
        except SpecError as error:
            return jsonify(error=str(error)), 400
        return jsonify(item.to_dict()), 201

    @app.post("/api/jobs/<job_id>/cancel")
    def post_cancel(job_id):
        if queue.job(manager, job_id) is None:
            return jsonify(error=f"unknown job {job_id!r}"), 404
        return jsonify(cancelled=queue.cancel(manager, job_id))

    @app.get("/api/jobs/<job_id>/log")
    def get_log(job_id):
        if queue.job(manager, job_id) is None:
            return jsonify(error=f"unknown job {job_id!r}"), 404

        def events():
            seen = {}
            while True:
                for stage_id in _log_ids(manager, job_id):
                    lines = joblogs.tail(manager, stage_id, n=100000)
                    start = seen.get(stage_id, 0)
                    for line in lines[start:]:
                        yield f"data: {json.dumps(line)}\n\n"
                    seen[stage_id] = len(lines)
                item = queue.job(manager, job_id) or store.read(manager, job_id)
                if item is None or item.state not in ACTIVE_STATES:
                    return
                time.sleep(0.5)

        return Response(stream_with_context(events()), mimetype="text/event-stream")

    @app.post("/api/batches")
    def post_batch():
        if not roots.is_set_up(manager):
            return jsonify(error="the roots are not set"), 409
        upload = request.files.get("file")
        if upload is None:
            return jsonify(error="no manifest file"), 400
        data = upload.read()
        if len(data) > MAX_MANIFEST_BYTES:
            return jsonify(error="manifest is larger than 2 MB"), 400
        try:
            defaults = {**BATCH_DEFAULTS, **json.loads(request.form.get("defaults") or "{}")}
        except ValueError:
            return jsonify(error="defaults must be JSON"), 400
        try:
            rows, errors = parse_manifest(upload.filename or "", data, defaults)
        except ValueError as error:
            return jsonify(error=str(error)), 400
        if len(rows) > MAX_MANIFEST_ROWS:
            return jsonify(error=f"manifest has more than {MAX_MANIFEST_ROWS} rows"), 400

        bad_lines = _error_lines(errors)
        batch = manager.new_id()
        jobs = []
        for row in rows:
            if row["line"] in bad_lines:
                continue
            try:
                item = queue.submit(manager, Kind.GEN, _row_spec(row), batch=batch)
            except (SpecError, StagingError) as error:
                errors.append(f"line {row['line']}: {error}")
                continue
            jobs.append(item.to_dict())
        return jsonify(batch=batch, jobs=jobs, errors=errors), 201

    @app.get("/api/batches")
    def get_batches():
        return jsonify(_batches(manager))

    @app.get("/api/batches/<batch_id>")
    def get_batch(batch_id):
        for batch in _batches(manager):
            if batch["id"] == batch_id:
                return jsonify(batch)
        return jsonify(error=f"unknown batch {batch_id!r}"), 404

    @app.get("/api/artifacts")
    def get_artifacts():
        items = []
        for item in manager.jobs:
            if item.kind is not Kind.GEN or not item.spec["output"]:
                continue
            try:
                path = resolve_output(roots.server_root(manager), item.spec["output"])
            except (PathError, TypeError):
                continue
            items.append({"path": item.spec["output"], "exists": path.is_file(), "job": item.id})
        return jsonify(items)

    @app.get("/api/artifacts/requests")
    def get_requests():
        return jsonify(staging.pending(manager))

    @app.post("/api/artifacts/requests/<request_id>")
    def post_request(request_id):
        data = request.get_json(force=True, silent=True) or {}
        try:
            if "files" in data:
                staging.complete(manager, request_id, data["files"])
                for entry in data["files"]:
                    staging.on_artifact_done(manager, str(entry["path"]))
            else:
                staging.progress(
                    manager, request_id, data.get("done_bytes", 0), data.get("total_bytes", 0)
                )
        except StagingError as error:
            return jsonify(error=str(error)), 400
        return jsonify(ok=True)

    @app.get("/api/metrics")
    def get_metrics():
        def events():
            while True:
                values = metrics.sample(manager.device)
                values["jobs"] = len(manager.jobs)
                yield "data: " + json.dumps(values) + "\n\n"
                time.sleep(1)

        return Response(stream_with_context(events()), mimetype="text/event-stream")

    return app


def _str_or_none(value):
    return str(value) if value is not None else None


def _limits(manager) -> dict:
    values = {name: manager.config[name] for name in LIMIT_KEYS}
    values.update({name: manager.config[name] for name in THERMAL_KEYS})
    values["cache"] = list(manager.config.get("cache") or ())
    return values


def _error_lines(errors: list[str]) -> set[int]:
    lines = set()
    for error in errors:
        match = re.match(r"line (\d+)", error)
        if match:
            lines.add(int(match.group(1)))
    return lines


def _row_spec(row: dict) -> dict:
    spec = {
        "prompt": row["prompt"],
        "width": row["width"],
        "height": row["height"],
        "steps": row["steps"],
        "seed": row["seed"],
        "output": row["output"],
        "stream_denoiser": bool(row.get("stream_denoiser")),
    }
    if row["image"]:
        spec["images"] = [row["image"]]
    if row["loras"]:
        spec["loras"] = list(row["loras"])
    return spec


def _batches(manager) -> list[dict]:
    groups: OrderedDict = OrderedDict()
    for item in manager.jobs:
        if item.batch:
            groups.setdefault(item.batch, []).append(item)
    result = []
    for batch_id, items in groups.items():
        done = sum(
            1
            for item in items
            if item.state in (State.DONE, State.FAILED, State.CANCELLED)
        )
        result.append(
            {
                "id": batch_id,
                "total": len(items),
                "done": done,
                "jobs": [item.id for item in items],
            }
        )
    return result


def _job_body(manager, item) -> dict:
    data = item.to_dict()
    stages = []
    if item.kind is Kind.GEN:
        for step in item.plan:
            stage_id = step["job"]
            if not stage_id:
                stages.append(
                    {
                        "id": None,
                        "kind": Kind(step["step"]).value,
                        "state": "pending",
                        "progress": [0, 0, ""],
                    }
                )
                continue
            stage = queue.job(manager, stage_id) or store.read(manager, stage_id)
            if stage is None:
                continue
            stages.append(
                {
                    "id": stage.id,
                    "kind": stage.kind.value,
                    "state": stage.state.value,
                    "progress": stage.progress,
                }
            )
    data["stages"] = stages
    current = _current_stage(stages)
    match = next((stage for stage in stages if stage["kind"] == current), None)
    data["stage"] = current
    data["stage_id"] = match.get("id") if match else None
    data["stage_state"] = match["state"] if match else None
    data["stage_progress"] = match["progress"] if match else [0, 0, ""]
    return data


def _current_stage(stages: list[dict]) -> str:
    """Name the stage that failed, is running, or is next. A failure wins."""
    for stage in stages:
        if stage["state"] == "failed":
            return stage["kind"]
    for stage in stages:
        if stage["state"] == "cancelled":
            return stage["kind"]
    for stage in stages:
        if stage["state"] == "running":
            return stage["kind"]
    for stage in stages:
        if stage["state"] not in ("done", "failed", "cancelled"):
            return stage["kind"]
    return "done" if stages else ""


def _log_ids(manager, job_id: str) -> list[str]:
    item = queue.job(manager, job_id) or store.read(manager, job_id)
    if item is not None and item.kind is Kind.GEN:
        return [step["job"] for step in item.plan if step["job"]]
    return [job_id]
