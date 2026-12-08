"""Command line entry point. Run `python -m manager.main serve`."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from manager import client, joblogs, models, queue, roots, staging, store, workers
from manager.config import LIMIT_KEYS, build_governor, load_config
from manager.manager import Manager


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m manager.main")
    subparsers = parser.add_subparsers(dest="command")
    serve_parser = subparsers.add_parser("serve", help="run the manager host")
    serve_parser.add_argument(
        "--config", type=Path, help="settings file to read and write"
    )
    serve_parser.add_argument(
        "--root", type=Path, help="server root; every job path is relative to it"
    )
    serve_parser.add_argument(
        "--max-active-jobs", type=int, help="concurrent jobs; default 1"
    )
    serve_parser.add_argument(
        "--max-training-jobs", type=int, help="concurrent train jobs; 0 means no cap"
    )
    serve_parser.add_argument(
        "--max-te-jobs", type=int, help="concurrent text encoder stages; 0 means no cap"
    )
    serve_parser.add_argument(
        "--max-vae-jobs", type=int, help="concurrent VAE stages; 0 means no cap"
    )
    serve_parser.add_argument(
        "--max-denoise-jobs", type=int, help="concurrent denoise stages; 0 means no cap"
    )
    serve_parser.add_argument(
        "--cache",
        help='models to keep loaded: "te-q8, vae, base-q4-max, distill-q4-max"',
    )
    serve_parser.add_argument(
        "--max-temp",
        type=int,
        help="denoise cooldown limit in Celsius; default off",
    )
    serve_parser.add_argument(
        "--temp-poll",
        type=float,
        help="seconds between temperature reads while cooling; default 4",
    )
    client_parser = argparse.ArgumentParser(add_help=False)
    client_parser.add_argument("--config", type=Path, help="client settings file")
    client_parser.add_argument("--host", help="SSH host of the manager")
    client_parser.add_argument("--port", type=int, help="dashboard port")
    subparsers.add_parser("status", parents=[client_parser], help="show the host state")
    subparsers.add_parser("jobs", parents=[client_parser], help="list the jobs")
    cancel = subparsers.add_parser("cancel", parents=[client_parser], help="cancel a queued job")
    cancel.add_argument("job_id")
    logs = subparsers.add_parser("logs", parents=[client_parser], help="follow a job log")
    logs.add_argument("job_id")
    submit = subparsers.add_parser("submit", parents=[client_parser], help="post a job spec file")
    submit.add_argument("spec")
    watch = subparsers.add_parser(
        "watch", parents=[client_parser], help="open the tunnel and start the agent"
    )
    watch.add_argument("--local-root", type=Path, help="root of the dataset tree on this machine")
    agent = subparsers.add_parser(
        "agent", parents=[client_parser], help="run only the sync agent"
    )
    agent.add_argument("--local-root", type=Path, help="root of the dataset tree on this machine")
    push = subparsers.add_parser(
        "push", parents=[client_parser], help="copy a file into <root>/_imports"
    )
    push.add_argument("local")
    push.add_argument("name")
    pull = subparsers.add_parser(
        "pull", parents=[client_parser], help="copy a folder out of the root"
    )
    pull.add_argument("remote")
    pull.add_argument("local")
    args = parser.parse_args(argv)
    if args.command == "serve":
        return serve(
            config_path=args.config,
            root=args.root,
            max_active_jobs=args.max_active_jobs,
            max_training_jobs=args.max_training_jobs,
            max_te_jobs=args.max_te_jobs,
            max_vae_jobs=args.max_vae_jobs,
            max_denoise_jobs=args.max_denoise_jobs,
            cache=args.cache,
            max_temp=args.max_temp,
            temp_poll=args.temp_poll,
        )
    if args.command is None:
        parser.print_help()
        return 2
    return _client_command(args)


def _client_command(args) -> int:
    config = client.load_client_config(args.config)
    host = args.host or config["host"]
    port = args.port or config["port"]
    local_root = None
    if args.command in ("watch", "agent"):
        local_root = getattr(args, "local_root", None) or config.get("local_root")
        if not local_root:
            print(f"{args.command} needs --local-root", file=sys.stderr)
            return 2
    try:
        if args.command == "watch":
            threads = client.watch(host, port, local_root)
            try:
                for thread in threads:
                    thread.join()
            except KeyboardInterrupt:
                pass
            return 0
        if args.command == "agent":
            client.build_agent(host, port, local_root).run_forever()
            return 0
        if args.command == "status":
            print(json.dumps(client.get_json(host, port, "/api/state"), indent=2))
            return 0
        if args.command == "jobs":
            print(json.dumps(client.get_json(host, port, "/api/jobs"), indent=2))
            return 0
        if args.command == "cancel":
            print(client.post_json(host, port, f"/api/jobs/{args.job_id}/cancel", {}))
            return 0
        if args.command == "logs":
            client.stream_log(host, port, args.job_id)
            return 0
        if args.command == "submit":
            spec = json.loads(Path(args.spec).read_text(encoding="utf-8"))
            print(client.post_json(host, port, "/api/jobs", spec))
            return 0
        setup = client.get_json(host, port, "/api/setup")
        server_root = setup["server_root"]
        if args.command == "push":
            client.run(
                client.push_argv(Path(args.local), server_root, f"_imports/{args.name}", host)
            )
            return 0
        if args.command == "pull":
            client.run(client.pull_argv(server_root, args.remote, Path(args.local), host))
            return 0
    except OSError as error:
        print(f"cannot reach 127.0.0.1:{port}: {error}. Start `watch` first.")
        return 1
    print(f"{args.command}: not implemented")
    return 2


def serve(
    config_path: Path | None = None,
    root: Path | None = None,
    device_factory=None,
    run_server=None,
    max_active_jobs: int | None = None,
    max_training_jobs: int | None = None,
    max_te_jobs: int | None = None,
    max_vae_jobs: int | None = None,
    max_denoise_jobs: int | None = None,
    cache=None,
    max_temp: int | None = None,
    temp_poll: float | None = None,
) -> int:
    if device_factory is None:
        from manager.torch_device import TorchDevice

        device_factory = TorchDevice
    if run_server is None:
        run_server = _run_flask

    manager = Manager(load_config(config_path), None, config_path=config_path)
    overrides = {
        "max_active_jobs": max_active_jobs,
        "max_training_jobs": max_training_jobs,
        "max_te_jobs": max_te_jobs,
        "max_vae_jobs": max_vae_jobs,
        "max_denoise_jobs": max_denoise_jobs,
        "max_temp": max_temp,
        "temp_poll": temp_poll,
    }
    for name, value in overrides.items():
        if value is not None:
            manager.config[name] = value
    for name in LIMIT_KEYS:
        minimum = 1 if name == "max_active_jobs" else 0
        value = manager.config[name]
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            print(f"{name} must be an integer of at least {minimum}", file=sys.stderr)
            return 2
    limit = manager.config["max_temp"]
    if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int) or limit < 0):
        print("max_temp must be an integer of at least 0, or null", file=sys.stderr)
        return 2
    poll = manager.config["temp_poll"]
    if isinstance(poll, bool) or not isinstance(poll, (int, float)) or poll <= 0:
        print("temp_poll must be a number greater than 0", file=sys.stderr)
        return 2
    try:
        value = cache if cache is not None else manager.config.get("cache")
        manager.config["cache"] = list(models.parse_cache(value))
    except ValueError as error:
        print(str(error), file=sys.stderr)
        return 2
    if root is not None:
        try:
            roots.setup(manager, root)
        except OSError as error:
            print(f"cannot use the root: {error}", file=sys.stderr)
            return 1
    if not roots.is_set_up(manager):
        print("serve needs --root or a config file with server_root", file=sys.stderr)
        return 2
    manager.device = device_factory()
    manager.governor = build_governor(manager.config)
    _recover(manager)

    original_stdout = sys.stdout
    sys.stdout = joblogs.TaggedStdout(original_stdout, manager)
    try:
        workers.start(manager)
        run_server(manager)
    finally:
        workers.stop(manager)
        sys.stdout = original_stdout
    return 0


def _recover(manager) -> None:
    """Requeue interrupted stages, load the queue, reset turns, sweep old folders."""
    store.requeue_running(manager)
    manager.jobs = store.load(manager)
    queue.reset_turns(manager)
    staging.restore(manager)
    store.sweep(manager)


def _run_flask(manager: Manager) -> None:
    from manager.api import create_app

    app = create_app(manager)
    app.run(
        host="127.0.0.1",
        port=manager.config["port"],
        threaded=True,
        debug=False,
    )


if __name__ == "__main__":
    raise SystemExit(main())
