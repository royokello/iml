"""Serve the shared instrument-sheet assets to every Flask app."""

from __future__ import annotations

from pathlib import Path

from flask import send_from_directory

STATIC = Path(__file__).parent / "static"


def mount(app) -> None:
    """Add the shared asset route to one Flask app."""

    @app.route("/sheet/<path:name>")
    def sheet_asset(name: str):
        return send_from_directory(STATIC, name)
