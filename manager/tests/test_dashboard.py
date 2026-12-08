"""Tests for the dashboard page."""

from __future__ import annotations

from manager.api import create_app
from manager.tests.fakes import ManagerTestCase


class DashboardTests(ManagerTestCase):
    def test_page_renders_the_dashboard(self):
        manager, _ = self.make()
        html = create_app(manager).test_client().get("/").get_data(as_text=True)
        self.assertIn("dashboard", html)

    def test_page_has_no_external_assets(self):
        manager, _ = self.make()
        html = create_app(manager).test_client().get("/").get_data(as_text=True)
        self.assertNotIn("http://", html)
        self.assertNotIn("https://", html)

    def test_page_links_the_shared_sheet(self):
        manager, _ = self.make()
        html = create_app(manager).test_client().get("/").get_data(as_text=True)
        self.assertIn('href="/sheet/sheet.css"', html)

    def test_shared_sheet_is_served(self):
        manager, _ = self.make()
        response = create_app(manager).test_client().get("/sheet/sheet.css")
        self.assertEqual(response.status_code, 200)
        self.assertIn(".panel-head", response.get_data(as_text=True))

    def test_page_has_no_residency_controls(self):
        manager, _ = self.make()
        html = create_app(manager).test_client().get("/").get_data(as_text=True)
        self.assertNotIn('id="resident-text_encoder"', html)
        self.assertNotIn('id="resident-vae"', html)
        self.assertIn('id="cache"', html)
        self.assertIn('id="thermal-max_temp"', html)
        self.assertIn('id="thermal-temp_poll"', html)
        self.assertIn('id="active-list"', html)
        self.assertIn("<th>#</th>", html)
        self.assertIn("<th>stage</th>", html)

    def test_page_is_an_instrument_sheet(self):
        manager, _ = self.make()
        html = create_app(manager).test_client().get("/").get_data(as_text=True)
        for marker in (
            'class="sheet"',
            'id="gpu-temp"',
            'id="gpu-util"',
            'id="gpu-vram"',
            'id="gpu-star"',
            'id="queue-counts"',
            'id="cache-chips"',
            'id="log-id"',
        ):
            self.assertIn(marker, html)

    def test_page_keeps_every_control(self):
        manager, _ = self.make()
        html = create_app(manager).test_client().get("/").get_data(as_text=True)
        for marker in (
            'id="gen-form"',
            'name="stream_denoiser"',
            'id="train-form"',
            'id="manifest-form"',
            'id="requests"',
            'id="artifact-list"',
            'id="log-text"',
        ):
            self.assertIn(marker, html)
