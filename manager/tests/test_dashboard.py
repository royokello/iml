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
