"""Markup checks for the pages that use the shared sheet."""

from __future__ import annotations

import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]

PAGES = {
    "image/cull/label/templates/index.html": (
        "<b>01</b> IMAGE",
        "<b>02</b> STATS",
        "<b>03</b> LABELS",
        "<b>04</b> NAV",
        "<b>05</b> FILTER",
    ),
    "image/rank/label/templates/index.html": (
        "<b>01</b> PAIR",
        "<b>02</b> LEFT",
        "<b>03</b> RIGHT",
        "<b>04</b> LABEL",
        "<b>05</b> SUMMARY",
    ),
    "image/crop/label/templates/index.html": (
        "<b>01</b> STATS",
        "<b>02</b> IMAGE",
        "<b>03</b> BOXES",
        "<b>04</b> NAV",
        "<b>05</b> CLASS",
        "<b>06</b> SAVE",
    ),
    "utils/cap/static/index.html": (
        "<b>01</b> ITEM",
        "<b>02</b> PREVIEW",
        "<b>03</b> CAPTION",
        "<b>04</b> TAGS",
        "<b>05</b> STATUS",
    ),
    "video/extract/templates/index.html": (
        "<b>01</b> SOURCE",
        "<b>02</b> PREVIEW",
        "<b>03</b> STATUS",
        "<b>04</b> SELECTION",
        "<b>05</b> GALLERY",
    ),
    "gallery/templates/index.html": (
        "<b>01</b> SOURCE",
        "<b>02</b> FILE",
        "<b>03</b> CROP",
        "<b>04</b> VIEWER",
        "<b>05</b> KEYS",
    ),
    "image/similar/templates/index.html": (
        "<b>01</b> SCAN",
        "<b>02</b> MATCH",
        "<b>03</b> SAVE",
        "<b>04</b> PROGRESS",
        "<b>05</b> GROUPS",
    ),
    "image/generate/templates/generate.html": (
        "<b>01</b> MODEL",
        "<b>02</b> IMAGE",
        "<b>03</b> LORA",
        "<b>04</b> REFERENCE",
        "<b>05</b> MEMORY",
        "<b>06</b> PROMPT",
        "<b>07</b> RUN",
        "<b>08</b> RESULT",
        "<b>09</b> HISTORY",
    ),
}


class PageTemplateTests(unittest.TestCase):
    def test_pages_link_the_shared_sheet(self):
        for path in PAGES:
            with self.subTest(page=path):
                text = (ROOT / path).read_text(encoding="utf-8")
                self.assertIn('href="/sheet/sheet.css"', text)

    def test_pages_have_no_external_assets(self):
        for path in PAGES:
            with self.subTest(page=path):
                text = (ROOT / path).read_text(encoding="utf-8")
                self.assertNotIn("http://", text)
                self.assertNotIn("https://", text)

    def test_pages_have_their_numbered_sections(self):
        for path, marks in PAGES.items():
            with self.subTest(page=path):
                text = (ROOT / path).read_text(encoding="utf-8")
                for mark in marks:
                    self.assertIn(mark, text)

    def test_generate_textareas_share_the_sheet_style(self):
        text = (ROOT / "image/generate/templates/generate.html").read_text(encoding="utf-8")
        for field in ("negative-prompt", "prompt-display"):
            with self.subTest(field=field):
                tag = re.search(r'<[^>]*id="%s"[^>]*>' % re.escape(field), text)
                self.assertIsNotNone(tag)
                self.assertIn("gen-textarea", tag.group(0))

    def test_sheet_keeps_media_above_the_grain(self):
        css = (ROOT / "utils/web/static/sheet.css").read_text(encoding="utf-8")
        self.assertRegex(css, r"img,\s*video\s*\{[^}]*z-index:\s*21")
        self.assertIn("z-index: 20", css)
