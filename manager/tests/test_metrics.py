"""Tests for GPU metrics."""

from __future__ import annotations

import unittest

from manager import metrics
from manager.tests.fakes import FakeDevice

SMI = "0, NVIDIA H200, 1000, 20000, 50, 40, 120.5\n"


class MetricsTests(unittest.TestCase):
    def test_parse_smi(self):
        values = metrics.parse_smi(SMI)
        self.assertEqual(values["name"], "NVIDIA H200")
        self.assertEqual(values["memory_used_mb"], 1000)
        self.assertEqual(values["temperature_c"], 40)
        self.assertEqual(values["power_w"], 120.5)

    def test_parse_smi_rejects_short_line(self):
        with self.assertRaises(ValueError):
            metrics.parse_smi("0, card\n")

    def test_ring_buffer_keeps_maxlen(self):
        buffer = metrics.RingBuffer(2)
        for value in (1, 2, 3):
            buffer.append(value)
        self.assertEqual(buffer.values(), [2, 3])

    def test_sample_merges_device(self):
        device = FakeDevice(free=123)
        device.peak = 456
        values = metrics.sample(device, smi=lambda: SMI)
        self.assertEqual(values["free_bytes"], 123)
        self.assertEqual(values["peak_bytes"], 456)
        self.assertEqual(values["name"], "NVIDIA H200")

    def test_sample_survives_a_missing_smi(self):
        def broken():
            raise FileNotFoundError("nvidia-smi")

        values = metrics.sample(FakeDevice(free=1), smi=broken)
        self.assertEqual(values["free_bytes"], 1)
        self.assertNotIn("name", values)
