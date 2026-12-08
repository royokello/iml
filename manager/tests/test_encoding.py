"""Tests for the shared encoders and their caches."""

from __future__ import annotations

import os
import threading
import time
import unittest

from manager import encoding
from manager.tests.fakes import ManagerTestCase


class EncodingTests(ManagerTestCase):
    def test_text_cache_hit_skips_call(self):
        manager, _ = self.make()
        calls = []
        encoding.attach(
            manager,
            lambda prompt, max_length: calls.append(prompt) or {"prompt": prompt},
            None,
            None,
        )
        first = encoding.text_encoder_service(manager, "a cat")
        second = encoding.text_encoder_service(manager, "a cat")
        self.assertIs(first, second)
        self.assertEqual(calls, ["a cat"])
        self.assertEqual(encoding.cache_info(manager)["text"], (1, 1))

    def test_text_cache_key_includes_max_length(self):
        manager, _ = self.make()
        calls = []
        encoding.attach(
            manager,
            lambda prompt, max_length: calls.append(max_length) or max_length,
            None,
            None,
        )
        encoding.text_encoder_service(manager, "a cat", 77)
        encoding.text_encoder_service(manager, "a cat", 512)
        self.assertEqual(calls, [77, 512])

    def test_image_cache_key_includes_mtime(self):
        manager, _ = self.make()
        path = self.root / "a.png"
        path.write_bytes(b"x")
        calls = []
        encoding.attach(
            manager,
            None,
            lambda p, ref_size: calls.append(p) or ("tokens", 1, 1),
            None,
        )
        encoding.vae_encoder_service(manager, path, 512)
        encoding.vae_encoder_service(manager, path, 512)
        self.assertEqual(len(calls), 1)
        os.utime(path, ns=(0, path.stat().st_mtime_ns + 1_000_000))
        encoding.vae_encoder_service(manager, path, 512)
        self.assertEqual(len(calls), 2)

    def test_decode_is_not_cached(self):
        manager, _ = self.make()
        calls = []
        encoding.attach(manager, None, None, lambda tokens, height, width: calls.append(tokens))
        encoding.vae_decoder_service(manager, "x", 64, 64)
        encoding.vae_decoder_service(manager, "x", 64, 64)
        self.assertEqual(len(calls), 2)

    def test_cache_evicts_lru(self):
        manager, _ = self.make(cache_size=2)
        calls = []
        encoding.attach(
            manager,
            lambda prompt, max_length: calls.append(prompt) or prompt,
            None,
            None,
        )
        for prompt in ("a", "b", "c", "a"):
            encoding.text_encoder_service(manager, prompt)
        self.assertEqual(calls, ["a", "b", "c", "a"])

    def test_text_encode_calls_are_serial(self):
        manager, _ = self.make()
        active = [0]
        peak = [0]

        def encode(prompt, max_length):
            active[0] += 1
            peak[0] = max(peak[0], active[0])
            time.sleep(0.05)
            active[0] -= 1
            return prompt

        encoding.attach(manager, encode, None, None)
        threads = [
            threading.Thread(target=encoding.text_encoder_service, args=(manager, f"p{index}"))
            for index in range(2)
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(peak[0], 1)
