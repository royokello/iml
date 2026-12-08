"""Tests for the per-reference drop schedule of Flux 3 denoise."""

from __future__ import annotations

import unittest

try:
    import torch
except ImportError:  # pragma: no cover - the torch-free environment
    torch = None

if torch is not None:
    from flux3.inputs import select_references


def _tokens(rows: int, fill: float) -> "torch.Tensor":
    return torch.full((rows, 128), fill)


def _ids(rows: int, layer: float) -> "torch.Tensor":
    return torch.full((rows, 4), layer)


@unittest.skipIf(torch is None, "torch is not installed")
class SelectReferencesTest(unittest.TestCase):
    def test_zero_keeps_every_reference(self):
        tokens = [_tokens(2, 1.0), _tokens(3, 2.0)]
        ids = [_ids(2, -1.0), _ids(3, -2.0)]
        got_tokens, got_ids = select_references(tokens, ids, [0, 0], 5)
        self.assertEqual(tuple(got_tokens.shape), (5, 128))
        self.assertEqual(tuple(got_ids.shape), (5, 4))
        self.assertEqual(float(got_tokens[0, 0]), 1.0)
        self.assertEqual(float(got_tokens[2, 0]), 2.0)

    def test_reference_drops_at_its_step(self):
        tokens = [_tokens(2, 1.0), _tokens(3, 2.0)]
        ids = [_ids(2, -1.0), _ids(3, -2.0)]
        before, _ = select_references(tokens, ids, [0, 4], 3)
        after, _ = select_references(tokens, ids, [0, 4], 4)
        self.assertEqual(tuple(before.shape), (5, 128))
        self.assertEqual(tuple(after.shape), (2, 128))
        self.assertEqual(float(after[0, 0]), 1.0)

    def test_all_dropped_returns_none(self):
        tokens = [_tokens(2, 1.0), _tokens(3, 2.0)]
        ids = [_ids(2, -1.0), _ids(3, -2.0)]
        self.assertEqual(select_references(tokens, ids, [2, 2], 2), (None, None))

    def test_drop_past_the_last_step_keeps_the_reference(self):
        tokens = [_tokens(2, 1.0)]
        ids = [_ids(2, -1.0)]
        got, _ = select_references(tokens, ids, [99], 7)
        self.assertEqual(tuple(got.shape), (2, 128))


class ParseRefDropTest(unittest.TestCase):
    def test_parses_a_list(self):
        from flux3.gen import _parse_ref_drop

        self.assertEqual(_parse_ref_drop("0,4"), [0, 4])
        self.assertIsNone(_parse_ref_drop(None))

    def test_rejects_bad_values(self):
        from flux3.gen import _parse_ref_drop

        with self.assertRaises(SystemExit):
            _parse_ref_drop("0,x")
        with self.assertRaises(SystemExit):
            _parse_ref_drop("-1,4")
        with self.assertRaises(SystemExit):
            _parse_ref_drop(" , ")


if __name__ == "__main__":
    unittest.main()
