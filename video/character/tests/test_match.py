# video/character/tests/test_match.py
import unittest

import numpy as np

from video.character.match import (
    assign_frame,
    box_for_mask,
    choose,
    components,
    dilate,
    pooled_score,
    similarity_map,
)


class SimilarityMapTest(unittest.TestCase):
    def test_peaks_at_the_matching_patch(self):
        frame = np.eye(4, dtype=np.float32)
        reference = np.array([[0, 1, 0, 0]], dtype=np.float32)
        scores = similarity_map(frame, reference)
        self.assertEqual(scores.shape, (4,))
        self.assertEqual(int(scores.argmax()), 1)
        self.assertAlmostEqual(float(scores[1]), 1.0, places=6)

    def test_rejects_mismatched_width(self):
        with self.assertRaises(ValueError):
            similarity_map(np.eye(4, dtype=np.float32), np.ones((2, 3), dtype=np.float32))


class DilateTest(unittest.TestCase):
    def test_grows_a_single_cell_by_one_ring(self):
        mask = np.zeros((5, 5), dtype=bool)
        mask[2, 2] = True
        out = dilate(mask, 1)
        self.assertEqual(int(out.sum()), 9)
        self.assertTrue(out[1:4, 1:4].all())
        self.assertFalse(out[0, 0])


class ComponentsTest(unittest.TestCase):
    def test_diagonal_cells_are_not_connected(self):
        mask = np.zeros((4, 4), dtype=bool)
        mask[0, 0] = True
        mask[1, 1] = True
        self.assertEqual(len(components(mask, min_cells=1)), 2)

    def test_drops_regions_below_min_cells(self):
        mask = np.zeros((4, 4), dtype=bool)
        mask[0, 0] = True
        mask[0, 1] = True
        mask[3, 3] = True
        found = components(mask, min_cells=2)
        self.assertEqual(len(found), 1)
        self.assertTrue(found[0][0, 0] and found[0][0, 1])


class BoxTest(unittest.TestCase):
    def test_maps_grid_cells_to_frame_pixels(self):
        mask = np.zeros((2, 3), dtype=bool)
        mask[0, 1] = True
        box = box_for_mask(mask, frame_w=300, frame_h=200)
        self.assertEqual((box.x0, box.y0, box.x1, box.y1), (100, 0, 200, 100))

    def test_box_is_clamped_to_the_frame(self):
        mask = np.ones((2, 3), dtype=bool)
        box = box_for_mask(mask, frame_w=300, frame_h=200)
        self.assertEqual((box.x0, box.y0, box.x1, box.y1), (0, 0, 300, 200))


class PooledScoreTest(unittest.TestCase):
    def test_identical_region_scores_one(self):
        frame = np.array([[0, 1, 0], [1, 0, 0]], dtype=np.float32)
        reference = np.array([[0, 1, 0]], dtype=np.float32)
        mask = np.array([[True, False]])
        self.assertAlmostEqual(
            pooled_score(frame, reference, mask), 1.0, places=6
        )


class ChooseTest(unittest.TestCase):
    def test_returns_best_and_margin(self):
        name, best, margin = choose({"a": 0.8, "b": 0.5}, threshold=0.0)
        self.assertEqual(name, "a")
        self.assertAlmostEqual(best, 0.8)
        self.assertAlmostEqual(margin, 0.3, places=6)

    def test_returns_none_below_threshold(self):
        name, best, margin = choose({"a": 0.8, "b": 0.5}, threshold=0.9)
        self.assertIsNone(name)

    def test_handles_an_empty_score_dict(self):
        self.assertEqual(choose({}, threshold=0.0), (None, 0.0, 0.0))


class AssignFrameTest(unittest.TestCase):
    def _frame(self):
        vectors = np.zeros((9, 4), dtype=np.float32)
        for row in range(9):
            vectors[row, row % 4] = 1.0
        return vectors

    def test_two_regions_become_two_assignments(self):
        patches = np.zeros((25, 4), dtype=np.float32)
        for row in range(25):
            patches[row, row % 4] = 1.0
        heatmaps = {"a": np.zeros(25, dtype=np.float32)}
        heatmaps["a"][0] = 0.9
        heatmaps["a"][24] = 0.9
        result = assign_frame(
            heatmaps,
            patches,
            {"a": [patches]},
            frame_w=500,
            frame_h=500,
            heat=0.4,
            min_area=0.0,
            max_blobs=4,
            threshold=0.0,
        )
        self.assertEqual(len(result), 2)
        self.assertEqual({a.character for a in result}, {"a"})

    def test_touching_regions_merge_into_one(self):
        heatmaps = {"a": np.zeros(9, dtype=np.float32)}
        heatmaps["a"][4] = 0.9
        heatmaps["a"][5] = 0.9
        result = assign_frame(
            heatmaps,
            self._frame(),
            {"a": [self._frame()]},
            frame_w=300,
            frame_h=300,
            heat=0.4,
            min_area=0.0,
            max_blobs=4,
            threshold=0.0,
        )
        self.assertEqual(len(result), 1)

    def test_no_hot_region_returns_nothing(self):
        result = assign_frame(
            {"a": np.zeros(9, dtype=np.float32)},
            self._frame(),
            {"a": [self._frame()]},
            frame_w=300,
            frame_h=300,
            heat=0.4,
            min_area=0.0,
            max_blobs=4,
            threshold=0.0,
        )
        self.assertEqual(result, [])

    def test_area_filter_drops_a_single_cell(self):
        patches = np.zeros((49, 4), dtype=np.float32)
        for row in range(49):
            patches[row, row % 4] = 1.0
        heatmap = np.zeros(49, dtype=np.float32)
        heatmap[24] = 0.9
        result = assign_frame(
            {"a": heatmap},
            patches,
            {"a": [patches]},
            frame_w=700,
            frame_h=700,
            heat=0.4,
            min_area=0.2,
            max_blobs=4,
            threshold=0.0,
        )
        self.assertEqual(result, [])

    def test_max_blobs_keeps_the_largest_regions(self):
        heatmap = np.zeros(9, dtype=np.float32)
        heatmap[0:2] = 0.9
        heatmap[4] = 0.9
        heatmap[8] = 0.9
        result = assign_frame(
            {"a": heatmap},
            self._frame(),
            {"a": [self._frame()]},
            frame_w=300,
            frame_h=300,
            heat=0.4,
            min_area=0.0,
            max_blobs=1,
            threshold=0.0,
        )
        self.assertEqual(len(result), 1)

    def test_threshold_can_reject_every_region(self):
        heatmaps = {"a": np.zeros(9, dtype=np.float32)}
        heatmaps["a"][4] = 0.9
        result = assign_frame(
            heatmaps,
            self._frame(),
            {"a": [np.zeros((1, 4), dtype=np.float32) + np.array([[0, 1, 0, 0]], dtype=np.float32)]},
            frame_w=300,
            frame_h=300,
            heat=0.4,
            min_area=0.0,
            max_blobs=4,
            threshold=0.99,
        )
        self.assertEqual(result, [])
