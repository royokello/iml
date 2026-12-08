# video/character/tests/test_frames.py
import sys
import types
import unittest
from pathlib import Path

import numpy as np

from video.character.frames import iter_frames, target_indices


class TargetIndicesTest(unittest.TestCase):
    def test_two_fps_from_thirty_fps(self):
        indices = target_indices(300, source_fps=30.0, target_fps=2.0)
        self.assertEqual(len(indices), 20)
        self.assertEqual(indices[0], 0)
        self.assertEqual(indices[-1], 285)
        self.assertEqual(indices[1], 15)

    def test_target_above_source_keeps_each_frame_once(self):
        self.assertEqual(
            target_indices(30, source_fps=30.0, target_fps=60.0),
            list(range(30)),
        )

    def test_empty_video_returns_no_indices(self):
        self.assertEqual(target_indices(0, source_fps=30.0, target_fps=2.0), [])

    def test_non_positive_fps_raises(self):
        with self.assertRaises(ValueError):
            target_indices(10, source_fps=30.0, target_fps=0.0)
        with self.assertRaises(ValueError):
            target_indices(10, source_fps=0.0, target_fps=2.0)


class _FakeCapture:
    def __init__(self, total, fps, frame_count):
        self.total = total
        self.fps = fps
        self.frame_count = frame_count
        self.position = 0

    def isOpened(self):
        return True

    def get(self, prop):
        if prop == 5:
            return self.fps
        if prop == 7:
            return self.total
        return 0

    def grab(self):
        if self.position >= self.frame_count:
            return False
        self.position += 1
        return True

    def read(self):
        if self.position >= self.frame_count:
            return False, None
        self.position += 1
        return True, np.zeros((4, 4, 3), dtype=np.uint8)

    def release(self):
        return None


class IterFramesTest(unittest.TestCase):
    def _install_stub(self, total, frame_count):
        module = types.ModuleType("cv2")
        module.CAP_PROP_FPS = 5
        module.CAP_PROP_FRAME_COUNT = 7
        module.COLOR_BGR2RGB = 4
        module.cvtColor = lambda frame, code: frame[:, :, ::-1]
        capture = _FakeCapture(total, 30.0, frame_count)
        module.VideoCapture = lambda path: capture
        self._previous = sys.modules.get("cv2")
        sys.modules["cv2"] = module

    def tearDown(self):
        if self._previous is None:
            sys.modules.pop("cv2", None)
        else:
            sys.modules["cv2"] = self._previous

    def test_known_frame_count_skips_to_the_grid(self):
        self._install_stub(total=10, frame_count=10)
        indices = [frame.index for frame in iter_frames(Path("clip.mp4"), 10.0)]
        self.assertEqual(indices, [0, 3, 6, 9])

    def test_missing_frame_count_samples_on_the_fly(self):
        self._install_stub(total=0, frame_count=10)
        indices = [frame.index for frame in iter_frames(Path("clip.mp4"), 10.0)]
        self.assertEqual(indices, [0, 3, 6, 9])
