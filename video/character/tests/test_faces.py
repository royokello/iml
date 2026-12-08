# video/character/tests/test_faces.py
import unittest

import numpy as np

from video.character.faces import DetectedFace, assign_faces, match_embedding
from video.character.match import Box


def _face(x: int, embedding: list[float]) -> DetectedFace:
    return DetectedFace(
        box=Box(x, 0, x + 50, 50),
        embedding=np.array(embedding, dtype=np.float32),
    )


class MatchEmbeddingTest(unittest.TestCase):
    def test_takes_the_best_reference_per_character(self):
        scores = match_embedding(
            np.array([1.0, 0.0]),
            {"a": [np.array([0.0, 1.0]), np.array([1.0, 0.0])], "b": [np.array([0.0, 1.0])]},
        )
        self.assertAlmostEqual(scores["a"], 1.0, places=6)
        self.assertAlmostEqual(scores["b"], 0.0, places=6)


class AssignFacesTest(unittest.TestCase):
    def test_assigns_each_face_to_its_character(self):
        result = assign_faces(
            [_face(0, [1.0, 0.0]), _face(100, [0.0, 1.0])],
            {"a": [np.array([1.0, 0.0])], "b": [np.array([0.0, 1.0])]},
            threshold=0.5,
        )
        self.assertEqual([item.character for item in result], ["a", "b"])

    def test_rejects_below_threshold(self):
        result = assign_faces(
            [_face(0, [0.6, 0.8])],
            {"a": [np.array([1.0, 0.0])]},
            threshold=0.9,
        )
        self.assertEqual(result, [])

    def test_margin_uses_the_second_character(self):
        result = assign_faces(
            [_face(0, [1.0, 0.0])],
            {"a": [np.array([1.0, 0.0])], "b": [np.array([0.8, 0.6])]},
            threshold=0.5,
        )
        self.assertEqual(result[0].character, "a")
        self.assertAlmostEqual(result[0].margin, 0.2, places=6)

    def test_no_characters_gives_nothing(self):
        self.assertEqual(assign_faces([_face(0, [1.0, 0.0])], {}, threshold=0.0), [])
