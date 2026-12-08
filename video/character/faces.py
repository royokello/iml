from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from video.character.match import Box

DEFAULT_DETECT_SCORE = 0.8
DEFAULT_THRESHOLD = 0.40

__all__ = [
    "DEFAULT_DETECT_SCORE",
    "DEFAULT_THRESHOLD",
    "DetectedFace",
    "FaceAssignment",
    "assign_faces",
    "match_embedding",
]


@dataclass(frozen=True)
class DetectedFace:
    """One detected face and its identity embedding."""

    box: Box
    embedding: np.ndarray


@dataclass(frozen=True)
class FaceAssignment:
    """One face matched to one character."""

    character: str
    score: float
    margin: float
    box: Box


def _normalize(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    if norm <= 0.0:
        return vector.astype(np.float32)
    return (vector / norm).astype(np.float32)


def match_embedding(
    embedding: np.ndarray,
    references: dict[str, list[np.ndarray]],
) -> dict[str, float]:
    """Score one face against every character.

    Args:
        embedding: Face embedding, any scale.
        references: One or more embeddings per character.

    Returns:
        Cosine similarity per character, using that character's best match.
    """
    probe = _normalize(np.asarray(embedding, dtype=np.float32))
    scores: dict[str, float] = {}
    for name, vectors in references.items():
        best = -1.0
        for vector in vectors:
            candidate = _normalize(np.asarray(vector, dtype=np.float32))
            best = max(best, float(probe @ candidate))
        scores[name] = best
    return scores


def assign_faces(
    faces: Sequence[DetectedFace],
    references: dict[str, list[np.ndarray]],
    threshold: float,
) -> list[FaceAssignment]:
    """Assign each face to its best character above the threshold.

    Args:
        faces: Faces detected in one frame.
        references: One or more embeddings per character.
        threshold: Minimum cosine similarity to accept a character.

    Returns:
        One assignment per accepted face, in detection order.
    """
    assignments: list[FaceAssignment] = []
    for face in faces:
        scores = match_embedding(face.embedding, references)
        if not scores:
            continue
        ordered = sorted(scores.items(), key=lambda item: item[1], reverse=True)
        name, best = ordered[0]
        margin = best - ordered[1][1] if len(ordered) > 1 else best
        if best < threshold:
            continue
        assignments.append(
            FaceAssignment(
                character=name,
                score=float(best),
                margin=float(margin),
                box=face.box,
            )
        )
    return assignments


class FaceDetector:
    """YuNet face detection plus SFace embeddings, through OpenCV."""

    def __init__(
        self,
        models_dir: Path,
        *,
        detect_score: float = DEFAULT_DETECT_SCORE,
        min_face: int = 48,
    ) -> None:
        import cv2

        detector_path = models_dir / "face_detection_yunet_2023mar.onnx"
        recognizer_path = models_dir / "face_recognition_sface_2021dec.onnx"
        if not detector_path.is_file():
            raise ValueError(f"face detector model not found: {detector_path}")
        if not recognizer_path.is_file():
            raise ValueError(f"face recognizer model not found: {recognizer_path}")
        self._cv2 = cv2
        self._detector = cv2.FaceDetectorYN.create(
            str(detector_path), "", (320, 320), detect_score, 0.3, 5000
        )
        self._recognizer = cv2.FaceRecognizerSF.create(str(recognizer_path), "")
        self._min_face = min_face

    @property
    def min_face(self) -> int:
        return self._min_face

    def detect(self, image: object) -> list[DetectedFace]:
        """Detect faces and embed them.

        Args:
            image: A PIL RGB image.

        Returns:
            The detected faces with clamped boxes and normalized embeddings.
        """
        cv2 = self._cv2
        rgb = np.asarray(image.convert("RGB"))
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        height, width = bgr.shape[:2]
        self._detector.setInputSize((width, height))
        _, rows = self._detector.detect(bgr)
        if rows is None:
            return []

        faces: list[DetectedFace] = []
        for row in rows:
            x, y, w, h = (float(value) for value in row[:4])
            if min(w, h) < self._min_face:
                continue
            aligned = self._recognizer.alignCrop(bgr, row)
            feature = self._recognizer.feature(aligned)
            box = Box(
                x0=max(0, int(round(x))),
                y0=max(0, int(round(y))),
                x1=min(width, int(round(x + w))),
                y1=min(height, int(round(y + h))),
            )
            faces.append(
                DetectedFace(
                    box=box,
                    embedding=_normalize(np.asarray(feature, dtype=np.float32).reshape(-1)),
                )
            )
        return faces
