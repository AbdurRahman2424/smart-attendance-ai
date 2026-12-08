"""End-to-end per-photo pipeline and multi-photo session merge.

Flow: decode -> detect -> (pad crop) -> liveness gate -> embed -> match.
Faces that are spoof-suspect never reach the recognizer, so a phone replay of
an enrolled student cannot mark attendance.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .. import config, db
from ..crypto import decrypt_vector
from .detector import get_detector
from .embedder import get_embedder
from .liveness import LivenessChecker, LivenessResult
from .matcher import GalleryEntry, MatchDecision, match_embedding


@dataclass
class FaceOutcome:
    bbox: tuple[int, int, int, int]
    detection_confidence: float
    liveness: LivenessResult
    decision: MatchDecision


def _pad_bbox(bbox, shape, ratio: float = 0.4):
    """Expand the box so the aligner has context (tight crops break MTCNN)."""
    h, w = shape[:2]
    x1, y1, x2, y2 = bbox
    px, py = int((x2 - x1) * ratio), int((y2 - y1) * ratio)
    return max(0, x1 - px), max(0, y1 - py), min(w, x2 + px), min(h, y2 + py)


class AttendanceEngine:
    _instance: "AttendanceEngine | None" = None

    def __init__(self):
        self.detector = get_detector()
        self.embedder = get_embedder()
        self.liveness = LivenessChecker()
        self._gallery: list[GalleryEntry] | None = None

    @classmethod
    def instance(cls) -> "AttendanceEngine":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def invalidate_gallery(self) -> None:
        self._gallery = None

    def load_gallery(self) -> list[GalleryEntry]:
        if self._gallery is not None:
            return self._gallery
        entries: list[GalleryEntry] = []
        with db.get_conn() as conn:
            rows = conn.execute(
                """SELECT t.vector, s.id AS student_id, s.name
                   FROM face_templates t JOIN students s ON s.id = t.student_id
                   WHERE s.active = 1"""
            ).fetchall()
        for row in rows:
            vec = np.frombuffer(decrypt_vector(row["vector"]), dtype=np.float32).copy()
            entries.append(GalleryEntry(row["student_id"], row["name"], vec))
        self._gallery = entries
        return entries

    def embed_face(self, image_rgb: np.ndarray, bbox: tuple[int, int, int, int]) -> np.ndarray:
        """Pad the detection box (context for the aligner) and embed. Used by both
        enrollment and attendance so identical crops produce identical templates."""
        px1, py1, px2, py2 = _pad_bbox(bbox, image_rgb.shape)
        return self.embedder.embed(image_rgb[py1:py2, px1:px2])

    def process_image(self, image_rgb: np.ndarray) -> list[FaceOutcome]:
        gallery = self.load_gallery()
        outcomes: list[FaceOutcome] = []
        for det in self.detector.detect(image_rgb):
            x1, y1, x2, y2 = det.bbox
            h, w = image_rgb.shape[:2]
            x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
            if x2 <= x1 or y2 <= y1:
                continue

            lx1, ly1, lx2, ly2 = _pad_bbox((x1, y1, x2, y2), image_rgb.shape, ratio=0.2)
            liveness = self.liveness.check(image_rgb[ly1:ly2, lx1:lx2])
            if not liveness.is_live:
                outcomes.append(
                    FaceOutcome(
                        (x1, y1, x2, y2), det.confidence, liveness,
                        MatchDecision("spoof", None, None, 0.0, 0.0, 0.0),
                    )
                )
                continue

            emb = self.embed_face(image_rgb, (x1, y1, x2, y2))
            decision = match_embedding(emb, gallery, config.MATCH_THRESHOLD, config.MATCH_MARGIN)
            outcomes.append(FaceOutcome((x1, y1, x2, y2), det.confidence, liveness, decision))
        return outcomes
