"""Open-set face matching: cosine similarity + threshold + margin rejection.

This is deliberately our own decision logic (not a library call):
a face is accepted only when it is both *similar enough* to the best
identity and *clearly better* than the runner-up.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class GalleryEntry:
    student_id: int
    vector: np.ndarray


@dataclass(frozen=True)
class MatchResult:
    student_id: int | None
    score: float
    margin: float
    decision: str  # "match" | "unknown" | "ambiguous"
    reason: str | None = None


def l2_normalize(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float32).flatten()
    n = float(np.linalg.norm(v))
    return v / n if n > 0 else v


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    a, b = l2_normalize(a), l2_normalize(b)
    return float(np.clip(np.dot(a, b), -1.0, 1.0))


def scores_per_student(query: np.ndarray, gallery: list[GalleryEntry]) -> dict[int, float]:
    """Best similarity per identity (a student may have several enrollment vectors)."""
    best: dict[int, float] = {}
    for entry in gallery:
        s = cosine(query, entry.vector)
        if entry.student_id not in best or s > best[entry.student_id]:
            best[entry.student_id] = s
    return best


def match_embedding(
    query: np.ndarray,
    gallery: list[GalleryEntry],
    threshold: float,
    margin_threshold: float,
) -> MatchResult:
    per_student = scores_per_student(query, gallery)
    if not per_student:
        return MatchResult(None, 0.0, 0.0, "unknown", "empty_gallery")

    ranked = sorted(per_student.items(), key=lambda kv: kv[1], reverse=True)
    best_id, best_score = ranked[0]
    second_score = ranked[1][1] if len(ranked) > 1 else 0.0
    margin = best_score - second_score

    if best_score < threshold:
        return MatchResult(None, best_score, margin, "unknown", "below_threshold")
    if len(ranked) > 1 and margin < margin_threshold:
        return MatchResult(None, best_score, margin, "ambiguous", "small_margin")
    return MatchResult(best_id, best_score, margin, "match", None)
