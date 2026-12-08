"""Identity decision: cosine matching with threshold + margin (open-set aware).

This is our own decision logic - the part the assignment requires to be ours:
- threshold     rejects strangers instead of forcing the nearest identity
- margin        rejects ambiguous ties (two students with similar faces)
- both numbers are tuned from measured FAR/FRR, not defaults
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class GalleryEntry:
    student_id: int
    name: str
    embedding: np.ndarray


@dataclass
class MatchDecision:
    decision: str  # match | unknown | ambiguous
    student_id: int | None
    name: str | None
    best_score: float
    second_score: float
    margin: float
    reason: str = ""  # ok | below_threshold | small_margin | empty_gallery


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


def match_embedding(
    emb: np.ndarray,
    gallery: list[GalleryEntry],
    threshold: float,
    margin: float,
) -> MatchDecision:
    if not gallery:
        return MatchDecision("unknown", None, None, 0.0, 0.0, 0.0, "empty_gallery")

    # Score per student = best template. Prevents one student's multiple
    # templates from occupying both 1st and 2nd place in the margin check.
    per_student: dict[int, tuple[float, str]] = {}
    for g in gallery:
        s = cosine(emb, g.embedding)
        cur = per_student.get(g.student_id)
        if cur is None or s > cur[0]:
            per_student[g.student_id] = (s, g.name)

    ranked = sorted(per_student.items(), key=lambda kv: kv[1][0], reverse=True)
    best_id, (best_score, best_name) = ranked[0]
    second_score = ranked[1][1][0] if len(ranked) > 1 else 0.0
    gap = best_score - second_score

    if best_score < threshold:
        return MatchDecision("unknown", None, None, best_score, second_score, gap, "below_threshold")
    if gap < margin:
        return MatchDecision("ambiguous", best_id, best_name, best_score, second_score, gap, "small_margin")
    return MatchDecision("match", best_id, best_name, best_score, second_score, gap, "ok")
