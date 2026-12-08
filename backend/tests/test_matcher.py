"""Unit tests for the open-set matcher (ported from the Dec 6 legacy suite)."""
import numpy as np

from app.pipeline.matcher import GalleryEntry, cosine, match_embedding


def unit(v):
    v = np.asarray(v, dtype=np.float32)
    return v / np.linalg.norm(v)


def entry(sid, name, v):
    return GalleryEntry(sid, name, unit(v))


def test_cosine_identity_and_orthogonal():
    assert cosine(unit([1, 0]), unit([1, 0])) == 1.0
    assert abs(cosine(unit([1, 0]), unit([0, 1]))) < 1e-6


def test_multiple_templates_of_one_student_do_not_cause_ambiguity():
    gallery = [
        entry(1, "A", [1, 0, 0]),
        entry(1, "A", [0.9, 0.1, 0]),
        entry(2, "B", [0, 1, 0]),
    ]
    d = match_embedding(unit([1, 0, 0]), gallery, threshold=0.6, margin=0.1)
    assert d.decision == "match"
    assert d.student_id == 1


def test_match_accepts_clear_winner():
    gallery = [entry(1, "A", [1, 0, 0]), entry(2, "B", [0, 1, 0])]
    d = match_embedding(unit([0.95, 0.05, 0]), gallery, threshold=0.6, margin=0.1)
    assert d.decision == "match"
    assert d.student_id == 1
    assert d.reason == "ok"


def test_match_rejects_below_threshold():
    gallery = [entry(1, "A", [1, 0, 0])]
    d = match_embedding(unit([0, 1, 0]), gallery, threshold=0.6, margin=0.1)
    assert d.decision == "unknown"
    assert d.reason == "below_threshold"


def test_match_rejects_ambiguous():
    gallery = [entry(1, "A", [1, 0, 0]), entry(2, "B", [0.99, 0.01, 0])]
    d = match_embedding(unit([1, 0, 0]), gallery, threshold=0.6, margin=0.1)
    assert d.decision == "ambiguous"
    assert d.reason == "small_margin"


def test_empty_gallery_is_unknown():
    d = match_embedding(unit([1, 0]), [], threshold=0.6, margin=0.1)
    assert d.decision == "unknown"
    assert d.reason == "empty_gallery"
