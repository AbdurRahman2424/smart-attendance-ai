import numpy as np

from app.pipeline.matching import GalleryEntry, cosine, match_embedding, scores_per_student


def unit(v):
    v = np.asarray(v, dtype=np.float32)
    return v / np.linalg.norm(v)


def test_cosine_identity_and_orthogonal():
    assert cosine(unit([1, 0]), unit([1, 0])) == 1.0
    assert abs(cosine(unit([1, 0]), unit([0, 1]))) < 1e-6


def test_scores_per_student_keeps_best_vector():
    gallery = [
        GalleryEntry(1, unit([1, 0, 0])),
        GalleryEntry(1, unit([0.9, 0.1, 0])),
        GalleryEntry(2, unit([0, 1, 0])),
    ]
    scores = scores_per_student(unit([1, 0, 0]), gallery)
    assert scores[1] > scores[2]
    assert scores[1] == max(scores.values())


def test_match_accepts_clear_winner():
    gallery = [GalleryEntry(1, unit([1, 0, 0])), GalleryEntry(2, unit([0, 1, 0]))]
    result = match_embedding(unit([0.95, 0.05, 0]), gallery, threshold=0.6, margin_threshold=0.1)
    assert result.decision == "match"
    assert result.student_id == 1


def test_match_rejects_below_threshold():
    gallery = [GalleryEntry(1, unit([1, 0, 0]))]
    result = match_embedding(unit([0, 1, 0]), gallery, threshold=0.6, margin_threshold=0.1)
    assert result.decision == "unknown"
    assert result.reason == "below_threshold"


def test_match_rejects_ambiguous():
    gallery = [GalleryEntry(1, unit([1, 0, 0])), GalleryEntry(2, unit([0.99, 0.01, 0]))]
    result = match_embedding(unit([1, 0, 0]), gallery, threshold=0.6, margin_threshold=0.1)
    assert result.decision == "ambiguous"
    assert result.reason == "small_margin"


def test_empty_gallery_is_unknown():
    result = match_embedding(unit([1, 0]), [], threshold=0.6, margin_threshold=0.1)
    assert result.decision == "unknown"
    assert result.reason == "empty_gallery"
