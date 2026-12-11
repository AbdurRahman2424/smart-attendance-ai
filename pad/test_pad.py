"""Fast checks for the PAD split and metric code.

Run from the repo root:
    backend/.venv/bin/python -m pytest pad/test_pad.py -q
"""
import csv
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

PAD = Path(__file__).resolve().parent
sys.path.insert(0, str(PAD))


def _make_tree(root, spoof_subjects=8, real_subjects=12, frames=3):
    """Tiny SIW-like tree: subject 000.. has real frames, first N also spoof."""
    for i in range(spoof_subjects + real_subjects):
        subj = f"{i:03d}"
        dirs = [("real", "live")]
        if i < spoof_subjects:
            dirs.append(("spoof", "spoof"))
        for kind, prefix in dirs:
            d = root / "train" / kind
            d.mkdir(parents=True, exist_ok=True)
            for j in range(frames):
                Image.new("RGB", (8, 8), (i * 7 % 255, j * 40 % 255, 100)).save(
                    d / f"{prefix}_{subj}-1-1-1-1_{j}.jpg")


def _run_prepare(root, out):
    subprocess.run([sys.executable, str(PAD / "prepare.py"), "--root", str(root),
                    "--out-dir", str(out), "--min-side", "4", "--seed", "7"],
                   check=True, capture_output=True, text=True)
    with open(out / "manifest.csv") as f:
        return list(csv.DictReader(f))


def test_subject_split_has_no_leakage_and_is_deterministic(tmp_path):
    _make_tree(tmp_path / "raw")
    rows = _run_prepare(tmp_path / "raw", tmp_path / "out1")
    subject_splits = {}
    for r in rows:
        subject_splits.setdefault(r["subject"], set()).add(r["split"])
    assert all(len(s) == 1 for s in subject_splits.values()), subject_splits
    splits = {r["split"] for r in rows}
    assert splits == {"train", "val", "test"}
    for split in splits:
        labels = {r["label"] for r in rows if r["split"] == split}
        assert labels == {"real", "spoof"}, (split, labels)

    rows2 = _run_prepare(tmp_path / "raw", tmp_path / "out2")
    assert rows == rows2


def test_metrics_perfect_separation():
    import evaluate
    y = np.array([0, 0, 1, 1])
    s = np.array([0.1, 0.2, 0.8, 0.9])
    m = evaluate.metrics_at(y, s, 0.5)
    assert m["acer"] == 0.0
    assert m["accuracy"] == 1.0
    assert m["apcer"] == 0.0 and m["bpcer"] == 0.0
    _, _, _, auc = evaluate.roc_curve(y, s)
    assert auc == pytest.approx(1.0)


def test_roc_reversed_scores():
    import evaluate
    y = np.array([0, 0, 1, 1])
    s = np.array([0.9, 0.8, 0.2, 0.1])
    _, _, _, auc = evaluate.roc_curve(y, s)
    assert auc == pytest.approx(0.0)


def test_calibration_finds_separating_threshold():
    import evaluate
    y = np.array([0, 0, 1, 1])
    s = np.array([0.1, 0.3, 0.6, 0.9])
    thr, acer = evaluate.calibrate(y, s)
    assert acer == 0.0
    assert 0.3 < thr <= 0.6


def test_subject_breakdown():
    import evaluate
    rows = [{"subject": "001", "label": "real"}, {"subject": "001", "label": "spoof"}]
    out = evaluate.subject_breakdown(rows, np.array([0.1, 0.9]))
    assert out["001"]["real"] == (0.1, 1)
    assert out["001"]["spoof"] == (0.9, 1)
