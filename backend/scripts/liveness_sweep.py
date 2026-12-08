"""Liveness threshold sweep: APCER vs BPCER for both strategies.

Runs only the liveness check (no recognition) over:
    data/eval/spoof/<attack>/*.jpg   -> attack presentations
    data/eval/genuine/<name>/*.jpg   -> bona fide presentations

Prints a table per strategy and saves raw scores to reports/liveness.json.

Usage:
    python scripts/liveness_sweep.py --data ../data/eval --out ../reports/liveness.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.pipeline.engine import AttendanceEngine

IMG_EXTS = {".jpg", ".jpeg", ".png"}
THRESHOLDS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


def iter_images(folder: Path):
    for p in sorted(folder.rglob("*")):
        if p.is_file() and p.suffix.lower() in IMG_EXTS:
            yield p


def scores_for(engine, image_path: Path, bbox=None):
    img = np.asarray(Image.open(image_path).convert("RGB"))
    if bbox is None:
        dets = engine.detector.detect(img)
        if not dets:
            return None
        x1, y1, x2, y2 = max(dets, key=lambda d: (d.bbox[2] - d.bbox[0]) * (d.bbox[3] - d.bbox[1])).bbox
    else:
        x1, y1, x2, y2 = bbox
    # same 20% padding used when the liveness CNN was trained
    h, w = img.shape[:2]
    px, py = int((x2 - x1) * 0.2), int((y2 - y1) * 0.2)
    x1, y1 = max(0, x1 - px), max(0, y1 - py)
    x2, y2 = min(w, x2 + px), min(h, y2 + py)
    crop = img[y1:y2, x1:x2]
    if not crop.size:
        return None
    r = engine.liveness.check(crop)
    return r.texture_score, r.cnn_score


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../data/eval")
    ap.add_argument("--out", default="../reports/liveness.json")
    args = ap.parse_args()
    root = Path(args.data)

    engine = AttendanceEngine.instance()
    report: dict = {"scores": {"spoof": {}, "bona_fide": {}}}

    for attack_dir in sorted(p for p in (root / "spoof").glob("*") if p.is_dir()):
        tex, cnn = [], []
        for p in iter_images(attack_dir):
            s = scores_for(engine, p)
            if s is None:
                continue
            if s[0] is not None:
                tex.append(s[0])
            if s[1] is not None:
                cnn.append(s[1])
        report["scores"]["spoof"][attack_dir.name] = {"texture": tex, "cnn": cnn}

    tex, cnn = [], []
    for p in iter_images(root / "genuine"):
        s = scores_for(engine, p)
        if s is None:
            continue
        if s[0] is not None:
            tex.append(s[0])
        if s[1] is not None:
            cnn.append(s[1])
    report["scores"]["bona_fide"] = {"texture": tex, "cnn": cnn}

    # ── Table ────────────────────────────────────────────────────────────
    genuine = report["scores"]["bona_fide"]
    for strategy in ("texture", "cnn"):
        g = np.array(genuine[strategy])
        if g.size == 0:
            print(f"{strategy}: no scores")
            continue
        print(f"\n{strategy.upper()} (bona fide n={g.size})")
        print("  attack       thr   APCER   BPCER")
        for attack, d in report["scores"]["spoof"].items():
            s = np.array(d[strategy])
            if s.size == 0:
                continue
            for t in THRESHOLDS:
                apcer = float((s >= t).mean())
                bpcer = float((g < t).mean())
                if t in (0.3, 0.5, 0.7):
                    print(f"  {attack:<11} {t:.1f}   {apcer:.3f}   {bpcer:.3f}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(f"\nraw scores saved -> {out}")


if __name__ == "__main__":
    main()
