"""Detector input-resolution ablation on 4K classroom photos.

Counts detected faces vs YOLO-annotated students at several imgsz values.

Usage: python scripts/det_resolution.py --data ../mydataset --imgsz 640 960 1280
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.pipeline.detector import get_detector


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../mydataset")
    ap.add_argument("--split", default="test")
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--imgsz", type=int, nargs="+", default=[640, 960, 1280])
    args = ap.parse_args()

    root = Path(args.data)
    images = sorted((root / "images" / args.split).glob("*.jpg"))[: args.n]
    if not images:
        raise SystemExit(f"no images under {root / 'images' / args.split}")

    detector = get_detector()
    model = getattr(detector, "model", None)
    if model is None:
        raise SystemExit("mock detector active - install ultralytics and the face weights")

    for imgsz in args.imgsz:
        detected = annotated = 0
        elapsed = 0.0
        for p in images:
            img = np.asarray(Image.open(p).convert("RGB"))
            lbl = root / "labels" / args.split / (p.stem + ".txt")
            n_gt = sum(1 for line in lbl.read_text().splitlines() if line.strip())
            t0 = time.perf_counter()
            results = model(img, conf=0.5, imgsz=imgsz, verbose=False)
            elapsed += time.perf_counter() - t0
            n_det = sum(len(r.boxes) for r in results)
            detected += n_det
            annotated += n_gt
        ms = elapsed / len(images) * 1000
        print(
            f"imgsz={imgsz:<5} detected={detected:4d}  annotated={annotated:4d}  "
            f"recall~={detected / max(annotated, 1):.3f}  {ms:7.0f} ms/image  ({len(images)} images)"
        )


if __name__ == "__main__":
    main()
