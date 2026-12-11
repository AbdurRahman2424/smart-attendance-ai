#!/usr/bin/env python3
"""Extract face-cropped frames from the Axon sample videos for adaptation tests.

Each video is one "source" (no subject IDs are available), so every downstream
split is done per video, never per frame.
"""
import argparse
import json
import os

import cv2
import numpy as np


def make_detector(model_path, margin=0.25, min_score=0.6):
    det = cv2.FaceDetectorYN_create(model_path, "", (320, 320), min_score, 0.3, 5000)

    def detect(frame):
        h, w = frame.shape[:2]
        det.setInputSize((w, h))
        _, faces = det.detect(frame)
        if faces is None or len(faces) == 0:
            return None
        x, y, ww, hh = faces[np.argmax(faces[:, 2] * faces[:, 3])][:4]
        m = int(margin * max(ww, hh))
        x0, y0 = max(0, int(x) - m), max(0, int(y) - m)
        x1, y1 = min(w, int(x + ww) + m), min(h, int(y + hh) + m)
        return frame[y0:y1, x0:x1]

    return detect


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video-dir", default="/home/llm/notebooks/pad/data/raw/liveness_5k_sample/Axon Labs Replay Display sample/Screen")
    ap.add_argument("--detector", default="/home/llm/notebooks/pad/yunet.onnx")
    ap.add_argument("--out", default="/home/llm/notebooks/pad/data/external/screen_frames")
    ap.add_argument("--every", type=int, default=10)
    ap.add_argument("--min-score", type=float, default=0.6)
    args = ap.parse_args()

    detect = make_detector(args.detector, min_score=args.min_score)
    os.makedirs(args.out, exist_ok=True)
    manifest = []
    for name in sorted(os.listdir(args.video_dir)):
        if not name.lower().endswith((".mp4", ".mov", ".avi", ".mkv")):
            continue
        stem = os.path.splitext(name)[0]
        vdir = os.path.join(args.out, stem)
        os.makedirs(vdir, exist_ok=True)
        cap = cv2.VideoCapture(os.path.join(args.video_dir, name))
        i = n = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if i % args.every == 0:
                crop = detect(frame)
                if crop is not None and crop.size:
                    out = os.path.join(vdir, f"{n:04d}.jpg")
                    cv2.imwrite(out, crop)
                    manifest.append({"video": stem, "path": os.path.relpath(out, args.out)})
                    n += 1
            i += 1
        cap.release()
        print(f"{name}: saved {n} crops")
    with open(os.path.join(args.out, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1)
    print("total", len(manifest))


if __name__ == "__main__":
    main()
