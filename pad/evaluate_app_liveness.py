#!/usr/bin/env python3
"""Score the attendance app's liveness CNN (CASIA-FASD + LFW trained) on the
same Axon sample videos, for comparison with the SIW-trained PAD model.

The CNN outputs P(real); a score < 0.5 means 'flagged as spoof'.
"""
import argparse
import json
import os

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image

from extract_screen_frames import make_detector

IMG_EXT = (".jpg", ".jpeg", ".png")


def build_spoof_net():
    return nn.Sequential(
        nn.Conv2d(3, 32, 3, stride=2, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
        nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(128, 1), nn.Sigmoid(),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="/home/llm/notebooks/pad/liveness_cnn.pt")
    ap.add_argument("--video-dir", default="/home/llm/notebooks/pad/data/raw/liveness_5k_sample/Axon Labs Replay Display sample/Screen")
    ap.add_argument("--real-dir", default="/home/llm/notebooks/pad/data/raw/liveness_5k_sample/Axon Labs Replay Display sample/Real")
    ap.add_argument("--detector", default="/home/llm/notebooks/pad/yunet.onnx")
    ap.add_argument("--every", type=int, default=10)
    ap.add_argument("--out", default="/home/llm/notebooks/pad/runs/app_liveness_external.json")
    args = ap.parse_args()

    model = build_spoof_net()
    model.load_state_dict(torch.load(args.weights, map_location="cpu", weights_only=True))
    model.eval()
    detect = make_detector(args.detector)

    def score(crops):
        if not crops:
            return []
        batch = torch.stack([
            torch.from_numpy(np.asarray(Image.fromarray(cv2.cvtColor(c, cv2.COLOR_BGR2RGB)).resize((80, 80)), dtype=np.float32))
            .permute(2, 0, 1) / 255.0 for c in crops
        ])
        with torch.no_grad():
            return model(batch).squeeze(1).tolist()

    results = {"videos": [], "reals": []}
    for name in sorted(os.listdir(args.video_dir)):
        if not name.lower().endswith((".mp4", ".mov", ".avi", ".mkv")):
            continue
        cap = cv2.VideoCapture(os.path.join(args.video_dir, name))
        i, crops, seen = 0, [], 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if i % args.every == 0:
                seen += 1
                c = detect(frame)
                if c is not None:
                    crops.append(c)
            i += 1
        cap.release()
        probs = score(crops)
        entry = {"file": name, "frames_sampled": seen, "faces_found": len(crops),
                 "real_prob_mean": round(float(np.mean(probs)), 4) if probs else None,
                 "frames_flagged_spoof": round(float(np.mean(np.array(probs) < 0.5)), 4) if probs else None}
        results["videos"].append(entry)
        print(entry)

    for name in sorted(os.listdir(args.real_dir)):
        if not name.lower().endswith(IMG_EXT):
            continue
        frame = cv2.imread(os.path.join(args.real_dir, name))
        c = detect(frame) if frame is not None else None
        probs = score([c]) if c is not None else []
        entry = {"file": name, "real_prob": round(float(probs[0]), 4) if probs else None}
        results["reals"].append(entry)
        print(entry)

    with open(args.out, "w") as f:
        json.dump(results, f, indent=1)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
