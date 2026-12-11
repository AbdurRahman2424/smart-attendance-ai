#!/usr/bin/env python3
"""External check: run the PAD model on Axon sample videos / photos.

Frames are sampled from each video, the largest face is cropped with a Haar
cascade, and the model's spoof probability is aggregated per video. This is a
domain-shift sanity check, not a calibrated benchmark: the Axon public release
is sample-only and has no subject IDs.
"""
import argparse
import json
import os

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from train import build_model

IMG_EXT = (".jpg", ".jpeg", ".png")


def make_detector(model_path, margin=0.25):
    """Return frame -> face crop. YuNet if the onnx model exists, else center crop."""
    if model_path and os.path.exists(model_path):
        det = cv2.FaceDetectorYN_create(model_path, "", (320, 320), 0.6, 0.3, 5000)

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

        return detect, "yunet"

    def center(frame):
        h, w = frame.shape[:2]
        s = min(h, w)
        return frame[(h - s) // 2:(h - s) // 2 + s, (w - s) // 2:(w - s) // 2 + s]

    return center, "center-crop"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="/home/llm/notebooks/pad/runs/pad_mobilenetv3/best.pt")
    ap.add_argument("--video-dir", default="/home/llm/notebooks/pad/data/raw/liveness_5k_sample/Axon Labs Replay Display sample/Screen")
    ap.add_argument("--real-dir", default="/home/llm/notebooks/pad/data/raw/liveness_5k_sample/Axon Labs Replay Display sample/Real")
    ap.add_argument("--out", default="/home/llm/notebooks/pad/runs/pad_mobilenetv3/external.json")
    ap.add_argument("--every", type=int, default=10, help="sample every Nth frame")
    ap.add_argument("--detector", default="/home/llm/notebooks/pad/yunet.onnx")
    args = ap.parse_args()
    face_crop, detector_name = make_detector(args.detector)
    print("face detector:", detector_name)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model, _ = build_model(ckpt["args"].get("freeze_until", 7), pretrained=False)
    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()
    tf = transforms.Compose([
        transforms.Resize((160, 160)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    def predict(crops):
        if not crops:
            return []
        batch = torch.stack([tf(Image.fromarray(cv2.cvtColor(c, cv2.COLOR_BGR2RGB))) for c in crops]).to(device)
        with torch.no_grad():
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                out = model(batch)
        return torch.softmax(out.float(), 1)[:, 1].cpu().numpy().tolist()

    results = {"videos": [], "reals": []}
    for name in sorted(os.listdir(args.video_dir)):
        path = os.path.join(args.video_dir, name)
        if not name.lower().endswith((".mp4", ".mov", ".avi", ".mkv")):
            continue
        cap = cv2.VideoCapture(path)
        i, crops, seen = 0, [], 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if i % args.every == 0:
                seen += 1
                c = face_crop(frame)
                if c is not None:
                    crops.append(c)
            i += 1
        cap.release()
        probs = predict(crops)
        entry = {"file": name, "frames_sampled": seen, "faces_found": len(crops),
                 "spoof_prob_mean": round(float(np.mean(probs)), 4) if probs else None,
                 "spoof_prob_median": round(float(np.median(probs)), 4) if probs else None,
                 "frames_flagged_0.5": round(float(np.mean(np.array(probs) > 0.5)), 4) if probs else None}
        results["videos"].append(entry)
        print(entry)

    if os.path.isdir(args.real_dir):
        for name in sorted(os.listdir(args.real_dir)):
            if not name.lower().endswith(IMG_EXT):
                continue
            frame = cv2.imread(os.path.join(args.real_dir, name))
            c = face_crop(frame) if frame is not None else None
            probs = predict([c]) if c is not None else []
            entry = {"file": name, "face_found": c is not None,
                     "spoof_prob": round(float(probs[0]), 4) if probs else None}
            results["reals"].append(entry)
            print(entry)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(results, f, indent=1)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
