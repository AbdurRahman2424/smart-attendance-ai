#!/usr/bin/env python3
"""Score a PAD checkpoint on a frames manifest, grouped by source video."""
import argparse
import json
import os

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from train import build_model


class FramesDataset(Dataset):
    def __init__(self, rows, root, transform):
        self.rows, self.root, self.transform = rows, root, transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        img = Image.open(os.path.join(self.root, r["path"])).convert("RGB")
        return self.transform(img), 1  # always spoof


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames-root", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--checkpoint", default="/home/llm/notebooks/pad/runs/pad_mobilenetv3/best.pt")
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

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
    with open(args.manifest) as f:
        rows = json.load(f)
    loader = DataLoader(FramesDataset(rows, args.frames_root, tf), batch_size=args.batch_size,
                        shuffle=False, num_workers=args.workers)
    probs = []
    with torch.no_grad():
        for x, _ in loader:
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                out = model(x.to(device))
            probs.append(torch.softmax(out.float(), 1)[:, 1].cpu().numpy())
    probs = np.concatenate(probs)

    per_video = {}
    for r, p in zip(rows, probs):
        per_video.setdefault(r["video"], []).append(float(p))
    videos = {v: {"frames": len(p), "spoof_prob_mean": round(float(np.mean(p)), 4),
                  "frames_flagged_0.5": round(float(np.mean(np.array(p) > 0.5)), 4)}
              for v, p in sorted(per_video.items())}
    result = {"frames": int(len(probs)), "apcer_0.5": round(float((probs < 0.5).mean()), 4),
              "spoof_prob_mean": round(float(probs.mean()), 4), "videos": videos,
              "videos_mostly_flagged": sum(1 for v in videos.values() if v["frames_flagged_0.5"] > 0.5),
              "videos_total": len(videos)}
    with open(args.out, "w") as f:
        json.dump(result, f, indent=1)
    for k, v in videos.items():
        print(k, v)
    print({k: result[k] for k in ("frames", "apcer_0.5", "spoof_prob_mean", "videos_mostly_flagged", "videos_total")})
    print("wrote", args.out)


if __name__ == "__main__":
    main()
