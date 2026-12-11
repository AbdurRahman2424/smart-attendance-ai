#!/usr/bin/env python3
"""Print vs screen medium classifier on the Axon sample frames.

5-fold cross-validation grouped by VIDEO (never by frame): each fold holds out
3 print videos + 1 screen video, trains on the other 16. This is the
"which attack medium" half of the real/print/screen spec; the binary PAD model
covers real vs attack.
"""
import argparse
import json
import os
import random

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from train import build_model

CLASSES = ["print", "screen"]


class FramesDataset(Dataset):
    def __init__(self, rows, transform):
        self.rows = rows
        self.transform = transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        img = Image.open(r["path"]).convert("RGB")
        return self.transform(img), r["label"]


def load_frames(root, manifest, label):
    with open(manifest) as f:
        data = json.load(f)
    return [{"path": os.path.join(root, r["path"]), "video": r["video"], "label": label} for r in data]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--print-root", default="/home/llm/notebooks/pad/data/external/print_frames")
    ap.add_argument("--print-manifest", default="/home/llm/notebooks/pad/data/external/print_frames/manifest.json")
    ap.add_argument("--screen-root", default="/home/llm/notebooks/pad/data/external/screen_frames")
    ap.add_argument("--screen-manifest", default="/home/llm/notebooks/pad/data/external/screen_frames/manifest.json")
    ap.add_argument("--out", default="/home/llm/notebooks/pad/runs/medium_mobilenet/medium_cv.json")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--freeze-until", type=int, default=7)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    rows = load_frames(args.print_root, args.print_manifest, 0) + \
        load_frames(args.screen_root, args.screen_manifest, 1)
    print_videos = sorted({r["video"] for r in rows if r["label"] == 0})
    screen_videos = sorted({r["video"] for r in rows if r["label"] == 1})
    rng = random.Random(args.seed)
    rng.shuffle(print_videos)
    rng.shuffle(screen_videos)
    per = len(print_videos) // args.folds
    groups = [{"print": print_videos[k * per:(k + 1) * per],
               "screen": screen_videos[k::args.folds]} for k in range(args.folds)]
    print(f"{len(rows)} frames, {len(print_videos)} print videos, {len(screen_videos)} screen videos")

    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(160, scale=(0.6, 1.0), ratio=(0.85, 1.15)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.2),
        transforms.RandomApply([transforms.GaussianBlur(3)], p=0.25),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((160, 160)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    folds_out = []
    cm_total = np.zeros((2, 2), dtype=int)
    video_total = video_correct = 0
    for k, g in enumerate(groups):
        test_videos = set(g["print"]) | set(g["screen"])
        train_rows = [r for r in rows if r["video"] not in test_videos]
        test_rows = [r for r in rows if r["video"] in test_videos]
        n_print = sum(r["label"] == 0 for r in train_rows)
        n_screen = len(train_rows) - n_print
        n = len(train_rows)
        weights = torch.tensor([n / (2 * n_print), n / (2 * n_screen)], dtype=torch.float32, device=device)

        train_loader = DataLoader(FramesDataset(train_rows, train_tf), batch_size=args.batch_size,
                                  shuffle=True, num_workers=args.workers, drop_last=True)
        test_loader = DataLoader(FramesDataset(test_rows, eval_tf), batch_size=args.batch_size,
                                 shuffle=False, num_workers=args.workers)
        model, _ = build_model(args.freeze_until)
        model.to(device)
        trainable = [p for p in model.parameters() if p.requires_grad]
        criterion = nn.CrossEntropyLoss(weight=weights)
        optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
        scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

        for epoch in range(args.epochs):
            model.train()
            for x, y in train_loader:
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                    loss = criterion(model(x), y)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            scheduler.step()

        model.eval()
        probs = []
        with torch.no_grad():
            for x, _ in test_loader:
                with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                    out = model(x.to(device))
                probs.append(torch.softmax(out.float(), 1).cpu().numpy())
        probs = np.concatenate(probs)
        y_true = np.array([r["label"] for r in test_rows])
        y_pred = probs.argmax(1)
        cm = np.zeros((2, 2), dtype=int)
        for t, p in zip(y_true, y_pred):
            cm[t, p] += 1
        cm_total += cm
        # video-level majority vote
        vids = {}
        for r, p in zip(test_rows, y_pred):
            vids.setdefault((r["video"], r["label"]), []).append(p)
        v_correct = sum(int(np.bincount(v).argmax() == lab) for (vid, lab), v in vids.items())
        video_total += len(vids)
        video_correct += v_correct
        rec = {"fold": k, "test_print_videos": g["print"], "test_screen_videos": g["screen"],
               "frames": int(len(y_true)), "frame_accuracy": round(float((y_pred == y_true).mean()), 4),
               "print_recall": round(float(cm[0, 0] / max(cm[0].sum(), 1)), 4),
               "screen_recall": round(float(cm[1, 1] / max(cm[1].sum(), 1)), 4),
               "video_level_correct": f"{v_correct}/{len(vids)}"}
        folds_out.append(rec)
        print(rec, flush=True)

    summary = {
        "frames_total": len(rows),
        "folds": folds_out,
        "confusion_matrix": {"rows_true": CLASSES, "cols_pred": CLASSES, "matrix": cm_total.tolist()},
        "frame_accuracy": round(float(np.trace(cm_total) / cm_total.sum()), 4),
        "print_recall": round(float(cm_total[0, 0] / cm_total[0].sum()), 4),
        "screen_recall": round(float(cm_total[1, 1] / cm_total[1].sum()), 4),
        "video_level_accuracy": round(video_correct / max(video_total, 1), 4),
        "video_level": f"{video_correct}/{video_total}",
        "majority_baseline": round(max(cm_total.sum(0)) / cm_total.sum(), 4),
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps(summary, indent=1))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
