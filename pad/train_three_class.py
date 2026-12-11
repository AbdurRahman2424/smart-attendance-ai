#!/usr/bin/env python3
"""3-class real / print / screen classifier (the spec's original formulation).

real   = SiW real frames (subject-wise train/test split)
print  = Axon print frames  (5-fold CV grouped by video)
screen = Axon screen frames

Each fold holds out 3 print + 1 screen videos and evaluates on them plus the
SiW test real frames. Note the domain shortcut: real comes from SiW, the spoof
media from Axon, so real-vs-spoof separation is easier here than in the wild.
"""
import argparse
import json
import os
import random

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import ConcatDataset, DataLoader
from torchvision import transforms

from train import PadDataset, build_model, load_manifest
from train_medium import FramesDataset, load_frames

CLASSES = ["real", "print", "screen"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--siw-root", default="/home/llm/notebooks/pad/data/raw/siw/SiW")
    ap.add_argument("--manifest", default="/home/llm/notebooks/pad/data/processed/manifest.csv")
    ap.add_argument("--print-root", default="/home/llm/notebooks/pad/data/external/print_frames")
    ap.add_argument("--print-manifest", default="/home/llm/notebooks/pad/data/external/print_frames/manifest.json")
    ap.add_argument("--screen-root", default="/home/llm/notebooks/pad/data/external/screen_frames")
    ap.add_argument("--screen-manifest", default="/home/llm/notebooks/pad/data/external/screen_frames/manifest.json")
    ap.add_argument("--out", default="/home/llm/notebooks/pad/runs/three_class/three_class_cv.json")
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

    spoof_rows = load_frames(args.print_root, args.print_manifest, 1) + \
        load_frames(args.screen_root, args.screen_manifest, 2)
    real_train = [r for r in load_manifest(args.manifest, "train") if r["label"] == "real"]
    real_test = [r for r in load_manifest(args.manifest, "test") if r["label"] == "real"]
    print_videos = sorted({r["video"] for r in spoof_rows if r["label"] == 1})
    screen_videos = sorted({r["video"] for r in spoof_rows if r["label"] == 2})
    rng = random.Random(args.seed)
    rng.shuffle(print_videos)
    rng.shuffle(screen_videos)
    per = len(print_videos) // args.folds
    groups = [{"print": print_videos[k * per:(k + 1) * per],
               "screen": screen_videos[k::args.folds]} for k in range(args.folds)]
    print(f"real train {len(real_train)}, real test {len(real_test)}, "
          f"{len(print_videos)} print / {len(screen_videos)} screen videos")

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

    cm_total = np.zeros((3, 3), dtype=int)
    folds_out = []
    for k, g in enumerate(groups):
        test_videos = set(g["print"]) | set(g["screen"])
        train_spoof = [r for r in spoof_rows if r["video"] not in test_videos]
        test_spoof = [r for r in spoof_rows if r["video"] in test_videos]
        train_ds = ConcatDataset([PadDataset(args.siw_root, real_train, train_tf),
                                  FramesDataset(train_spoof, train_tf)])
        test_ds = ConcatDataset([PadDataset(args.siw_root, real_test, eval_tf),
                                 FramesDataset(test_spoof, eval_tf)])
        counts = np.bincount([0] * len(real_train) +
                             [r["label"] for r in train_spoof], minlength=3)
        weights = torch.tensor(counts.sum() / (3 * np.maximum(counts, 1)),
                               dtype=torch.float32, device=device)
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                                  num_workers=args.workers, drop_last=True)
        test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False,
                                 num_workers=args.workers)
        model, _ = build_model(args.freeze_until, num_classes=3)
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
        ys, ps = [], []
        with torch.no_grad():
            for x, y in test_loader:
                with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                    out = model(x.to(device))
                ys.append(y.numpy())
                ps.append(torch.softmax(out.float(), 1).argmax(1).cpu().numpy())
        y_true, y_pred = np.concatenate(ys), np.concatenate(ps)
        cm = np.zeros((3, 3), dtype=int)
        for t, p in zip(y_true, y_pred):
            cm[t, p] += 1
        cm_total += cm
        rec = {"fold": k, "test_print_videos": g["print"], "test_screen_videos": g["screen"],
               "real_frames": int((y_true == 0).sum()),
               "accuracy": round(float((y_true == y_pred).mean()), 4),
               "real_recall": round(float(cm[0, 0] / max(cm[0].sum(), 1)), 4),
               "print_recall": round(float(cm[1, 1] / max(cm[1].sum(), 1)), 4),
               "screen_recall": round(float(cm[2, 2] / max(cm[2].sum(), 1)), 4)}
        folds_out.append(rec)
        print(rec, flush=True)

    summary = {
        "folds": folds_out,
        "confusion_matrix": {"rows_true": CLASSES, "cols_pred": CLASSES, "matrix": cm_total.tolist()},
        "accuracy": round(float(np.trace(cm_total) / cm_total.sum()), 4),
        "real_recall": round(float(cm_total[0, 0] / cm_total[0].sum()), 4),
        "print_recall": round(float(cm_total[1, 1] / cm_total[1].sum()), 4),
        "screen_recall": round(float(cm_total[2, 2] / cm_total[2].sum()), 4),
        "mean_fold_accuracy": round(float(np.mean([f["accuracy"] for f in folds_out])), 4),
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps({k: v for k, v in summary.items() if k != "folds"}, indent=1))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
