#!/usr/bin/env python3
"""Leave-one-video-out screen-replay adaptation test.

For each Axon screen video:
  - train the PAD model on the SIW train split + frames from the OTHER videos
    (labelled spoof)
  - validate on the SIW val split
  - measure APCER on the held-out video and ACER on the SIW test split

The Axon public release has no subject IDs, so the split unit is the video.
This answers: can the model learn screen-replay cues at all when they are in
the training distribution, or is it only fitting SiW-specific artefacts?
"""
import argparse
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import ConcatDataset, DataLoader
from torchvision import transforms

from train import PadDataset, build_model, evaluate, load_manifest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--siw-root", default="/home/llm/notebooks/pad/data/raw/siw/SiW")
    ap.add_argument("--manifest", default="/home/llm/notebooks/pad/data/processed/manifest.csv")
    ap.add_argument("--frames-root", default="/home/llm/notebooks/pad/data/external/screen_frames")
    ap.add_argument("--frames-manifest", default="/home/llm/notebooks/pad/data/external/screen_frames/manifest.json")
    ap.add_argument("--out", default="/home/llm/notebooks/pad/runs/screen_lovo/results.json")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--freeze-until", type=int, default=7)
    ap.add_argument("--backbone", default="mobilenet_v3_small", choices=["mobilenet_v3_small", "resnet18"])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with open(args.frames_manifest) as f:
        frames = json.load(f)
    videos = sorted({r["video"] for r in frames})
    print(f"{len(videos)} screen videos, {len(frames)} frames")

    siw_train = load_manifest(args.manifest, "train")
    siw_val = load_manifest(args.manifest, "val")
    siw_test = load_manifest(args.manifest, "test")

    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(160, scale=(0.6, 1.0), ratio=(0.85, 1.15)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.2),
        transforms.RandomApply([transforms.GaussianBlur(3)], p=0.25),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    val_tf = transforms.Compose([
        transforms.Resize((160, 160)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    val_ds = PadDataset(args.siw_root, siw_val, val_tf)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers)
    test_ds = PadDataset(args.siw_root, siw_test, val_tf)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers)

    results = []
    for held_out in videos:
        t0 = time.time()
        screen_train = [{"path": r["path"], "label": "spoof", "subject": r["video"], "split": "train"}
                        for r in frames if r["video"] != held_out]
        screen_test = [r for r in frames if r["video"] == held_out]
        train_ds = ConcatDataset([
            PadDataset(args.siw_root, siw_train, train_tf),
            PadDataset(args.frames_root, screen_train, train_tf),
        ])
        n_real = sum(r["label"] == "real" for r in siw_train)
        n_spoof = len(siw_train) - n_real + len(screen_train)
        weights = torch.tensor([(n_real + n_spoof) / (2 * n_real),
                                (n_real + n_spoof) / (2 * n_spoof)], dtype=torch.float32, device=device)
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                                  num_workers=args.workers, drop_last=True)
        model, _ = build_model(args.freeze_until, backbone=args.backbone)
        model.to(device)
        trainable = [p for p in model.parameters() if p.requires_grad]
        criterion = nn.CrossEntropyLoss(weight=weights)
        optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=1e-4)
        scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

        best_acer, best_state, bad = 1.0, None, 0
        for epoch in range(1, args.epochs + 1):
            model.train()
            for x, y in train_loader:
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                    loss = criterion(model(x), y)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            val = evaluate(model, val_loader, nn.CrossEntropyLoss(), device)
            if val["acer"] < best_acer:
                best_acer, bad = val["acer"], 0
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= args.patience:
                    break

        model.load_state_dict(best_state)
        model.eval()
        held_ds = PadDataset(args.frames_root,
                             [{"path": r["path"], "label": "spoof", "subject": r["video"], "split": "test"} for r in screen_test],
                             val_tf)
        held_loader = DataLoader(held_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers)
        probs = []
        with torch.no_grad():
            for x, _ in held_loader:
                with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                    out = model(x.to(device))
                probs.append(torch.softmax(out.float(), 1)[:, 1].cpu().numpy())
        probs = np.concatenate(probs)
        test = evaluate(model, test_loader, nn.CrossEntropyLoss(), device)
        rec = {
            "held_out": held_out,
            "screen_frames": int(len(probs)),
            "screen_apcer": round(float((probs < 0.5).mean()), 4),
            "screen_prob_mean": round(float(probs.mean()), 4),
            "siw_test_acer": round(float(test["acer"]), 4),
            "siw_test_bpcer": round(float(test["bpcer"]), 4),
            "best_val_acer": round(float(best_acer), 4),
            "seconds": round(time.time() - t0, 1),
        }
        results.append(rec)
        print(rec, flush=True)

    summary = {
        "backbone": args.backbone,
        "folds": results,
        "mean_screen_apcer": round(float(np.mean([r["screen_apcer"] for r in results])), 4),
        "mean_siw_test_acer": round(float(np.mean([r["siw_test_acer"] for r in results])), 4),
        "videos_fully_flagged": int(sum(1 for r in results if r["screen_apcer"] == 0.0)),
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps({k: v for k, v in summary.items() if k != "folds"}, indent=1))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
