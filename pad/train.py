#!/usr/bin/env python3
"""Train the PAD classifier (real vs spoof) on the subject-wise SIW split."""
import argparse
import csv
import io
import json
import os
import random
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms


class PadDataset(Dataset):
    def __init__(self, root, rows, transform):
        self.root = root
        self.rows = rows
        self.transform = transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        img = Image.open(os.path.join(self.root, r["path"])).convert("RGB")
        return self.transform(img), (0 if r["label"] == "real" else 1)


class JpegCompress:
    """Simulate recompression of a face shown on / captured from a display."""

    def __init__(self, quality=(30, 90), p=0.4):
        self.quality, self.p = quality, p

    def __call__(self, img):
        if random.random() > self.p:
            return img
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=random.randint(*self.quality))
        buf.seek(0)
        return Image.open(buf).convert("RGB")


class DownscaleUpscale:
    """Simulate the loss of detail when a face is displayed on a screen."""

    def __init__(self, scale=(0.25, 0.7), p=0.4):
        self.scale, self.p = scale, p

    def __call__(self, img):
        if random.random() > self.p:
            return img
        w, h = img.size
        f = random.uniform(*self.scale)
        small = img.resize((max(1, int(w * f)), max(1, int(h * f))), Image.BILINEAR)
        return small.resize((w, h), Image.BILINEAR)


def load_manifest(path, split):
    with open(path) as f:
        return [r for r in csv.DictReader(f) if r["split"] == split]


def build_model(freeze_until, pretrained=True, backbone="mobilenet_v3_small", num_classes=2):
    if backbone == "resnet18":
        try:
            weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
            m = models.resnet18(weights=weights)
            pretrained = weights is not None
        except Exception as e:  # offline / weight download failed
            print("pretrained weights unavailable, training from scratch:", e)
            m = models.resnet18(weights=None)
            pretrained = False
        # early layers = stem + layer1 + layer2
        for name in ("conv1", "bn1", "relu", "maxpool", "layer1", "layer2"):
            for p in getattr(m, name).parameters():
                p.requires_grad = False
        m.fc = nn.Linear(m.fc.in_features, num_classes)
        return m, pretrained

    if pretrained:
        try:
            m = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.IMAGENET1K_V1)
            pretrained = True
        except Exception as e:  # offline / weight download failed
            print("pretrained weights unavailable, training from scratch:", e)
            m = models.mobilenet_v3_small(weights=None)
            pretrained = False
    else:
        m = models.mobilenet_v3_small(weights=None)
        pretrained = False
    for p in m.features[:freeze_until].parameters():
        p.requires_grad = False
    in_features = m.classifier[3].in_features
    m.classifier[3] = nn.Linear(in_features, num_classes)
    return m, pretrained


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    loss_sum, n = 0.0, 0
    tp = tn = fp = fn = 0  # positive class = spoof
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            out = model(x)
            loss = criterion(out, y)
        loss_sum += loss.item() * y.numel()
        n += y.numel()
        pred = out.argmax(1)
        tp += int(((pred == 1) & (y == 1)).sum())
        tn += int(((pred == 0) & (y == 0)).sum())
        fp += int(((pred == 1) & (y == 0)).sum())
        fn += int(((pred == 0) & (y == 1)).sum())
    acc = (tp + tn) / max(n, 1)
    apcer = fn / max(fn + tp, 1)   # spoof accepted as real
    bpcer = fp / max(fp + tn, 1)   # real rejected as spoof
    return {"loss": loss_sum / max(n, 1), "acc": acc, "apcer": apcer, "bpcer": bpcer,
            "acer": (apcer + bpcer) / 2}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="/home/llm/notebooks/pad/data/raw/siw/SiW")
    ap.add_argument("--manifest", default="/home/llm/notebooks/pad/data/processed/manifest.csv")
    ap.add_argument("--out-dir", default="/home/llm/notebooks/pad/runs/pad_mobilenetv3")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--freeze-until", type=int, default=7)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--strong-aug", action="store_true", help="add display-capture style augmentations")
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device, torch.cuda.get_device_name(0) if device.type == "cuda" else "")

    train_rows = load_manifest(args.manifest, "train")
    val_rows = load_manifest(args.manifest, "val")
    n_real = sum(r["label"] == "real" for r in train_rows)
    n_spoof = len(train_rows) - n_real
    print(f"train {len(train_rows)} (real {n_real}, spoof {n_spoof}), val {len(val_rows)}")

    aug = [
        transforms.RandomResizedCrop(160, scale=(0.75, 1.0), ratio=(0.9, 1.1)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.15),
    ]
    if args.strong_aug:
        aug += [
            JpegCompress(),
            DownscaleUpscale(),
            transforms.RandomApply([transforms.GaussianBlur(3)], p=0.2),
            transforms.RandomGrayscale(p=0.1),
        ]
    train_tf = transforms.Compose(aug + [
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    val_tf = transforms.Compose([
        transforms.Resize((160, 160)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    train_ds = PadDataset(args.data_root, train_rows, train_tf)
    val_ds = PadDataset(args.data_root, val_rows, val_tf)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.workers, pin_memory=device.type == "cuda",
                              persistent_workers=args.workers > 0, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.workers, pin_memory=device.type == "cuda")

    model, pretrained = build_model(args.freeze_until)
    model.to(device)
    trainable = [p for p in model.parameters() if p.requires_grad]
    print(f"pretrained={pretrained} trainable params={sum(p.numel() for p in trainable):,}")

    n = n_real + n_spoof
    class_weights = torch.tensor([n / (2 * n_real), n / (2 * n_spoof)], dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    history = []
    best_acer, best_epoch, bad_epochs = 1.0, -1, 0
    ckpt_path = os.path.join(args.out_dir, "best.pt")
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        loss_sum, correct, seen = 0.0, 0, 0
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                out = model(x)
                loss = criterion(out, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            loss_sum += loss.item() * y.numel()
            correct += int((out.argmax(1) == y).sum())
            seen += y.numel()
        scheduler.step()
        val = evaluate(model, val_loader, criterion, device)
        rec = {"epoch": epoch, "train_loss": loss_sum / max(seen, 1), "train_acc": correct / max(seen, 1),
               "lr": scheduler.get_last_lr()[0], "seconds": round(time.time() - t0, 1), **{f"val_{k}": v for k, v in val.items()}}
        history.append(rec)
        print(f"epoch {epoch:2d} train loss {rec['train_loss']:.4f} acc {rec['train_acc']:.3f} | "
              f"val loss {val['loss']:.4f} acc {val['acc']:.3f} APCER {val['apcer']:.3f} "
              f"BPCER {val['bpcer']:.3f} ACER {val['acer']:.3f} ({rec['seconds']}s)")
        if val["acer"] < best_acer:
            best_acer, best_epoch, bad_epochs = val["acer"], epoch, 0
            torch.save({"model_state": model.state_dict(), "args": vars(args),
                        "classes": ["real", "spoof"], "epoch": epoch, "val": val}, ckpt_path)
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                print(f"early stop: no ACER improvement for {args.patience} epochs")
                break

    with open(os.path.join(args.out_dir, "history.json"), "w") as f:
        json.dump(history, f, indent=1)

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    axes[0].plot([h["train_loss"] for h in history], label="train")
    axes[0].plot([h["val_loss"] for h in history], label="val")
    axes[0].set_title("loss"); axes[0].legend()
    axes[1].plot([h["train_acc"] for h in history], label="train")
    axes[1].plot([h["val_acc"] for h in history], label="val")
    axes[1].set_title("accuracy"); axes[1].legend()
    axes[2].plot([h["val_acer"] for h in history], color="tab:red")
    axes[2].set_title("val ACER")
    for ax in axes:
        ax.set_xlabel("epoch"); ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out_dir, "curves.png"), dpi=130)
    print(f"best epoch {best_epoch} val ACER {best_acer:.4f}, checkpoint {ckpt_path}")


if __name__ == "__main__":
    main()
