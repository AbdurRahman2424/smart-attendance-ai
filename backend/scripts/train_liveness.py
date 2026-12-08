"""Train the liveness CNN.

Dataset layout:
    data/liveness/real/*.jpg    (bona fide faces)
    data/liveness/spoof/*.jpg   (printed photos, phone screens, replays)

Usage:
    python scripts/train_liveness.py --epochs 15 --out models/liveness_cnn.pt

The architecture is shared with inference via build_spoof_net, so the saved
weights load directly in CnnLiveness.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.pipeline.liveness import build_spoof_net

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
INPUT = 80


class LivenessDataset(Dataset):
    def __init__(self, samples: list[tuple[Path, float]], train: bool):
        self.samples = samples
        self.train = train

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, label = self.samples[idx]
        img = Image.open(path).convert("RGB").resize((INPUT, INPUT))
        arr = np.asarray(img, dtype=np.float32) / 255.0
        if self.train and np.random.rand() < 0.5:
            arr = arr[:, ::-1]  # horizontal flip
        if self.train:
            arr = np.clip(arr * np.random.uniform(0.85, 1.15), 0, 1)
        tensor = torch.from_numpy(np.ascontiguousarray(arr)).permute(2, 0, 1)
        return tensor, torch.tensor([label], dtype=torch.float32)


def load_samples(root: Path) -> list[tuple[Path, float]]:
    samples: list[tuple[Path, float]] = []
    for label, sub in ((1.0, "real"), (0.0, "spoof")):
        folder = root / sub
        if not folder.exists():
            raise SystemExit(f"Missing folder: {folder}")
        for p in sorted(folder.rglob("*")):
            if p.is_file() and p.suffix.lower() in IMG_EXTS:
                samples.append((p, label))
    if not samples:
        raise SystemExit(f"No images found under {root}")
    return samples


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/liveness")
    ap.add_argument("--val-data", default="", help="separate validation root (real/, spoof/) to avoid subject leakage")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--out", default="models/liveness_cnn.pt")
    args = ap.parse_args()

    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    samples = load_samples(Path(args.data))
    if args.val_data:
        val_samples = load_samples(Path(args.val_data))
        train_samples = samples
    else:
        rng.shuffle(samples)
        split = max(1, int(len(samples) * 0.8))
        train_samples, val_samples = samples[:split], samples[split:]
    train_ds = LivenessDataset(train_samples, train=True)
    val_ds = LivenessDataset(val_samples, train=False)
    train_dl = DataLoader(train_ds, batch_size=args.batch, shuffle=True)
    val_dl = DataLoader(val_ds, batch_size=args.batch)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_spoof_net(torch).to(device)
    optim = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.BCELoss()

    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)
            optim.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            optim.step()
            total += loss.item() * len(x)

        model.eval()
        correct = n = 0
        with torch.no_grad():
            for x, y in val_dl:
                pred = model(x.to(device)).cpu()
                correct += int(((pred >= 0.5) == y.bool()).sum())
                n += len(y)
        print(f"epoch {epoch:02d}  loss {total / len(train_ds):.4f}  val_acc {correct / max(n, 1):.3f}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out)
    print(f"Saved -> {out}")


if __name__ == "__main__":
    main()
