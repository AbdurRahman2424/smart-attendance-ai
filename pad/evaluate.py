#!/usr/bin/env python3
"""Evaluate a trained PAD checkpoint on a subject-disjoint split.

Reports frame-level metrics at threshold 0.5, optionally a threshold
calibrated on the validation split (min ACER), and a per-subject breakdown.
"""
import argparse
import csv
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms


class PadDataset(Dataset):
    def __init__(self, root, rows, transform):
        self.root, self.rows, self.transform = root, rows, transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        img = Image.open(os.path.join(self.root, r["path"])).convert("RGB")
        return self.transform(img), (0 if r["label"] == "real" else 1)


def roc_curve(y_true, scores):
    """scores = P(spoof). Returns fpr, tpr, thresholds and AUC."""
    order = np.argsort(-scores)
    y = np.asarray(y_true)[order]
    s = np.asarray(scores)[order]
    tps = np.cumsum(y == 1)
    fps = np.cumsum(y == 0)
    P, N = max(y.sum(), 1), max((y == 0).sum(), 1)
    tpr = np.r_[0, tps / P]
    fpr = np.r_[0, fps / N]
    thr = np.r_[np.inf, s]
    auc = float(np.trapezoid(tpr, fpr))
    return fpr, tpr, thr, auc


def eer_point(fpr, tpr):
    fnr = 1 - tpr
    i = int(np.argmin(np.abs(fpr - fnr)))
    return float((fpr[i] + fnr[i]) / 2), float((fpr[i] + fnr[i]) / 2)


def metrics_at(y_true, scores, threshold):
    pred = (scores >= threshold).astype(int)
    names = ["real", "spoof"]
    cm = np.zeros((2, 2), dtype=int)
    for t, p in zip(y_true, pred):
        cm[t, p] += 1
    per_class = {}
    for c, name in enumerate(names):
        tp = cm[c, c]
        fp = cm[:, c].sum() - tp
        fn = cm[c, :].sum() - tp
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-9)
        per_class[name] = {"precision": round(float(prec), 4), "recall": round(float(rec), 4),
                           "f1": round(float(f1), 4), "support": int(cm[c, :].sum())}
    apcer = cm[1, 0] / max(cm[1, 0] + cm[1, 1], 1)
    bpcer = cm[0, 1] / max(cm[0, 0] + cm[0, 1], 1)
    return {
        "threshold": round(float(threshold), 4),
        "accuracy": round(float((pred == y_true).mean()), 4),
        "per_class": per_class,
        "confusion_matrix": {"rows_true": names, "cols_pred": names, "matrix": cm.tolist()},
        "apcer": round(float(apcer), 4), "bpcer": round(float(bpcer), 4),
        "acer": round(float((apcer + bpcer) / 2), 4),
    }


def calibrate(y_true, scores):
    """Threshold minimising ACER on the given (validation) scores."""
    best, best_thr = 1.0, 0.5
    for thr in np.unique(np.round(scores, 4)):
        m = metrics_at(y_true, scores, thr)
        if m["acer"] < best:
            best, best_thr = m["acer"], float(thr)
    return best_thr, best


def subject_breakdown(rows, scores):
    """Per-subject mean spoof score for real and spoof frames."""
    out = {}
    for r, s in zip(rows, scores):
        sub = out.setdefault(r["subject"], {"real": [], "spoof": []})
        sub[r["label"]].append(float(s))
    return {k: {lab: (round(float(np.mean(v)), 4) if v else None, len(v))
                for lab, v in d.items()} for k, d in sorted(out.items())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="/home/llm/notebooks/pad/data/raw/siw/SiW")
    ap.add_argument("--manifest", default="/home/llm/notebooks/pad/data/processed/manifest.csv")
    ap.add_argument("--checkpoint", default="/home/llm/notebooks/pad/runs/pad_mobilenetv3/best.pt")
    ap.add_argument("--split", default="test")
    ap.add_argument("--calibrate", action="store_true", help="pick the threshold on the val split")
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    from train import build_model
    model, _ = build_model(ckpt["args"].get("freeze_until", 7), pretrained=False)
    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()

    tf = transforms.Compose([
        transforms.Resize((160, 160)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    def collect(split):
        with open(args.manifest) as f:
            rows = [r for r in csv.DictReader(f) if r["split"] == split]
        loader = DataLoader(PadDataset(args.data_root, rows, tf), batch_size=args.batch_size,
                            shuffle=False, num_workers=args.workers)
        probs, ys = [], []
        with torch.no_grad():
            for x, y in loader:
                with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                    out = model(x.to(device))
                probs.append(torch.softmax(out.float(), 1)[:, 1].cpu().numpy())
                ys.append(y.numpy())
        return rows, np.concatenate(ys), np.concatenate(probs)

    rows, y_true, scores = collect(args.split)
    fpr, tpr, thr, auc = roc_curve(y_true, scores)
    eer, _ = eer_point(fpr, tpr)
    metrics = {
        "checkpoint": args.checkpoint, "split": args.split, "n": int(len(y_true)),
        "roc_auc": round(auc, 4), "eer": round(eer, 4),
        "at_0.5": metrics_at(y_true, scores, 0.5),
    }
    if args.calibrate:
        _, val_y, val_scores = collect("val")
        best_thr, best_val_acer = calibrate(val_y, val_scores)
        metrics["calibration"] = {"val_threshold": best_thr, "val_acer": round(best_val_acer, 4),
                                  "val_n": int(len(val_y))}
        metrics["at_calibrated"] = metrics_at(y_true, scores, best_thr)
    metrics["per_subject"] = subject_breakdown(rows, scores)

    out_dir = args.out_dir or os.path.dirname(args.checkpoint)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=1)
    print(json.dumps(metrics, indent=1))

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4))
    cm = np.array(metrics["at_0.5"]["confusion_matrix"]["matrix"])
    im = a1.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            a1.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=14)
    a1.set_xticks([0, 1], ["real", "spoof"]); a1.set_yticks([0, 1], ["real", "spoof"])
    a1.set_xlabel("predicted"); a1.set_ylabel("true"); a1.set_title("confusion matrix @0.5")
    fig.colorbar(im, ax=a1, fraction=0.046)
    a2.plot(fpr, tpr, label=f"AUC = {auc:.4f} (EER {eer:.3f})")
    a2.plot([0, 1], [0, 1], "--", color="gray", lw=1)
    a2.set_xlabel("FPR (real rejected)"); a2.set_ylabel("TPR (spoof caught)")
    a2.set_title("ROC"); a2.legend(); a2.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "evaluation.png"), dpi=130)
    print("wrote", out_dir)


if __name__ == "__main__":
    main()
