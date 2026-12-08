"""Plot ROC and DET curves from the CSV produced by evaluate.py.

Usage:
    python scripts/plot_roc.py --csv reports/roc.csv --out reports/roc.png
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="reports/roc.csv")
    ap.add_argument("--out", default="reports/roc.png")
    args = ap.parse_args()

    far, frr = [], []
    with open(args.csv) as f:
        for row in csv.DictReader(f):
            far.append(float(row["far"]))
            frr.append(float(row["frr"]))

    order = sorted(range(len(far)), key=lambda i: far[i])
    far = [far[i] for i in order]
    frr = [frr[i] for i in order]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.2))

    # ROC (verification rate view)
    ax1.plot(far, [1 - x for x in frr], color="#2563eb", lw=2)
    ax1.plot([0, 1], [0, 1], "--", color="#9ca3af", lw=1)
    ax1.set_xlabel("False Accept Rate")
    ax1.set_ylabel("Genuine Accept Rate (1 - FRR)")
    ax1.set_title("ROC")
    ax1.grid(alpha=0.3)

    # DET curve (log scale)
    eps = 1e-4
    ax2.plot([max(x, eps) for x in far], [max(x, eps) for x in frr], color="#b45309", lw=2)
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlabel("False Accept Rate (log)")
    ax2.set_ylabel("False Reject Rate (log)")
    ax2.set_title("DET")
    ax2.grid(alpha=0.3, which="both")

    fig.tight_layout()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
