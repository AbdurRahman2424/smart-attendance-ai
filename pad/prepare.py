#!/usr/bin/env python3
"""Subject-wise split + cleaning for the PAD datasets.

Reads the SIW image tree, verifies every image, and writes a manifest CSV with
one row per usable image (path, label, subject, split). Subjects are split
70/15/15 and NEVER shared between splits. The split is stratified: the 12
subjects that have spoof frames are distributed across all splits, the
real-only subjects proportionally.

SIW frames are already tightly cropped faces (verified in audit.py), so no
extra face detection is applied here; resizing/normalisation happens in the
training Dataset transform.
"""
import argparse
import csv
import json
import os
import random
import re
import sys
from collections import Counter, defaultdict

from PIL import Image

SUBJ_RE = re.compile(r"(?:live|spoof)_(\d+)")


def scan(root):
    rows = []
    for dirpath, _, files in os.walk(root):
        for f in files:
            if not f.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            path = os.path.join(dirpath, f)
            kind = "real" if f"{os.sep}real{os.sep}" in path else "spoof" if f"{os.sep}spoof{os.sep}" in path else None
            m = SUBJ_RE.search(f)
            if kind is None or not m:
                continue
            rows.append({"path": os.path.relpath(path, root), "label": kind, "subject": m.group(1)})
    return rows


def verify(root, rows, min_side):
    """Drop unreadable / too small images. Returns kept rows and rejected list."""
    kept, rejected = [], []
    for r in rows:
        try:
            with Image.open(os.path.join(root, r["path"])) as im:
                im.verify()
            with Image.open(os.path.join(root, r["path"])) as im:
                w, h = im.size
            if min(w, h) < min_side:
                rejected.append((r["path"], f"too small {w}x{h}"))
                continue
            kept.append(r)
        except Exception as e:
            rejected.append((r["path"], str(e)))
    return kept, rejected


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/home/llm/notebooks/pad/data/raw/siw/SiW")
    ap.add_argument("--out-dir", default="/home/llm/notebooks/pad/data/processed")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--min-side", type=int, default=64)
    ap.add_argument("--ratios", default="0.70,0.15,0.15")
    args = ap.parse_args()

    rows = scan(args.root)
    if not rows:
        sys.exit(f"no images found under {args.root}")
    rows, rejected = verify(args.root, rows, args.min_side)

    by_subject = defaultdict(Counter)
    for r in rows:
        by_subject[r["subject"]][r["label"]] += 1

    ratios = [float(x) for x in args.ratios.split(",")]
    rng = random.Random(args.seed)
    spoof_subjects = sorted(s for s, c in by_subject.items() if c["spoof"] > 0)
    real_subjects = sorted(s for s, c in by_subject.items() if c["spoof"] == 0)
    rng.shuffle(spoof_subjects)
    rng.shuffle(real_subjects)

    def cut(lst, ratios):
        n = len(lst)
        n_train = round(n * ratios[0])
        n_val = round(n * ratios[1])
        return lst[:n_train], lst[n_train:n_train + n_val], lst[n_train + n_val:]

    sp_train, sp_val, sp_test = cut(spoof_subjects, ratios)
    re_train, re_val, re_test = cut(real_subjects, ratios)

    split_subjects = {
        "train": sorted(sp_train + re_train),
        "val": sorted(sp_val + re_val),
        "test": sorted(sp_test + re_test),
    }
    subject_split = {s: split for split, subs in split_subjects.items() for s in subs}
    assert len(subject_split) == len(by_subject), "subject assigned twice"

    for r in rows:
        r["split"] = subject_split[r["subject"]]

    # summary
    counts = defaultdict(Counter)
    subjects = defaultdict(set)
    for r in rows:
        counts[r["split"]][r["label"]] += 1
        subjects[r["split"]].add(r["subject"])
    overlap = set(split_subjects["train"]) & set(split_subjects["val"]) | \
        set(split_subjects["train"]) & set(split_subjects["test"]) | \
        set(split_subjects["val"]) & set(split_subjects["test"])
    assert not overlap, f"subject leakage: {overlap}"

    os.makedirs(args.out_dir, exist_ok=True)
    manifest = os.path.join(args.out_dir, "manifest.csv")
    with open(manifest, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["path", "label", "subject", "split"])
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: (r["split"], r["label"], r["subject"], r["path"])))

    summary = {
        "root": args.root,
        "seed": args.seed,
        "ratios": ratios,
        "images_total": len(rows),
        "rejected": len(rejected),
        "subjects": {k: len(v) for k, v in split_subjects.items()},
        "subject_ids": split_subjects,
        "images": {s: dict(c) for s, c in counts.items()},
        "spoof_subjects": spoof_subjects,
        "subject_overlap": sorted(overlap),
    }
    with open(os.path.join(args.out_dir, "split_summary.json"), "w") as f:
        json.dump(summary, f, indent=1)

    print(f"images: {len(rows)} (rejected {len(rejected)})")
    print(f"{'split':6} {'subjects':>8} {'real':>6} {'spoof':>6} {'total':>6}")
    for s in ("train", "val", "test"):
        c = counts[s]
        print(f"{s:6} {len(subjects[s]):>8} {c['real']:>6} {c['spoof']:>6} {sum(c.values()):>6}")
    print("spoof-bearing subjects per split:",
          {s: len([x for x in split_subjects[s] if by_subject[x]['spoof']]) for s in split_subjects})
    print(f"wrote {manifest}")


if __name__ == "__main__":
    main()
