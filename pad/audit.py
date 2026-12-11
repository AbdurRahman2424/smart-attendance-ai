#!/usr/bin/env python3
"""Audit the PAD datasets (SIW + Axon sample folders).

Reports counts, subject IDs, split leakage, image properties, duplicate hashes
and video metadata. Writes audit.json next to the data root.
"""
import argparse
import hashlib
import json
import os
import re
import sys
from collections import Counter, defaultdict

from PIL import Image

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VID_EXT = {".mp4", ".mov", ".avi", ".mkv"}
SUBJ_RE = re.compile(r"(?:live|spoof)_(\d+)")


def walk_files(root):
    for dirpath, _, files in os.walk(root):
        for f in files:
            yield os.path.join(dirpath, f)


def video_meta(path):
    try:
        import cv2
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            return {"error": "cannot open"}
        meta = {
            "frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
            "fps": round(cap.get(cv2.CAP_PROP_FPS), 2),
            "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        }
        meta["seconds"] = round(meta["frames"] / meta["fps"], 1) if meta["fps"] else None
        cap.release()
        return meta
    except Exception as e:  # cv2 missing etc.
        return {"error": str(e)}


def audit_siw(root):
    split_kind = Counter()
    split_subjects = defaultdict(set)
    sizes = Counter()
    modes = Counter()
    hashes = defaultdict(list)
    bad = []
    fields_by_kind = defaultdict(Counter)
    n = 0
    for path in walk_files(root):
        ext = os.path.splitext(path)[1].lower()
        if ext not in IMG_EXT:
            continue
        rel = os.path.relpath(path, root)
        parts = rel.split(os.sep)
        split = next((p for p in parts if p in ("train", "val", "test")), "?")
        kind = next((p for p in parts if p in ("real", "spoof")), "?")
        fname = parts[-1]
        n += 1
        split_kind[(split, kind)] += 1
        m = SUBJ_RE.search(fname)
        if m:
            split_subjects[split].add(m.group(1))
        # filename fields e.g. live_001-1-1-1-1_120.jpg
        stem = os.path.splitext(fname)[0]
        fields = stem.split("_")[1].split("-") if "_" in stem else []
        for i, f in enumerate(fields):
            fields_by_kind[kind][f"f{i}={f}"] += 1
        try:
            with Image.open(path) as im:
                sizes[im.size] += 1
                modes[im.mode] += 1
            with open(path, "rb") as fh:
                hashes[hashlib.md5(fh.read()).hexdigest()].append(rel)
        except Exception as e:
            bad.append((rel, str(e)))
    dup_groups = {h: v for h, v in hashes.items() if len(v) > 1}
    subject_sets = {s: sorted(v) for s, v in split_subjects.items()}
    overlap = {}
    splits = list(subject_sets)
    for i in range(len(splits)):
        for j in range(i + 1, len(splits)):
            inter = set(subject_sets[splits[i]]) & set(subject_sets[splits[j]])
            overlap[f"{splits[i]}&{splits[j]}"] = sorted(inter)
    return {
        "root": root,
        "images": n,
        "split_kind_counts": {f"{k[0]}/{k[1]}": v for k, v in sorted(split_kind.items())},
        "subjects_per_split": {s: len(v) for s, v in subject_sets.items()},
        "subject_ids": subject_sets,
        "subject_overlap_between_splits": overlap,
        "resolutions_top": [[list(k), v] for k, v in sizes.most_common(10)],
        "modes": dict(modes),
        "duplicate_hash_groups": len(dup_groups),
        "duplicate_examples": list(dup_groups.values())[:5],
        "unreadable": bad[:10],
        "filename_fields_by_kind": {k: dict(v.most_common(20)) for k, v in fields_by_kind.items()},
    }


def audit_axon(root):
    imgs, vids = [], []
    for path in walk_files(root):
        ext = os.path.splitext(path)[1].lower()
        rel = os.path.relpath(path, root)
        if ext in IMG_EXT:
            with Image.open(path) as im:
                imgs.append({"file": rel, "size": im.size, "mode": im.mode,
                             "bytes": os.path.getsize(path)})
        elif ext in VID_EXT:
            vids.append({"file": rel, "bytes": os.path.getsize(path), **video_meta(path)})
    return {"root": root, "images": imgs, "videos": vids}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--siw", default="data/raw/siw")
    ap.add_argument("--axon", default="data/raw/liveness_5k_sample")
    ap.add_argument("--out", default="data/audit.json")
    args = ap.parse_args()
    report = {}
    if os.path.isdir(args.siw):
        report["siw"] = audit_siw(args.siw)
    if os.path.isdir(args.axon):
        report["axon_liveness_sample"] = audit_axon(args.axon)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(report, f, indent=1)

    # human-readable summary
    for name, r in report.items():
        print(f"== {name} ({r['root']})")
        if "images" in r and isinstance(r["images"], int):
            print(" images:", r["images"])
            print(" split/kind:", r["split_kind_counts"])
            print(" subjects per split:", r["subjects_per_split"])
            print(" subject overlap:", {k: v for k, v in r["subject_overlap_between_splits"].items()})
            print(" resolutions:", r["resolutions_top"][:5])
            print(" modes:", r["modes"], " duplicate groups:", r["duplicate_hash_groups"])
            print(" unreadable:", len(r["unreadable"]))
            for k, v in r["filename_fields_by_kind"].items():
                print(f"  fields[{k}]:", v)
        else:
            print(" images:", [(i["file"], i["size"]) for i in r["images"]])
            for v in r["videos"]:
                print(" video:", v["file"], f"{v['bytes']/1e6:.0f}MB", v.get("width"), "x", v.get("height"),
                      v.get("seconds"), "s", v.get("error", ""))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
