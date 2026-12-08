"""Convert CASIA-FASD frames into liveness training folders.

CASIA-FASD filenames end with _real / _fake, and frames live under
color/ depth/ ir/ subfolders - so output names are prefixed to avoid collisions.

    train_img -> data/liveness/{real,spoof}
    test_img  -> data/liveness_val/{real,spoof}

Usage: python scripts/prep_casia.py --src ../data/raw/casia-fasd
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path


def copy_split(src: Path, dst: Path) -> tuple[int, int]:
    real = spoof = 0
    for p in src.rglob("*.jpg"):
        name = p.name.lower()
        if "_real" in name:
            sub = "real"
            real += 1
        elif "_fake" in name:
            sub = "spoof"
            spoof += 1
        else:
            continue
        target_dir = dst / sub
        target_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, target_dir / f"{p.parent.name}_{p.name}")
    return real, spoof


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="../data/raw/casia-fasd")
    ap.add_argument("--out-train", default="../data/liveness")
    ap.add_argument("--out-test", default="../data/liveness_val")
    args = ap.parse_args()

    src = Path(args.src)
    r, s = copy_split(src / "train_img", Path(args.out_train))
    print(f"train -> {args.out_train}: real={r} spoof={s}")
    r, s = copy_split(src / "test_img", Path(args.out_test))
    print(f"test  -> {args.out_test}: real={r} spoof={s}")


if __name__ == "__main__":
    main()
