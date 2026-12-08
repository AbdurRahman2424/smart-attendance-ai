"""Convert raw LFW into the evaluation layout used by scripts/evaluate.py.

    data/eval/gallery/<name>/     1 enrollment image per identity
    data/eval/genuine/<name>/     remaining images as probes
    data/eval/impostors/<name>/   identities that are NEVER enrolled

Identities are parsed from LFW filenames: Name_0001.jpg -> Name.

Usage:
    python scripts/prep_lfw.py --src ../data/raw/lfw --out ../data/eval \
        --identities 100 --impostors 40 --max-probes 3
"""
from __future__ import annotations

import argparse
import re
import shutil
from collections import defaultdict
from pathlib import Path

IMG_EXTS = {".jpg", ".jpeg", ".png"}
NAME_RE = re.compile(r"^(?P<name>.+)_\d{4}\.(jpg|jpeg|png)$", re.IGNORECASE)


def collect_identities(src: Path) -> dict[str, list[Path]]:
    by_name: dict[str, list[Path]] = defaultdict(list)
    for p in src.rglob("*"):
        if p.is_file() and p.suffix.lower() in IMG_EXTS:
            m = NAME_RE.match(p.name)
            if m:
                by_name[m.group("name")].append(p)
    for paths in by_name.values():
        paths.sort()
    return by_name


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="../data/raw/lfw")
    ap.add_argument("--out", default="../data/eval")
    ap.add_argument("--identities", type=int, default=100)
    ap.add_argument("--impostors", type=int, default=40)
    ap.add_argument("--max-probes", type=int, default=3)
    args = ap.parse_args()

    src, out = Path(args.src), Path(args.out)
    by_name = collect_identities(src)
    # identities with at least 2 images can be enrolled and probed
    eligible = sorted(n for n, ps in by_name.items() if len(ps) >= 2)
    enrolled = eligible[: args.identities]
    impostors = [n for n in eligible[args.identities:] if n not in enrolled][: args.impostors]

    if len(enrolled) < args.identities:
        print(f"warning: only {len(enrolled)} identities with >=2 images available")

    for sub in ("gallery", "genuine", "impostors"):
        shutil.rmtree(out / sub, ignore_errors=True)

    for name in enrolled:
        paths = by_name[name]
        (out / "gallery" / name).mkdir(parents=True)
        shutil.copy2(paths[0], out / "gallery" / name / paths[0].name)
        (out / "genuine" / name).mkdir(parents=True)
        for p in paths[1 : 1 + args.max_probes]:
            shutil.copy2(p, out / "genuine" / name / p.name)

    for name in impostors:
        (out / "impostors" / name).mkdir(parents=True)
        for p in by_name[name][:2]:
            shutil.copy2(p, out / "impostors" / name / p.name)

    g = sum(1 for _ in (out / "gallery").rglob("*.jpg"))
    p = sum(1 for _ in (out / "genuine").rglob("*.jpg"))
    i = sum(1 for _ in (out / "impostors").rglob("*.jpg"))
    print(f"gallery={g} genuine_probes={p} impostor_probes={i} -> {out}")


if __name__ == "__main__":
    main()
