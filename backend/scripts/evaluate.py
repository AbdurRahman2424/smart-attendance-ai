"""Biometric evaluation suite for the report.

Computes, with numpy only (no sklearn):
- Verification: FAR / FRR / EER + ROC points from genuine vs impostor scores
- Identification (open-set): precision / recall / F1, wrong-match rate
- Presentation attack detection: APCER / BPCER per attack type, per strategy
- Latency: ms per image (detect + embed)

Expected dataset layout (images only; names = identity):

    data/eval/
    ├── gallery/<student>/            # enrollment images
    ├── genuine/<student>/            # genuine test probes (same people)
    ├── impostors/                    # unknown people (any subfolders)
    └── spoof/<attack_type>/          # e.g. print/, screen/, replay/

Usage:
    python scripts/evaluate.py --data data/eval --out reports/eval.json \
        --roc-csv reports/roc.csv
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.pipeline.engine import AttendanceEngine
from app.pipeline.matcher import GalleryEntry, cosine, match_embedding

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load_image(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"))


def iter_images(folder: Path):
    if not folder.exists():
        return
    for p in sorted(folder.rglob("*")):
        if p.is_file() and p.suffix.lower() in IMG_EXTS:
            yield p


def embed_image(engine: AttendanceEngine, img: np.ndarray) -> tuple[np.ndarray | None, float]:
    t0 = time.perf_counter()
    dets = engine.detector.detect(img)
    if not dets:
        return None, (time.perf_counter() - t0) * 1000
    x1, y1, x2, y2 = max(dets, key=lambda d: (d.bbox[2] - d.bbox[0]) * (d.bbox[3] - d.bbox[1])).bbox
    crop = img[max(0, y1):y2, max(0, x1):x2]
    emb = engine.embedder.embed(crop) if crop.size else None
    return emb, (time.perf_counter() - t0) * 1000


def collect(engine: AttendanceEngine, folder: Path, limit: int | None = None):
    """Yield (identity_or_type, embedding, latency_ms)."""
    by_id: dict[str, list[Path]] = defaultdict(list)
    for p in iter_images(folder):
        rel = p.relative_to(folder)
        identity = rel.parts[0] if len(rel.parts) > 1 else "unknown"
        by_id[identity].append(p)
    for identity, paths in by_id.items():
        if limit:
            paths = paths[:limit]
        for p in paths:
            emb, ms = embed_image(engine, load_image(p))
            if emb is not None:
                yield identity, emb, ms


def eer_point(genuine: np.ndarray, impostor: np.ndarray) -> tuple[float, float]:
    """Equal Error Rate and the threshold where |FAR-FRR| is minimal."""
    thresholds = np.unique(np.concatenate([genuine, impostor]))
    best_err, best_t = 1.0, float(thresholds[0])
    for t in thresholds:
        far = float((impostor >= t).mean())
        frr = float((genuine < t).mean())
        err = abs(far - frr)
        if err < best_err:
            best_err, best_t = err, float(t)
    far = float((impostor >= best_t).mean())
    frr = float((genuine < best_t).mean())
    return (far + frr) / 2, best_t


def roc_points(genuine: np.ndarray, impostor: np.ndarray) -> list[dict]:
    thresholds = np.unique(np.round(np.concatenate([genuine, impostor]), 4))
    pts = []
    for t in thresholds:
        pts.append({
            "threshold": float(t),
            "far": float((impostor >= t).mean()),
            "frr": float((genuine < t).mean()),
        })
    return pts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/eval")
    ap.add_argument("--out", default="reports/eval.json")
    ap.add_argument("--roc-csv", default="")
    ap.add_argument("--limit", type=int, default=None, help="max images per identity")
    ap.add_argument("--threshold", type=float, default=None)
    ap.add_argument("--margin", type=float, default=None)
    args = ap.parse_args()

    root = Path(args.data)
    engine = AttendanceEngine.instance()
    threshold = args.threshold if args.threshold is not None else 0.60
    margin = args.margin if args.margin is not None else 0.08

    # ── Gallery ──────────────────────────────────────────────────────────
    gallery: list[GalleryEntry] = []
    for i, (identity, emb, _) in enumerate(collect(engine, root / "gallery", args.limit)):
        gallery.append(GalleryEntry(student_id=i, name=identity, embedding=emb))
    if not gallery:
        raise SystemExit(f"No gallery images found under {root / 'gallery'}")

    # ── Genuine probes ───────────────────────────────────────────────────
    genuine_scores: list[float] = []
    latencies: list[float] = []
    id_stats = {"correct": 0, "wrong": 0, "rejected": 0, "ambiguous": 0}
    for identity, emb, ms in collect(engine, root / "genuine", args.limit):
        latencies.append(ms)
        d = match_embedding(emb, gallery, threshold, margin)
        best = max(cosine(emb, g.embedding) for g in gallery)
        genuine_scores.append(best)
        if d.decision == "match":
            id_stats["correct" if d.name == identity else "wrong"] += 1
        elif d.decision == "ambiguous":
            id_stats["ambiguous"] += 1
        else:
            id_stats["rejected"] += 1

    # ── Impostor probes ─────────────────────────────────────────────────
    impostor_scores: list[float] = []
    impostor_accepted = 0
    impostor_total = 0
    for _, emb, ms in collect(engine, root / "impostors", args.limit):
        latencies.append(ms)
        best = max(cosine(emb, g.embedding) for g in gallery)
        impostor_scores.append(best)
        impostor_total += 1
        if match_embedding(emb, gallery, threshold, margin).decision == "match":
            impostor_accepted += 1

    report: dict = {
        "config": {"threshold": threshold, "margin": margin,
                   "detector": engine.detector.name, "embedder": engine.embedder.name},
        "gallery_identities": len(gallery),
        "probes": {"genuine": len(genuine_scores), "impostor": len(impostor_scores)},
        "latency_ms": {
            "mean": round(float(np.mean(latencies)), 1) if latencies else None,
            "p95": round(float(np.percentile(latencies, 95)), 1) if latencies else None,
        },
    }

    if genuine_scores and impostor_scores:
        g, im = np.array(genuine_scores), np.array(impostor_scores)
        eer, eer_t = eer_point(g, im)
        report["verification"] = {
            "eer": round(eer, 4),
            "eer_threshold": round(eer_t, 4),
            "far_at_operating_point": round(float((im >= threshold).mean()), 4),
            "frr_at_operating_point": round(float((g < threshold).mean()), 4),
        }
        if args.roc_csv:
            path = Path(args.roc_csv)
            path.parent.mkdir(parents=True, exist_ok=True)
            pts = roc_points(g, im)
            with path.open("w") as f:
                f.write("threshold,far,frr\n")
                for p in pts:
                    f.write(f"{p['threshold']},{p['far']},{p['frr']}\n")

    if genuine_scores:
        tp = id_stats["correct"]
        fp = id_stats["wrong"]
        fn = id_stats["rejected"] + id_stats["ambiguous"]
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        report["identification"] = {
            **id_stats,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
        }
    if impostor_total:
        report["identification_open_set"] = {
            "impostors": impostor_total,
            "false_accepts": impostor_accepted,
            "false_accept_rate": round(impostor_accepted / impostor_total, 4),
        }

    # ── Presentation attack detection ───────────────────────────────────
    pad: dict[str, dict] = {}
    spoof_root = root / "spoof"
    checker = engine.liveness
    for attack_dir in sorted(p for p in spoof_root.glob("*") if p.is_dir()) if spoof_root.exists() else []:
        live_texture = live_cnn = total = 0
        for p in iter_images(attack_dir):
            img = load_image(p)
            dets = engine.detector.detect(img)
            if not dets:
                continue
            x1, y1, x2, y2 = dets[0].bbox
            crop = img[max(0, y1):y2, max(0, x1):x2]
            if not crop.size:
                continue
            r = checker.check(crop)
            total += 1
            live_texture += int((r.texture_score or 0) >= 0.35)
            live_cnn += int((r.cnn_score or 1.0) >= 0.50) if r.cnn_score is not None else 0
        if total:
            pad[attack_dir.name] = {
                "samples": total,
                "apcer_texture": round(live_texture / total, 4),
                "apcer_cnn": round(live_cnn / total, 4) if checker.cnn.model is not None else None,
            }
    if pad:
        report["pad"] = pad

    # BPCER: genuine probes wrongly classified as spoof
    bpcer_texture = bpcer_cnn = n = 0
    for p in iter_images(root / "genuine"):
        img = load_image(p)
        dets = engine.detector.detect(img)
        if not dets:
            continue
        x1, y1, x2, y2 = dets[0].bbox
        crop = img[max(0, y1):y2, max(0, x1):x2]
        if not crop.size:
            continue
        r = checker.check(crop)
        n += 1
        bpcer_texture += int((r.texture_score or 1) < 0.35)
        bpcer_cnn += int(r.cnn_score is not None and r.cnn_score < 0.50)
    if n:
        report.setdefault("pad", {})["bona_fide"] = {
            "samples": n,
            "bpcer_texture": round(bpcer_texture / n, 4),
            "bpcer_cnn": round(bpcer_cnn / n, 4) if checker.cnn.model is not None else None,
        }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    print(f"\nSaved -> {out}")


if __name__ == "__main__":
    main()
