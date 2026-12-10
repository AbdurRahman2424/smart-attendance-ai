"""Image helpers shared by routers."""
from __future__ import annotations

import base64
import io
from io import BytesIO
from uuid import uuid4

import numpy as np
from fastapi import HTTPException
from PIL import Image

from . import config


def decode_image(data: bytes) -> np.ndarray:
    """Decode uploaded bytes to an RGB numpy array (no raw file is kept)."""
    Image.MAX_IMAGE_PIXELS = 25_000_000
    try:
        img = Image.open(BytesIO(data)).convert("RGB")
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Invalid image file") from exc
    # Bound CPU/memory on phone screenshots while keeping faces detectable.
    img.thumbnail((2560, 2560), Image.Resampling.LANCZOS)
    return np.asarray(img)


def save_review_crop(image_rgb: np.ndarray, bbox: tuple[int, int, int, int], prefix: str) -> str:
    """Save only the flagged face crop (not the full class photo) for human review."""
    x1, y1, x2, y2 = bbox
    crop = Image.fromarray(image_rgb[max(0, y1):y2, max(0, x1):x2])
    name = f"{prefix}_{uuid4().hex[:10]}.jpg"
    config.REVIEW_DIR.mkdir(parents=True, exist_ok=True)
    crop.save(config.REVIEW_DIR / name, quality=85)
    return name


_COLORS = {
    "match": (22, 163, 74),      # green
    "ambiguous": (217, 119, 6),  # amber
    "unknown": (37, 99, 235),    # blue
    "spoof": (220, 38, 38),      # red
}


def annotate_faces(image_rgb: np.ndarray, faces: list[dict], max_width: int = 1280) -> str:
    """Draw boxes + name/confidence labels; return a base64 data URL.

    Annotated photos are returned in the API response only - never written to disk.
    """
    from PIL import ImageDraw, ImageFont

    img = Image.fromarray(image_rgb)
    ratio = 1.0
    if img.width > max_width:
        ratio = max_width / img.width
        img = img.resize((max_width, int(img.height * ratio)))
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.load_default(size=max(14, img.width // 55))
    except TypeError:  # older Pillow
        font = ImageFont.load_default()

    for f in faces:
        x1, y1, x2, y2 = (int(v * ratio) for v in f["bbox"])
        color = _COLORS.get(f["decision"], (100, 100, 100))
        draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
        text = f"{f['label']} {f['confidence'] * 100:.0f}%"
        ty = max(0, y1 - (font.size + 6 if hasattr(font, "size") else 18))
        tb = draw.textbbox((x1, ty), text, font=font)
        draw.rectangle(tb, fill=color)
        draw.text((x1, ty), text, fill="white", font=font)

    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=82)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
