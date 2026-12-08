"""Image helpers shared by routers."""
from __future__ import annotations

from io import BytesIO
from uuid import uuid4

import numpy as np
from fastapi import HTTPException
from PIL import Image

from . import config


def decode_image(data: bytes) -> np.ndarray:
    """Decode uploaded bytes to an RGB numpy array (no raw file is kept)."""
    try:
        img = Image.open(BytesIO(data)).convert("RGB")
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Invalid image file") from exc
    return np.asarray(img)


def save_review_crop(image_rgb: np.ndarray, bbox: tuple[int, int, int, int], prefix: str) -> str:
    """Save only the flagged face crop (not the full class photo) for human review."""
    x1, y1, x2, y2 = bbox
    crop = Image.fromarray(image_rgb[max(0, y1):y2, max(0, x1):x2])
    name = f"{prefix}_{uuid4().hex[:10]}.jpg"
    config.REVIEW_DIR.mkdir(parents=True, exist_ok=True)
    crop.save(config.REVIEW_DIR / name, quality=85)
    return name
