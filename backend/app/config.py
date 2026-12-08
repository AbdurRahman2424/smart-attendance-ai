"""Central configuration. Everything can be overridden with environment variables.

Design note: thresholds live here (not buried in the pipeline) so the report can
justify each operating point with measured FAR/FRR numbers.
"""
from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]  # attendance-system/
DATA_DIR = Path(os.environ.get("ATT_DATA_DIR", PROJECT_ROOT / "data"))
UPLOAD_DIR = DATA_DIR / "uploads"
REVIEW_DIR = DATA_DIR / "review"
DB_PATH = Path(os.environ.get("ATT_DB_PATH", DATA_DIR / "attendance.db"))

# ── Recognition operating point ──────────────────────────────────────────
# Cosine similarity in [0, 1] (FaceNet embeddings are L2-normalised).
MATCH_THRESHOLD = float(os.environ.get("ATT_MATCH_THRESHOLD", "0.60"))
# Minimum gap between best and second-best identity. Below it we flag
# "ambiguous" for manual review instead of guessing.
MATCH_MARGIN = float(os.environ.get("ATT_MATCH_MARGIN", "0.08"))
DETECTION_CONFIDENCE = float(os.environ.get("ATT_DET_CONFIDENCE", "0.50"))
# Higher input resolution matters a lot for 4K classroom photos:
# measured recall on annotated classroom test images was 0.36 @640,
# 0.71 @960, 0.77 @1280 at similar CPU latency (~180-270 ms/photo).
DETECTOR_IMG_SIZE = int(os.environ.get("ATT_DET_IMG_SIZE", "1280"))

# auto = try real models, fall back to mock; real = require them; mock = never load them
PIPELINE_MODE = os.environ.get("ATT_PIPELINE_MODE", "auto")

# ── Liveness ─────────────────────────────────────────────────────────────
LIVENESS_ENABLED = os.environ.get("ATT_LIVENESS", "1") == "1"
LIVENESS_TEXTURE_THRESHOLD = float(
    os.environ.get("ATT_LIVENESS_TEXTURE_THRESHOLD", "0.35")
)
LIVENESS_CNN_THRESHOLD = float(os.environ.get("ATT_LIVENESS_CNN_THRESHOLD", "0.50"))

# ── Privacy ──────────────────────────────────────────────────────────────
RETENTION_DAYS = int(os.environ.get("ATT_RETENTION_DAYS", "30"))
# Fernet key. If empty, one is generated once into DATA_DIR/secret.key.
ENCRYPTION_KEY = os.environ.get("ATT_ENCRYPTION_KEY", "")
# If set, admin endpoints require header X-Admin-Key. Empty = disabled (dev).
ADMIN_API_KEY = os.environ.get("ATT_ADMIN_API_KEY", "")

# ── Server ───────────────────────────────────────────────────────────────
CORS_ORIGINS = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
]

# Weights (optional). Default locations if you drop files here.
FACE_MODEL_PATH = Path(os.environ.get("ATT_FACE_MODEL", PROJECT_ROOT / "models" / "yolo26n-face.pt"))
LIVENESS_CNN_PATH = Path(os.environ.get("ATT_LIVENESS_CNN", PROJECT_ROOT / "models" / "liveness_cnn.pt"))


def ensure_dirs() -> None:
    for d in (DATA_DIR, UPLOAD_DIR, REVIEW_DIR):
        d.mkdir(parents=True, exist_ok=True)
