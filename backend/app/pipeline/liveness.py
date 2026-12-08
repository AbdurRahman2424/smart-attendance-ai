"""Two independent liveness strategies (the assignment requires >= 2, compared with evidence).

1. Texture analysis (classical)
   - LBP histogram entropy: printed/screen faces are flatter than real skin.
   - High-frequency FFT energy: moire from screens and print dot patterns
     shifts the spectrum. Both signals are cheap and explainable.

2. CNN classifier (learned)
   - Small binary real-vs-spoof conv net. Weights are optional: if the model
     has not been trained yet the CNN strategy reports None and the texture
     strategy decides. A training script lives in scripts/train_liveness.py.

Each strategy returns its own score so APCER/BPCER can be reported per strategy.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .. import config


def _gray(face_rgb: np.ndarray) -> np.ndarray:
    if face_rgb.ndim == 2:
        return face_rgb
    rgb = face_rgb[:, :, :3].astype(np.float32)
    return (0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2])


def build_spoof_net(torch_module):
    """Shared architecture used by both inference (CnnLiveness) and training.

    Capacity ablation: this larger net reached APCER 0.095 vs 0.146 for the
    small net at threshold 0.5 (identical protocol), at 0.58 ms/face on CPU -
    negligible next to detection/embedding.
    """
    nn = torch_module.nn
    return nn.Sequential(
        nn.Conv2d(3, 32, 3, stride=2, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
        nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(128, 1), nn.Sigmoid(),
    )


def _lbp_entropy(gray: np.ndarray) -> float:
    """Rotation-invariant-ish LBP histogram entropy, normalised to [0, 1]."""
    g = gray.astype(np.int16)
    center = g[1:-1, 1:-1]
    codes = np.zeros_like(center, dtype=np.uint8)
    offsets = [(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]
    for bit, (dy, dx) in enumerate(offsets):
        neighbor = g[1 + dy : g.shape[0] - 1 + dy, 1 + dx : g.shape[1] - 1 + dx]
        codes |= ((neighbor > center).astype(np.uint8) << bit)
    hist, _ = np.histogram(codes, bins=256, range=(0, 256))
    p = hist / (hist.sum() + 1e-9)
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum() / 8.0)  # max entropy of 8-bit LBP = 8 bits


def _high_freq_ratio(gray: np.ndarray) -> float:
    """Fraction of FFT magnitude outside the low-frequency disc."""
    f = np.abs(np.fft.fftshift(np.fft.fft2(gray.astype(np.float32))))
    h, w = f.shape
    cy, cx = h // 2, w // 2
    r = max(1, min(h, w) // 8)
    yy, xx = np.ogrid[:h, :w]
    outside = (yy - cy) ** 2 + (xx - cx) ** 2 > r * r
    total = f.sum() + 1e-9
    return float(f[outside].sum() / total)


class TextureLiveness:
    name = "texture"

    def score(self, face_rgb: np.ndarray) -> float:
        gray = _gray(face_rgb)
        if gray.shape[0] < 8 or gray.shape[1] < 8:
            return 0.0
        entropy = _lbp_entropy(gray)
        hf = min(_high_freq_ratio(gray) / 0.2, 1.0)
        # Flat print/screen textures lose LBP entropy; moire raises HF energy.
        return float(np.clip(0.7 * entropy + 0.3 * hf, 0.0, 1.0))


class CnnLiveness:
    """Lazy-loading small CNN. Returns None until real weights exist."""

    name = "cnn"
    INPUT = 80

    def __init__(self, weights_path: Path | None = None):
        self.torch = None
        self.model = None
        self.device = "cpu"
        path = Path(weights_path or config.LIVENESS_CNN_PATH)
        if not path.exists():
            return
        import torch

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = build_spoof_net(torch).to(self.device)
        self.model.load_state_dict(torch.load(path, map_location=self.device))
        self.model.eval()

    def score(self, face_rgb: np.ndarray) -> float | None:
        if self.model is None:
            return None
        from PIL import Image

        img = np.asarray(Image.fromarray(face_rgb[:, :, :3]).resize((self.INPUT, self.INPUT)), dtype=np.float32)
        tensor = self.torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0) / 255.0
        with self.torch.no_grad():
            return float(self.model(tensor.to(self.device)).item())


@dataclass
class LivenessResult:
    is_live: bool
    texture_score: float | None
    cnn_score: float | None
    reason: str


class LivenessChecker:
    def __init__(self):
        self.texture = TextureLiveness()
        self.cnn = CnnLiveness()

    def check(self, face_rgb: np.ndarray) -> LivenessResult:
        if not config.LIVENESS_ENABLED:
            return LivenessResult(True, None, None, "liveness disabled")

        texture = self.texture.score(face_rgb)
        cnn = self.cnn.score(face_rgb)

        if cnn is not None:  # learned classifier is primary when available
            live = cnn >= config.LIVENESS_CNN_THRESHOLD
            return LivenessResult(live, texture, cnn, "cnn")

        live = texture >= config.LIVENESS_TEXTURE_THRESHOLD
        return LivenessResult(live, texture, None, "texture")
