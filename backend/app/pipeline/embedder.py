"""Face embedding: FaceNet (VGGFace2) when available, deterministic mock otherwise.

The mock produces a stable pseudo-embedding per image (seeded by its hash), so
enrollment/matching plumbing can be tested end-to-end without torch. It is NOT a
face recognizer and is never used for real attendance.
"""
from __future__ import annotations

import hashlib

import numpy as np

from .. import config


def _ensure_rgb(face: np.ndarray) -> np.ndarray:
    """Pipeline is RGB end-to-end; only handle grayscale/RGBA inputs here."""
    if face.ndim == 2:
        return np.stack([face] * 3, axis=-1)
    if face.shape[2] == 4:
        return face[:, :, :3]
    return face


class Embedder:
    name = "base"
    dim = 0

    def embed(self, face_bgr: np.ndarray) -> np.ndarray:
        raise NotImplementedError


class FaceNetEmbedder(Embedder):
    """InceptionResnetV1 (VGGFace2) + MTCNN alignment, 512-d L2-normalised."""

    name = "facenet-vggface2"
    dim = 512

    def __init__(self):
        import torch
        from facenet_pytorch import InceptionResnetV1, MTCNN

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        # margin>0 is deliberate: tight crops make MTCNN landmark detection fail.
        self.mtcnn = MTCNN(
            image_size=160,
            margin=32,
            keep_all=False,
            post_process=True,
            device=self.device,
        )
        self.model = InceptionResnetV1(pretrained="vggface2").eval().to(self.device)

    def embed(self, face_bgr: np.ndarray) -> np.ndarray:
        from PIL import Image

        pil = Image.fromarray(_ensure_rgb(face_bgr))
        with self.torch.no_grad():
            tensor = self.mtcnn(pil)
            if tensor is None:  # alignment failed -> plain resize fallback
                resized = np.asarray(pil.resize((160, 160)), dtype=np.float32)
                tensor = self.torch.from_numpy(resized).permute(2, 0, 1)
                tensor = (tensor - 127.5) / 128.0
            tensor = tensor.unsqueeze(0).to(self.device)
            emb = self.model(tensor).cpu().numpy()[0]
        return emb / (np.linalg.norm(emb) + 1e-6)


class MockEmbedder(Embedder):
    name = "mock"
    dim = 128

    def embed(self, face_bgr: np.ndarray) -> np.ndarray:
        digest = hashlib.sha256(np.ascontiguousarray(face_bgr).tobytes()).digest()
        rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
        vec = rng.standard_normal(self.dim).astype(np.float32)
        return vec / (np.linalg.norm(vec) + 1e-6)


def get_embedder() -> Embedder:
    if config.PIPELINE_MODE == "mock":
        return MockEmbedder()
    try:
        return FaceNetEmbedder()
    except Exception as exc:
        if config.PIPELINE_MODE == "real":
            raise
        print(f"[embedder] FaceNet unavailable ({exc}); using mock embedder")
        return MockEmbedder()
