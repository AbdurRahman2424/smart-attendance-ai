"""Face embedding extraction (recognition features).

Default: FaceNet (InceptionResnetV1, VGGFace2) + MTCNN alignment.
The interface is intentionally tiny so an ArcFace backend can be added later.
"""
from __future__ import annotations

from typing import Protocol

import cv2
import numpy as np

from ..config import Settings


class FaceRecognizer(Protocol):
    name: str

    @property
    def embedding_dim(self) -> int: ...

    def embed(self, face_bgr: np.ndarray) -> np.ndarray | None: ...


class FaceNetRecognizer:
    name = "facenet-vggface2"

    def __init__(self, device: str | None = None) -> None:
        import torch
        from facenet_pytorch import InceptionResnetV1, MTCNN

        self._torch = torch
        if device in (None, "auto"):
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        self._mtcnn = MTCNN(
            image_size=160, margin=20, keep_all=False, post_process=False, device=device
        )
        self._resnet = InceptionResnetV1(pretrained="vggface2").eval().to(device)

    @property
    def embedding_dim(self) -> int:
        return 512

    def embed(self, face_bgr: np.ndarray) -> np.ndarray | None:
        from PIL import Image

        if face_bgr.size == 0:
            return None
        rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
        aligned = self._mtcnn(Image.fromarray(rgb))

        if aligned is None:
            # MTCNN found no landmarks: plain resize keeps the pipeline alive.
            tensor = self._torch.from_numpy(rgb).permute(2, 0, 1).float()
            aligned = self._torch.nn.functional.interpolate(
                tensor.unsqueeze(0), size=(160, 160), mode="bilinear", align_corners=False
            ).squeeze(0)

        x = (aligned.float() - 127.5) / 128.0
        with self._torch.no_grad():
            emb = self._resnet(x.unsqueeze(0).to(self.device))
        emb = emb.squeeze(0).cpu().numpy().astype(np.float32)
        norm = float(np.linalg.norm(emb))
        return emb / norm if norm > 0 else None


def build_recognizer(settings: Settings) -> FaceRecognizer:
    if settings.embedding_model.startswith("facenet"):
        return FaceNetRecognizer(device=settings.device)
    raise ValueError(f"Unknown embedding model: {settings.embedding_model}")
