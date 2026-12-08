"""Face detection: YOLO-face when available, deterministic mock otherwise.

Real: YOLOv8-face (Ultralytics). Weights: https://github.com/akanametov/yolo-face
Mock: treats the whole image as one face box so the API/UI can be developed
without the heavy ML stack.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .. import config


@dataclass
class Detection:
    bbox: tuple[int, int, int, int]  # x1, y1, x2, y2
    confidence: float


class Detector:
    name = "base"

    def detect(self, image: np.ndarray) -> list[Detection]:
        raise NotImplementedError


class YoloFaceDetector(Detector):
    name = "yolo-face"

    def __init__(self, weights_path=None):
        from ultralytics import YOLO

        path = weights_path or config.FACE_MODEL_PATH
        self.model = YOLO(str(path))

    def detect(self, image: np.ndarray) -> list[Detection]:
        results = self.model(
            image, conf=config.DETECTION_CONFIDENCE, imgsz=config.DETECTOR_IMG_SIZE, verbose=False
        )
        dets: list[Detection] = []
        for r in results:
            for box in r.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                dets.append(Detection((x1, y1, x2, y2), float(box.conf[0])))
        return dets


class MockDetector(Detector):
    name = "mock"

    def detect(self, image: np.ndarray) -> list[Detection]:
        h, w = image.shape[:2]
        return [Detection((0, 0, w, h), 0.99)]


def get_detector() -> Detector:
    if config.PIPELINE_MODE == "mock":
        return MockDetector()
    try:
        return YoloFaceDetector()
    except Exception as exc:  # missing weights / ultralytics
        if config.PIPELINE_MODE == "real":
            raise
        print(f"[detector] YOLO-face unavailable ({exc}); using mock detector")
        return MockDetector()
