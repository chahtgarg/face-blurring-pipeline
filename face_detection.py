"""Face detector interface and the OpenCV YuNet CPU adapter."""

from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from typing import Protocol, Sequence

import cv2
import numpy as np


class FaceDetectionError(RuntimeError):
    """The detector could not return a valid result."""


@dataclass(frozen=True)
class FaceDetection:
    """Bounding box in source pixels and the detector confidence score."""

    x: float
    y: float
    width: float
    height: float
    confidence: float

    def __post_init__(self) -> None:
        if (
            not all(isfinite(value) for value in (self.x, self.y, self.width, self.height, self.confidence))
            or self.width <= 0 or self.height <= 0
            or not 0 <= self.confidence <= 1
        ):
            raise FaceDetectionError("Detector returned an invalid face box or confidence score.")


class FaceDetector(Protocol):
    def detect(self, image: np.ndarray) -> Sequence[FaceDetection]: ...


class YuNetDetector:
    """Run one reusable YuNet model on BGR images at their original dimensions."""

    def __init__(self, model: str | Path, *, confidence: float = 0.80) -> None:
        if not 0 <= confidence <= 1:
            raise ValueError("Confidence threshold must be between 0 and 1.")
        model = Path(model)
        if not model.is_file():
            raise FaceDetectionError("YuNet model file was not found.")
        self._size = (320, 320)
        try:
            self._detector = cv2.FaceDetectorYN.create(
                str(model), "", self._size, confidence, 0.30, 5000,
                cv2.dnn.DNN_BACKEND_OPENCV, cv2.dnn.DNN_TARGET_CPU,
            )
        except cv2.error as exc:
            raise FaceDetectionError("Could not load the YuNet model.") from exc

    def detect(self, image: np.ndarray) -> tuple[FaceDetection, ...]:
        if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3 or image.size == 0:
            raise FaceDetectionError("YuNet requires a non-empty BGR uint8 image.")
        height, width = image.shape[:2]
        size = (width, height)
        try:
            if size != self._size:
                self._detector.setInputSize(size)
                self._size = size
            status, boxes = self._detector.detect(image)
        except cv2.error as exc:
            raise FaceDetectionError("YuNet inference failed.") from exc
        if status != 1:
            raise FaceDetectionError("YuNet returned an unsuccessful inference status.")
        if boxes is None:
            return ()
        if boxes.ndim != 2 or boxes.shape[1] != 15:
            raise FaceDetectionError("YuNet returned an unexpected detection array.")
        return tuple(FaceDetection(*map(float, (*row[:4], row[14]))) for row in boxes)
