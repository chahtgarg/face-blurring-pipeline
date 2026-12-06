"""Apply padded face blur to BGR images."""

from math import ceil, floor
from typing import Sequence

import cv2
import numpy as np

from face_detection import FaceDetection


class GaussianFaceBlur:
    """Blur each padded box, using solid coverage for very small regions."""

    def __init__(self, *, padding: float = 0.25) -> None:
        if not 0 <= padding <= 1:
            raise ValueError("Face padding must be between 0 and 1.")
        self.padding = padding

    def __call__(self, image: np.ndarray, faces: Sequence[FaceDetection]) -> np.ndarray:
        if not faces:
            return image
        output = image.copy()
        height, width = image.shape[:2]
        for face in faces:
            right = face.x + face.width
            bottom = face.y + face.height
            if face.x >= width or face.y >= height or right <= 0 or bottom <= 0:
                raise ValueError("Detected face box does not intersect the frame.")

            pad_x = face.width * self.padding
            pad_y = face.height * self.padding
            left_px = floor(max(0, face.x - pad_x))
            top_px = floor(max(0, face.y - pad_y))
            right_px = ceil(min(width, right + pad_x))
            bottom_px = ceil(min(height, bottom + pad_y))
            roi = output[top_px:bottom_px, left_px:right_px]
            if min(roi.shape[:2]) < 8:
                roi.fill(0)
            else:
                sigma = max(3.0, max(roi.shape[:2]) * 0.25)
                roi[:] = cv2.GaussianBlur(roi, (0, 0), sigmaX=sigma)
        return output
