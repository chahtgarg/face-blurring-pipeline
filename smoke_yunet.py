"""Run YuNet on the scikit-image astronaut fixture and a blank control."""

import argparse
from pathlib import Path

import cv2
import numpy as np

from face_detection import YuNetDetector


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="OpenCV Zoo March 2023 YuNet ONNX file")
    parser.add_argument("image", type=Path, help="scikit-image v0.25.2 astronaut.png")
    args = parser.parse_args()

    image = cv2.imdecode(np.fromfile(args.image, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None or image.shape != (512, 512, 3):
        raise SystemExit("Expected the 512 x 512 astronaut PNG fixture.")

    height, width = image.shape[:2]
    threshold = 0.80
    detector = YuNetDetector(args.model, confidence=threshold)
    faces = detector.detect(image)
    if not faces:
        raise SystemExit("YuNet found no face in the astronaut fixture.")

    best = max(faces, key=lambda detection: detection.confidence)
    x, y, box_width, box_height = best.x, best.y, best.width, best.height
    score = best.confidence
    center_x, center_y = x + box_width / 2, y + box_height / 2
    if not (
        x >= 0 and y >= 0
        and box_width > 0 and box_height > 0
        and x + box_width <= width and y + box_height <= height
        and 170 <= center_x <= 280 and 55 <= center_y <= 190
        and threshold <= score <= 1
    ):
        raise SystemExit(f"Unexpected top detection {best}")

    blank_faces = detector.detect(np.zeros_like(image))
    if blank_faces:
        raise SystemExit(f"YuNet returned {len(blank_faces)} detections on the blank control.")

    print(f"OpenCV {cv2.__version__}, NumPy {np.__version__}, OpenCV DNN CPU")
    print(f"Astronaut detections: {len(faces)} at threshold {threshold:.2f}")
    print(f"Top box (x, y, w, h): ({x:.1f}, {y:.1f}, {box_width:.1f}, {box_height:.1f})")
    print(f"Top score: {score:.4f}")
    print("Blank control detections: 0")


if __name__ == "__main__":
    main()
