"""Paired detector and mask trials on the hash-verified Day 13 720p clips."""

import argparse
import json
from dataclasses import replace
from math import ceil, floor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import cv2

from blur_faces import blur_video
from evaluate_yunet import area, intersection
from face_blurring import GaussianFaceBlur
from face_detection import YuNetDetector
from research.day8_compare import peak_working_set_mib
from research.day8_detectors import ScrfdDetector
from research.day9_heldout import SETTINGS, file_hash
from research.day13_validation import score


CLIP_HASHES = {
    "walk": "b0e748890172ed112a659ccbbe20ae0c686561a9f4eb649edcdf005d3e78b86f",
    "driver": "d4d2764517b98670ac4058239d9ada63a2ac871c6172ae4b14c61c01267f942e",
    "workers": "61c31d2d9da2221f603aed13f3b96ac38a8f1da5551baee90465fffa56f40619",
    "briefing": "4a798740f5502c65c62dd38200b21ffacec5ed183abe9a84242bf84365333378",
}

# One-factor comparisons precede the preselected interaction test.
TRIALS = {
    "baseline": ("yunet", 0.80, 1280, 0.25),
    "confidence75": ("yunet", 0.75, 1280, 0.25),
    "confidence70": ("yunet", 0.70, 1280, 0.25),
    "padding40": ("yunet", 0.80, 1280, 0.40),
    "width960": ("yunet", 0.80, 960, 0.25),
    "width640": ("yunet", 0.80, 640, 0.25),
    "combined": ("yunet", 0.75, 960, 0.40),
    "scrfd": ("scrfd", 0.50, 640, 0.25),
    "scrfd-padding40": ("scrfd", 0.50, 640, 0.40),
    "confidence70-padding40": ("yunet", 0.70, 1280, 0.40),
}


def map_to_source(box, x_scale, y_scale):
    return replace(box, x=box.x * x_scale, y=box.y * y_scale,
                   width=box.width * x_scale, height=box.height * y_scale)


def padded_box(box, padding, width, height):
    return (floor(max(0, box.x - box.width * padding)),
            floor(max(0, box.y - box.height * padding)),
            ceil(min(width, box.x + box.width * (1 + padding))),
            ceil(min(height, box.y + box.height * (1 + padding))))


def raw_matches(boxes, targets, width, height):
    unmatched = set(range(len(targets)))
    best_scores = [None] * len(targets)
    for box in sorted(boxes, key=lambda b: -b.confidence):
        raw = (max(0, box.x), max(0, box.y),
               min(width, box.x + box.width), min(height, box.y + box.height))
        candidates = []
        for index in sorted(unmatched):
            overlap = intersection(raw, targets[index])
            candidates.append((overlap / (area(raw) + area(targets[index]) - overlap), index))
        iou, index = max(candidates, default=(0, -1))
        if iou >= 0.50:
            unmatched.remove(index)
            best_scores[index] = box.confidence
    return best_scores


class AuditDetector:
    def __init__(self, detector, input_width, padding, labels):
        self.detector = detector
        self.input_width = input_width
        self.padding = padding
        self.labels = labels
        self.frames = 0
        self.seconds = 0.0
        self.audit = []

    def detect(self, image):
        height, width = image.shape[:2]
        index = self.frames
        self.frames += 1
        started = perf_counter()
        if self.input_width and self.input_width != width:
            target_height = round(height * self.input_width / width)
            smaller = cv2.resize(image, (self.input_width, target_height), interpolation=cv2.INTER_AREA)
            boxes = tuple(map_to_source(box, width / self.input_width, height / target_height)
                          for box in self.detector.detect(smaller))
        else:
            boxes = self.detector.detect(image)
        self.seconds += perf_counter() - started
        if index in self.labels:
            targets = [[value * 2 for value in box] for box in self.labels[index]]
            self.audit.append(dict(
                frame=index, pts_us=index * 40_000,
                rectangles=[padded_box(box, self.padding, width, height) for box in boxes],
                raw_scores=raw_matches(boxes, targets, width, height),
            ))
        return boxes


def run(trial, clips, model):
    detector_name, threshold, width, padding = TRIALS[trial]
    expected_hash = SETTINGS[detector_name][1]
    if file_hash(model) != expected_hash:
        raise ValueError("Model hash differs from the previous research checkpoint.")
    manifest = json.loads(Path("research/day13_labels.json").read_text(encoding="utf-8"))
    cases = {}
    for scene, records in manifest["frames"].items():
        path = clips / f"{scene}-720.mp4"
        if file_hash(path) != CLIP_HASHES[scene]:
            raise ValueError(f"Expected exact Day 13 clip: {path}")
        cases[scene] = path, {int(key): value for key, value in records.items()}

    cv2.setNumThreads(1)
    detector = (YuNetDetector(model, confidence=threshold) if detector_name == "yunet"
                else ScrfdDetector(model, threshold))
    blur = GaussianFaceBlur(padding=padding)
    measurements = {}
    with TemporaryDirectory(prefix="day14-export-") as temp:
        for scene, (source, labels) in cases.items():
            audit = AuditDetector(detector, width if detector_name == "yunet" else None, padding, labels)
            output = Path(temp) / source.name
            started = perf_counter()
            result = blur_video(source, output, audit, blur, copy_audio=False)
            wall = perf_counter() - started
            measurements[scene] = dict(
                wall_seconds=wall, detector_seconds=audit.seconds, frames=result.frames_processed,
                detections=result.detections, width=1280, height=720, timeline_verified=True,
                mask_audit=audit.audit,
            )
        peak = peak_working_set_mib()
        for scene, (source, labels) in cases.items():
            measurement = measurements[scene]
            counts = score(source, Path(temp) / source.name, measurement, labels,
                           scale=2, fps=manifest["fps"])
            counts["raw_misses"] = sum(value is None for row in measurement["mask_audit"]
                                       for value in row["raw_scores"])
            measurement["coverage"] = counts
    pooled = dict(wall_seconds=sum(m["wall_seconds"] for m in measurements.values()),
                  frames=sum(m["frames"] for m in measurements.values()),
                  detector_seconds=sum(m["detector_seconds"] for m in measurements.values()),
                  peak_working_set_mib=peak)
    pooled["fps"] = pooled["frames"] / pooled["wall_seconds"]
    if pooled["frames"] != 200:
        raise ValueError("The trial did not process all 200 frames.")
    for key in ("annotated", "covered", "partial", "completely_unmasked", "false_regions", "raw_misses"):
        pooled[key] = sum(m["coverage"][key] for m in measurements.values())
    return dict(trial=trial, detector=detector_name, confidence=threshold, inference_width=width,
                padding=padding, model_sha256=expected_hash, total=pooled, clips=measurements,
                opencv=cv2.__version__)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial", choices=TRIALS)
    parser.add_argument("clips", type=Path)
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.trial, args.clips, args.model)))


if __name__ == "__main__":
    main()
