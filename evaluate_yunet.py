"""Evaluate the Day 5 YuNet boxes and blur footprints on annotated excerpts."""

import argparse
import json
from fractions import Fraction
from math import ceil, floor
from pathlib import Path

import numpy as np

from face_detection import YuNetDetector
from video_io import VideoReader


def intersection(a, b):
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(
        0, min(a[3], b[3]) - max(a[1], b[1])
    )


def area(box):
    return (box[2] - box[0]) * (box[3] - box[1])


def evaluate(path, labels, detector, *, padding=0.25):
    if not 0 <= padding <= 1:
        raise ValueError("Padding must be between 0 and 1.")
    counts = dict(frames=0, face_instances=0, detections=0, misses=0,
                  unmatched=0, false_blurs=0, undercovered=0,
                  unmasked=0, exposed_frames=0, no_face_frames=0, exposure_runs=0)
    longest = Fraction()
    longest_run = None
    face_seconds = Fraction()
    current = {}
    events = []
    with VideoReader(path) as reader:
        for index, (frame, targets) in enumerate(zip(reader, labels, strict=True)):
            height, width = frame.image.shape[:2]
            reference = {track: tuple(box) for track, box in targets.items()}
            if any(not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height)
                   for x1, y1, x2, y2 in reference.values()):
                raise ValueError(f"Invalid annotation in {path.name} frame {index}.")
            detections = sorted(detector.detect(frame.image), key=lambda box: -box.confidence)
            mask = np.zeros((height, width), dtype=bool)
            unmatched_tracks = set(reference)
            false_regions = []
            for d in detections:
                x1 = max(0, d.x)
                y1 = max(0, d.y)
                x2 = min(width, d.x + d.width)
                y2 = min(height, d.y + d.height)
                if x1 >= x2 or y1 >= y2:
                    raise ValueError(f"Invalid detection in {path.name} frame {index}.")
                raw = (x1, y1, x2, y2)
                pad_x, pad_y = d.width * padding, d.height * padding
                padded = (floor(max(0, d.x - pad_x)), floor(max(0, d.y - pad_y)),
                          ceil(min(width, d.x + d.width + pad_x)),
                          ceil(min(height, d.y + d.height + pad_y)))
                left, top, right, bottom = padded
                mask[top:bottom, left:right] = True
                matches = []
                for track in sorted(unmatched_tracks):
                    truth = reference[track]
                    overlap = intersection(raw, truth)
                    matches.append((overlap / (area(raw) + area(truth) - overlap), track))
                iou, track = max(matches, default=(0, ""))
                if iou >= 0.50:
                    unmatched_tracks.remove(track)
                else:
                    counts["unmatched"] += 1
                if not any(intersection(padded, truth) for truth in reference.values()):
                    false_regions.append(padded)

            duration = frame.duration * frame.time_base
            next_exposures = {}
            coverage = {}
            for track, (x1, y1, x2, y2) in reference.items():
                fraction = float(mask[y1:y2, x1:x2].mean())
                coverage[track] = round(fraction, 4)
                if fraction < 0.95:
                    counts["unmasked"] += fraction == 0
                    counts["exposure_runs"] += track not in current
                    start, elapsed = current.get(track, (index, Fraction()))
                    elapsed += duration
                    face_seconds += duration
                    next_exposures[track] = (start, elapsed)
                    if elapsed > longest:
                        longest = elapsed
                        longest_run = dict(track=track, first_frame=start, last_frame=index)
            current = next_exposures
            counts["frames"] += 1
            counts["face_instances"] += len(reference)
            counts["detections"] += len(detections)
            counts["misses"] += len(unmatched_tracks)
            counts["false_blurs"] += len(false_regions)
            counts["undercovered"] += len(current)
            counts["exposed_frames"] += bool(current)
            counts["no_face_frames"] += not reference
            if unmatched_tracks or current or false_regions:
                events.append(dict(frame=index, pts_seconds=float(frame.pts * frame.time_base),
                                   missed=sorted(unmatched_tracks), coverage=coverage,
                                   false_regions=false_regions))
    return dict(**counts, exposed_face_seconds=float(face_seconds),
                longest_exposure_seconds=float(longest), longest_run=longest_run, events=events)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clips", type=Path)
    parser.add_argument("labels", type=Path)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--confidence", type=float, default=0.80)
    parser.add_argument("--padding", type=float, default=0.25, help="Padding per side as a box fraction.")
    args = parser.parse_args()
    labels = json.loads(args.labels.read_text(encoding="utf-8"))
    detector = YuNetDetector(args.model, confidence=args.confidence)
    print(json.dumps({name: evaluate(args.clips / name, frames, detector, padding=args.padding)
                      for name, frames in labels.items()}, indent=2))


if __name__ == "__main__":
    main()
