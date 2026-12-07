"""Run paired detection/tracking experiments with audited mask origins."""

import argparse
import json
from dataclasses import asdict, replace
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns

import av
import cv2
import numpy as np

from evaluate_yunet import evaluate
from face_blurring import GaussianFaceBlur
from face_detection import FaceDetection
from research.day8_compare import aggregate, peak_working_set_mib
from research.day8_detectors import make_detector
from research.day9_heldout import SETTINGS, file_hash, load_heldout
from research.day10_tracker import MaskRegion, SortFaceTracker, TrackerSettings
from video_io import VideoFrame, VideoInfo, VideoReader, VideoWriter


class BoxReplay:
    def __init__(self, frames):
        self._frames = iter(frames)

    def detect(self, _image):
        return next(self._frames)


def synthetic_dataset(root):
    """Encode visible motion, a cut, a late arrival and injected detector gaps."""
    width, height = 256, 144
    clock = Fraction(1, 8000)
    scenarios = {
        "motion.mp4": (
            [
                {**({"A": (38 + 4 * i, 34, 36, 34)} if i < 8 else {}),
                 **({"B": (8 * (i - 4), 87, 36, 34)} if i >= 4 else {}),
                 **({"C": (185, 40, 34, 33)} if i >= 8 else {})}
                for i in range(12)
            ],
            {"A": {3, 4}, "B": {8, 9, 10}, "C": set(range(12))},
            None,
        ),
        "cut.mp4": (
            [{"A": (45 + 4 * i, 45, 36, 34)} if i < 3 else {} for i in range(6)],
            {},
            3,
        ),
        "crossing.mp4": (
            [{"A": (48 + 6 * i, 45, 36, 34), "B": (94 - 6 * i, 45, 36, 34)}
             for i in range(4)] + [{"A": (71, 45, 36, 34)}],
            {},
            None,
        ),
    }
    labels, measured = {}, {}
    for name, (timeline, gaps, cut) in scenarios.items():
        inputs, boxes = [], []
        output = root / name
        info = VideoInfo(root / "generated", width, height, "h264", clock, Fraction(8),
                         0, 1000 * len(timeline), len(timeline), ())
        with VideoWriter(output, info, copy_audio=False) as writer:
            for index, targets in enumerate(timeline):
                image = np.full((height, width, 3), 35 if cut is None or index < cut else 180, np.uint8)
                frame_labels, frame_boxes = {}, []
                for track, (x, y, w, h) in targets.items():
                    cv2.ellipse(image, (x + w // 2, y + h // 2), (w // 2, h // 2),
                                0, 0, 360, (105, 166, 221), -1)
                    for eye in (x + w // 3, x + 2 * w // 3):
                        cv2.circle(image, (eye, y + h // 3), 2, (20, 20, 20), -1)
                    cv2.line(image, (x + 12, y + h - 10), (x + w - 12, y + h - 10), (20, 20, 20), 2)
                    frame_labels[track] = [x, y, x + w, y + h]
                    if index not in gaps.get(track, ()):
                        frame_boxes.append(FaceDetection(x, y, w, h, 0.95))
                inputs.append(frame_labels)
                boxes.append(tuple(frame_boxes))
                writer.write(VideoFrame(image, index * 1000, clock, 1000))
        labels[name], measured[name] = inputs, boxes
    return labels, measured


def process_clip(source, output, detector, blur, *, settings, capture, latencies):
    tracker = SortFaceTracker(settings) if settings is not None else None
    previous = None
    audit = []
    count = 0
    with VideoReader(source) as reader, VideoWriter(output, reader.info, copy_audio=False) as writer:
        for frame in reader:
            started = perf_counter_ns()
            detections = tuple(detector.detect(frame.image))
            scene_cut = False
            if tracker is None:
                regions = tuple(MaskRegion(box, "detected", None) for box in detections)
            else:
                thumbnail = cv2.resize(frame.image, (32, 18), interpolation=cv2.INTER_AREA)
                scene_cut = (previous is not None
                             and sum(cv2.mean(cv2.absdiff(previous, thumbnail))[:3]) / 3 >= 35)
                regions = tracker.update(detections, time=frame.pts * frame.time_base,
                                         width=reader.info.width, height=reader.info.height,
                                         scene_cut=scene_cut)
                previous = thumbnail
            latencies.append((perf_counter_ns() - started) / 1_000_000)
            writer.write(replace(frame, image=blur(frame.image, [r.box for r in regions])))
            count += 1
            if capture:
                audit.append((frame.pts, str(frame.time_base), scene_cut, regions))
    return count, audit


def run_experiment(clips, labels, detector_for_clip, settings, *, repeats=3):
    cv2.setNumThreads(1)
    expected_frames = sum(map(len, labels.values()))
    latencies, seconds, audit = [], [], {}
    blur = GaussianFaceBlur(padding=0.40)
    with TemporaryDirectory(prefix="day10-exports-") as temporary:
        root = Path(temporary)
        for repeat in range(repeats):
            elapsed = count = 0
            for name in labels:
                detector = detector_for_clip(name)
                started = perf_counter_ns()
                frames, trace = process_clip(clips / name, root / f"{repeat}-{name}", detector,
                                             blur, settings=settings, capture=repeat == 0,
                                             latencies=latencies)
                elapsed += perf_counter_ns() - started
                count += frames
                if repeat == 0:
                    audit[name] = trace
            if count != expected_frames:
                raise ValueError("Timed exports used different frame counts from annotations.")
            seconds.append(elapsed / 1e9)
    # Measure process residency before the separate geometry score and JSON serialization.
    peak = peak_working_set_mib()
    scored = {
        name: evaluate(clips / name, labels[name],
                       BoxReplay(tuple(region.box for region in frame[3]) for frame in trace),
                       padding=0.40)
        for name, trace in audit.items()
    }
    count_origins = {origin: sum(r.origin == origin for trace in audit.values()
                                 for _, _, _, regions in trace for r in regions)
                     for origin in ("detected", "predicted")}
    return dict(
        counts=aggregate(scored), clips=scored, origins=count_origins,
        seconds=seconds, fps=expected_frames * repeats / sum(seconds), latency_samples=len(latencies),
        mean_ms=float(np.mean(latencies)), p95_ms=float(np.percentile(latencies, 95)),
        peak_working_set_mib=peak,
        audit={name: [dict(pts=pts, time_base=clock, heuristic_cut=cut, regions=[asdict(r) for r in regions])
                      for pts, clock, cut, regions in trace] for name, trace in audit.items()},
        tracker_settings=asdict(settings) if settings is not None else None,
        software=dict(opencv=cv2.__version__, numpy=np.__version__, pyav=av.__version__),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("detector", choices=("synthetic", "yunet", "scrfd"))
    parser.add_argument("mode", choices=("baseline", "tracking"))
    parser.add_argument("--clips", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--max-missed", type=int, default=2)
    args = parser.parse_args()
    if args.detector == "synthetic":
        with TemporaryDirectory(prefix="day10-fixtures-") as directory:
            clips = Path(directory)
            labels, boxes = synthetic_dataset(clips)
            settings = TrackerSettings(max_missed=args.max_missed) if args.mode == "tracking" else None
            result = run_experiment(clips, labels, lambda name: BoxReplay(boxes[name]), settings)
    else:
        if args.clips is None or args.model is None:
            parser.error("Public clip runs require --clips and --model.")
        threshold, sha = SETTINGS[args.detector]
        if file_hash(args.model) != sha:
            parser.error("Detector weights differ from the Day 9 artifact.")
        labels = load_heldout(args.clips, Path("docs/day9_labels.json"))
        cv2.setNumThreads(1)
        detector = make_detector(args.detector, args.model, threshold, None)
        with VideoReader(args.clips / next(iter(labels))) as reader:
            warmup = next(iter(reader)).image
        for _ in range(4):
            detector.detect(warmup)
        settings = (TrackerSettings(max_missed=args.max_missed, min_seed_score=threshold + 0.05)
                    if args.mode == "tracking" else None)
        result = run_experiment(args.clips, labels, lambda _name: detector, settings)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
