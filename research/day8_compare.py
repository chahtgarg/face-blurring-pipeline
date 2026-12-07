"""Run an isolated face-detector comparison on the original Day 6 excerpts."""

import argparse
import ctypes
import hashlib
import json
import sys
from ctypes import wintypes
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns

import av
import cv2
import numpy as np

from blur_faces import blur_video
from evaluate_yunet import evaluate
from face_blurring import GaussianFaceBlur
from research.day8_detectors import make_detector
from video_io import VideoReader


CLIP_HASHES = {
    "pose.mp4": "067788961b6b4b68f3993ed672d47418f2a6a72f91569ceac8a0bd8bca6389d9",
    "hatch.mp4": "5d0d1bd00aa37a637e303cbe178e7b700c24c0eb4076cc51778c5f79774f47c0",
    "archive.mp4": "ebe36d83781d533d4aebff27460bd2b4d5f15fcf609e01232211170fff55c699",
    "negative.mp4": "e1e5e5bfbf7fcf0dfdb4c0cfb7f1ca97d4e5e7353a04ca32bb15b48bd4dce15d",
}
LABEL_HASH = "b818ace1f3516d6d7eedff79b4d2ed0cc32a3931cca4d960dcc2d87e5c702b82"


def read_labels(clips, labels_file):
    data = labels_file.read_bytes()
    # Git may check out the same annotations with LF instead of CRLF.
    normalized = data.replace(b"\r\n", b"\n")
    if LABEL_HASH not in (hashlib.sha256(data).hexdigest(), hashlib.sha256(normalized).hexdigest(),
                          hashlib.sha256(normalized.replace(b"\n", b"\r\n")).hexdigest()):
        raise ValueError("The label file does not match the Day 6 annotations.")
    for name, expected in CLIP_HASHES.items():
        with (clips / name).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                raise ValueError(f"The prepared excerpt differs from Day 6: {name}")
    return json.loads(data)


def aggregate(results):
    fields = ("frames", "face_instances", "detections", "misses", "undercovered", "unmasked", "false_blurs")
    summary = {field: sum(clip[field] for clip in results.values()) for field in fields}
    summary["longest_exposure_seconds"] = max(clip["longest_exposure_seconds"] for clip in results.values())
    return summary


def peak_working_set_mib():
    if sys.platform != "win32":
        return None

    class Counters(ctypes.Structure):
        _fields_ = [("size", wintypes.DWORD), ("page_fault_count", wintypes.DWORD)] + [
            (field, ctypes.c_size_t) for field in (
                "peak_working_set", "working_set", "peak_paged", "paged",
                "peak_nonpaged", "nonpaged", "pagefile", "peak_pagefile",
            )
        ]

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    get_memory = ctypes.WinDLL("psapi", use_last_error=True).GetProcessMemoryInfo
    get_memory.argtypes = (wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD)
    get_memory.restype = wintypes.BOOL
    counters = Counters()
    counters.size = ctypes.sizeof(counters)
    if not get_memory(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.size):
        raise ctypes.WinError(ctypes.get_last_error())
    return counters.peak_working_set / 2**20


class TimedDetector:
    def __init__(self, detector):
        self.detector = detector
        self.latencies_ms = []

    def detect(self, image):
        started = perf_counter_ns()
        faces = self.detector.detect(image)
        self.latencies_ms.append((perf_counter_ns() - started) / 1_000_000)
        return faces


def run(args, *, verified_labels=None):
    if verified_labels is None:
        labels = read_labels(args.clips, args.labels)
        expected = (44, 86)
    else:
        labels = verified_labels
        expected = (
            sum(len(frames) for frames in labels.values()),
            sum(len(boxes) for frames in labels.values() for boxes in frames),
        )
    frame_total, face_total = expected
    with args.model.open("rb") as f:
        model_hash = hashlib.file_digest(f, "sha256").hexdigest()
    cv2.setNumThreads(1)
    detector = make_detector(args.detector, args.model, args.threshold, args.retina_source)
    try:
        with VideoReader(args.clips / next(iter(labels))) as reader:
            warmup_image = next(iter(reader)).image
        for _ in range(4):
            detector.detect(warmup_image)
        timed = TimedDetector(detector)
        results = {name: evaluate(args.clips / name, labels[name], timed, padding=args.padding)
                   for name in labels}
        counts = aggregate(results)
        if (counts["frames"], counts["face_instances"]) != expected:
            raise ValueError(f"Expected all {frame_total} frames and {face_total} annotated face instances.")
        runs = []
        if not args.quality_only:
            blur = GaussianFaceBlur(padding=args.padding)
            with TemporaryDirectory(prefix="day8-output-") as scratch:
                for repeat in range(3):
                    start = perf_counter_ns()
                    frames = detections = 0
                    for name in labels:
                        report = blur_video(
                            args.clips / name, Path(scratch) / f"{repeat}-{name}",
                            timed, blur, copy_audio=False,
                        )
                        frames += report.frames_processed
                        detections += report.detections
                    if (frames, detections) != (counts["frames"], counts["detections"]):
                        raise RuntimeError("Timed exports differ from the scoring pass.")
                    runs.append((perf_counter_ns() - start) / 1_000_000_000)
        latencies = timed.latencies_ms[-len(runs) * frame_total:] if runs else timed.latencies_ms
        return dict(detector=args.detector, model=args.model.name,
                    model_bytes=args.model.stat().st_size, model_sha256=model_hash, threshold=args.threshold,
                    padding=args.padding, counts=counts, clips=results,
                    latency_samples=len(latencies), mean_detector_ms=float(np.mean(latencies)),
                    p95_detector_ms=float(np.percentile(latencies, 95)),
                    processing_seconds=runs, fps=len(runs) * frame_total / sum(runs) if runs else None,
                    peak_working_set_mib=peak_working_set_mib(),
                    software=dict(python=sys.version.split()[0], opencv=cv2.__version__,
                                  pyav=av.__version__, numpy=np.__version__))
    finally:
        close = getattr(detector, "close", None)
        if close is not None:
            close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("detector", choices=("yunet", "haar", "retinaface", "scrfd", "blazeface"))
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--clips", required=True, type=Path)
    parser.add_argument("--labels", type=Path, default=Path("docs/day6_labels.json"))
    parser.add_argument("--threshold", required=True, type=float)
    parser.add_argument("--padding", type=float, default=0.25)
    parser.add_argument("--retina-source", type=Path)
    parser.add_argument("--quality-only", action="store_true")
    args = parser.parse_args()
    if not 0 <= args.padding <= 1:
        parser.error("Padding must be between zero and one.")
    if args.detector == "haar":
        if not args.threshold.is_integer() or args.threshold < 1:
            parser.error("Haar threshold is the positive integer minimum neighbor count.")
    elif not 0 <= args.threshold <= 1:
        parser.error("Confidence must be between zero and one.")
    if args.detector == "retinaface" and args.retina_source is None:
        parser.error("RetinaFace requires --retina-source.")
    print(json.dumps(run(args), indent=2))


if __name__ == "__main__":
    main()
