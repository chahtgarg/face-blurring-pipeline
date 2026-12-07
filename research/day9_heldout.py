"""Evaluate the fixed shortlist on the separately labeled Day 9 excerpts."""

import argparse
import hashlib
import json
from fractions import Fraction
from pathlib import Path

from research.day8_compare import CLIP_HASHES, run
from video_io import VideoReader


SETTINGS = {
    "yunet": (0.75, "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"),
    "scrfd": (0.50, "5e4447f50245bbd7966bd6c0fa52938c61474a04ec7def48753668a9d8b4ea3a"),
    "retinaface": (0.60, "5f88f7957d9eaef82b49b9e0202bc56e97292e2aede2999209accd34442cc4df"),
}


def file_hash(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def aligned_annotations(reader, clip):
    fps = Fraction(clip["fps"])
    time_base = Fraction(clip["time_base"])
    dimensions = (clip["width"], clip["height"])
    if (reader.info.width, reader.info.height) != dimensions or reader.info.time_base != time_base:
        raise ValueError("Prepared clip dimensions or time base do not match the manifest.")
    labels = []
    for i, (frame, entry) in enumerate(zip(reader, clip["frames"], strict=True)):
        if (
            frame.pts != entry["pts"]
            or frame.pts * time_base != Fraction(i, fps)
            or frame.duration * time_base != 1 / fps
        ):
            raise ValueError(f"Annotation timestamp or frame duration mismatch at frame {i}.")
        labels.append(entry["faces"])
    if not labels:
        raise ValueError("The held-out excerpt has no annotated frames.")
    return labels


def load_heldout(root, manifest):
    clips = json.loads(manifest.read_text(encoding="utf-8"))["clips"]
    if not clips:
        raise ValueError("Expected at least one held-out clip.")
    labels = {}
    for name, clip in clips.items():
        if Path(name).name != name:
            raise ValueError("Clip names must be filenames under the provided clip directory.")
        path = root / name
        actual = file_hash(path)
        if actual in CLIP_HASHES.values() or actual != clip["prepared_sha256"]:
            raise ValueError(f"Unexpected held-out clip: {name}")
        with VideoReader(path) as reader:
            labels[name] = aligned_annotations(reader, clip)
    return labels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("detector", choices=tuple(SETTINGS))
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--clips", type=Path, required=True)
    parser.add_argument("--labels", type=Path, default=Path("docs/day9_labels.json"))
    parser.add_argument("--retina-source", type=Path)
    args = parser.parse_args()
    if args.detector == "retinaface" and not args.retina_source:
        parser.error("RetinaFace requires --retina-source.")
    args.threshold, expected_hash = SETTINGS[args.detector]
    args.padding = 0.40
    args.quality_only = False
    if file_hash(args.model) != expected_hash:
        parser.error("Detector weights differ from the Day 8 artifact.")
    labels = load_heldout(args.clips, args.labels)
    print(json.dumps(run(args, verified_labels=labels), indent=2))


if __name__ == "__main__":
    main()
