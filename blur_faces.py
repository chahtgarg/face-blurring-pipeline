"""Local command line entry point for streaming face blurring."""

import argparse
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

from face_blurring import GaussianFaceBlur
from face_detection import FaceDetection, FaceDetectionError, FaceDetector, YuNetDetector
from video_io import VideoIOError, VideoReader, VideoWriter


class FrameProcessingError(RuntimeError):
    """A video frame could not be processed."""


@dataclass(frozen=True)
class BlurSummary:
    frames_processed: int
    frames_with_faces: int
    detections: int


def blur_video(
    source: str | Path,
    output: str | Path,
    detector: FaceDetector,
    blur: Callable[[np.ndarray, Sequence[FaceDetection]], np.ndarray],
    *,
    copy_audio: bool = True,
    audio_stream: int | None = None,
    ffmpeg: str | Path = "ffmpeg",
) -> BlurSummary:
    """Process every frame and publish only after the complete job succeeds."""
    frame_count = frames_with_faces = detections = 0
    with VideoReader(source) as reader, VideoWriter(
        output, reader.info, copy_audio=copy_audio, audio_stream=audio_stream, ffmpeg=ffmpeg,
    ) as writer:
        for frame_count, frame in enumerate(reader, 1):
            try:
                faces = detector.detect(frame.image)
                count = len(faces)
            except Exception as exc:
                raise FrameProcessingError(f"Face detection failed on frame {frame_count}.") from exc
            try:
                processed = blur(frame.image, faces)
                if not isinstance(processed, np.ndarray):
                    raise TypeError("Face blurring must return an image array.")
                if processed.shape != frame.image.shape or processed.dtype != frame.image.dtype:
                    raise ValueError("Face blurring must preserve the frame shape and type.")
            except Exception as exc:
                raise FrameProcessingError(f"Face blurring failed on frame {frame_count}.") from exc
            writer.write(replace(frame, image=processed))
            frames_with_faces += bool(count)
            detections += count
    return BlurSummary(frame_count, frames_with_faces, detections)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", type=Path, required=True, help="Path to the March 2023 YuNet ONNX file.")
    parser.add_argument("--confidence", type=float, default=0.80)
    parser.add_argument("--padding", type=float, default=0.25, help="Padding added to each side as a box fraction.")
    audio = parser.add_mutually_exclusive_group()
    audio.add_argument("--no-audio", action="store_true")
    audio.add_argument("--audio-stream", type=int, help="Absolute input stream index of the AAC track to copy.")
    parser.add_argument("--ffmpeg", default="ffmpeg", help="FFmpeg executable to use for audio stream copy.")
    args = parser.parse_args(argv)

    try:
        summary = blur_video(
            args.source, args.output, YuNetDetector(args.model, confidence=args.confidence),
            GaussianFaceBlur(padding=args.padding), copy_audio=not args.no_audio,
            audio_stream=args.audio_stream, ffmpeg=args.ffmpeg,
        )
    except (FaceDetectionError, FrameProcessingError, VideoIOError, ValueError, OSError) as exc:
        print(f"Face-blur job failed. {exc}", file=sys.stderr)
        return 1

    print(f"Processed {summary.frames_processed} frames.")
    if summary.detections:
        print(f"Blurred {summary.detections} detections across {summary.frames_with_faces} frames.")
    else:
        print("No faces detected. No face regions were blurred.")
    print("Review the output for missed faces before sharing.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
