"""Exercise real YuNet inference on a public portrait and generated MP4s."""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

import cv2
import numpy as np

from blur_faces import FrameProcessingError, blur_video
from face_blurring import GaussianFaceBlur
from face_detection import FaceDetection, FaceDetectionError, YuNetDetector
from video_io import VideoReader


PROJECT = Path(__file__).resolve().parents[1]
FIXTURES = PROJECT / ".venv" / "smoke-data"
MODEL = FIXTURES / "face_detection_yunet_2023mar.onnx"
IMAGE = FIXTURES / "astronaut.png"


def create_clip(path: Path, frames: list[np.ndarray], *, variable_with_audio: bool = False) -> None:
    height, width = frames[0].shape[:2]
    command = ["ffmpeg", "-nostdin", "-v", "error", "-n", "-f", "rawvideo",
               "-pixel_format", "bgr24", "-video_size", f"{width}x{height}",
               "-framerate", "8", "-i", "pipe:0"]
    if variable_with_audio:
        command += ["-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=0.5"]
    command += ["-map", "0:v:0"]
    if variable_with_audio:
        command += ["-map", "1:a:0", "-c:a", "aac",
                    "-vf", "select='not(eq(n,2))'", "-fps_mode", "vfr"]
    command += ["-c:v", "libx264", "-threads:v", "1", "-pix_fmt", "yuv420p",
                "-video_track_timescale", "8000", str(path)]
    subprocess.run(command, input=b"".join(frame.tobytes() for frame in frames), check=True)


def audio_packet_signatures(path: Path) -> bytes:
    return subprocess.check_output(
        ["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_packets",
         "-show_data_hash", "SHA256", "-show_entries", "packet=pts,dts,duration,data_hash",
         "-of", "compact=p=0", str(path)]
    )


class FaceBlurringTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.portrait = cv2.imread(str(IMAGE))
        if cls.portrait is None or not MODEL.is_file():
            raise RuntimeError("Download the public astronaut image and YuNet model using the README.")
        cls.two_faces = np.hstack((cls.portrait, cls.portrait))
        blank = np.zeros_like(cls.two_faces)
        scratch = tempfile.TemporaryDirectory(prefix="face-blur-public-fixtures-")
        cls.addClassCleanup(scratch.cleanup)
        cls.root = Path(scratch.name)
        cls.mixed = cls.root / "two faces and blank.mp4"
        cls.no_faces = cls.root / "blank 320x240.mp4"
        create_clip(cls.mixed, [cls.two_faces, blank, cls.two_faces, cls.two_faces],
                    variable_with_audio=True)
        small_blank = np.zeros((240, 320, 3), dtype=np.uint8)
        create_clip(cls.no_faces, [small_blank, small_blank])

    def test_yunet_detects_multiple_faces_and_updates_input_dimensions(self):
        detector = YuNetDetector(MODEL)
        for image, expected in [
            (self.portrait, 1),
            (np.zeros((240, 320, 3), dtype=np.uint8), 0),
            (self.two_faces, 2),
            (self.portrait, 1),
        ]:
            with self.subTest(shape=image.shape, expected=expected):
                boxes = sorted(detector.detect(image), key=lambda box: box.x)
                self.assertEqual(len(boxes), expected)
                for index, box in enumerate(boxes):
                    self.assertTrue(170 < box.x - index * 512 < 200)
                    self.assertTrue(50 < box.y < 85)
                    self.assertTrue(75 < box.width < 110 and 90 < box.height < 130)
                    self.assertGreaterEqual(box.confidence, 0.80)

    def test_yunet_distinguishes_failed_inference_from_empty_results(self):
        detector = YuNetDetector(MODEL)
        backend = Mock()
        backend.detect.return_value = (0, None)
        detector._detector = backend
        with self.assertRaisesRegex(FaceDetectionError, "unsuccessful inference"):
            detector.detect(np.zeros((320, 320, 3), dtype=np.uint8))

    def test_padding_and_clipping_obscure_pixels_beyond_the_box(self):
        image = np.repeat((np.indices((64, 64)).sum(axis=0) % 2 * 255)
                          .astype(np.uint8)[:, :, None], 3, axis=2)
        original = image.copy()
        output = GaussianFaceBlur(padding=0.50)(image, [FaceDetection(-2, 15, 20, 20, 0.9)])
        np.testing.assert_array_equal(image, original)
        np.testing.assert_array_equal(output[:, 28:], original[:, 28:])
        np.testing.assert_array_equal(output[:5], original[:5])
        self.assertTrue(np.any(output[8:13, :10] != original[8:13, :10]))
        tiny = GaussianFaceBlur(padding=0)(image, [FaceDetection(10, 10, 2, 4, 0.9)])
        self.assertFalse(np.any(tiny[10:14, 10:12]))

    def test_video_blurs_both_faces_and_preserves_blank_timestamps_and_audio(self):
        output = self.root / "blurred.mp4"
        summary = blur_video(self.mixed, output, YuNetDetector(MODEL), GaussianFaceBlur())
        self.assertEqual((summary.frames_processed, summary.frames_with_faces, summary.detections),
                         (3, 2, 4))
        with VideoReader(self.mixed) as original, VideoReader(output) as processed:
            self.assertEqual((processed.info.width, processed.info.height), (1024, 512))
            self.assertEqual(processed.info.time_base, original.info.time_base)
            pts = []
            for before, after in zip(original, processed, strict=True):
                pts.append(after.pts)
                self.assertEqual((after.pts, after.duration), (before.pts, before.duration))
                if after.pts == 1000:
                    self.assertLessEqual(after.image.max(), 2)
                    continue
                difference = cv2.absdiff(before.image, after.image)
                for offset in (0, 512):
                    self.assertGreater(difference[80:155, offset + 195:offset + 250].mean(), 12)
                    self.assertLess(difference[330:400, offset + 190:offset + 250].mean(), 5)
                self.assertGreater(difference[70:150, 162:170].mean(), 5)
            self.assertEqual(pts, [0, 1000, 3000])
        original_audio = audio_packet_signatures(self.mixed)
        self.assertIn(b"data_hash=SHA256:", original_audio)
        self.assertEqual(audio_packet_signatures(output), original_audio)

    def test_no_face_video_cli_reports_no_blur_and_requests_review(self):
        output = self.root / "blank output.mp4"
        execution = subprocess.run(
            [sys.executable, str(PROJECT / "blur_faces.py"), str(self.no_faces),
             str(output), "--model", str(MODEL), "--no-audio"],
            check=True, capture_output=True, text=True,
        )
        self.assertIn("Processed 2 frames.", execution.stdout)
        self.assertIn("No faces detected. No face regions were blurred.", execution.stdout)
        self.assertIn("Review the output for missed faces", execution.stdout)
        with VideoReader(output) as video:
            self.assertEqual((video.info.width, video.info.height), (320, 240))
            frames = list(video)
            self.assertEqual(len(frames), 2)
            self.assertTrue(all(frame.image.max() <= 2 for frame in frames))

    def test_failed_detection_or_blur_after_first_frame_aborts_publication(self):
        box = FaceDetection(175, 65, 95, 100, 0.9)
        default_blur = GaussianFaceBlur()
        for stage in ("detection", "blurring"):
            with self.subTest(stage=stage):
                output = self.root / f"failed {stage}.mp4"
                detector = Mock()
                blur = default_blur
                if stage == "detection":
                    detector.detect.side_effect = [(box,), RuntimeError("detector failed")]
                else:
                    detector.detect.return_value = (box,)
                    blur = Mock(side_effect=[np.zeros_like(self.two_faces), RuntimeError("blur failed")])
                with self.assertRaisesRegex(FrameProcessingError, f"{stage} failed on frame 2"):
                    blur_video(self.mixed, output, detector, blur)
                self.assertFalse(output.exists())
                self.assertEqual(list(self.root.glob(".video-*")), [])

    def test_missing_model_cli_exits_nonzero_without_output(self):
        output = self.root / "no model output.mp4"
        execution = subprocess.run(
            [sys.executable, str(PROJECT / "blur_faces.py"), str(self.no_faces),
             str(output), "--model", str(self.root / "missing.onnx")],
            capture_output=True, text=True,
        )
        self.assertEqual(execution.returncode, 1)
        self.assertIn("YuNet model file was not found.", execution.stderr)
        self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
