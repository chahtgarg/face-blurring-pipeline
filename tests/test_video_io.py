"""Integration tests using short FFmpeg-generated fixtures."""

import json
import subprocess
import tempfile
import unittest
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

import numpy as np

from video_io import AudioStream, VideoIOError, VideoReader, VideoWriter


def run(*arguments: str) -> str:
    result = subprocess.run(arguments, capture_output=True, text=True, encoding="utf-8")
    if result.returncode:
        raise AssertionError(f"{arguments[0]} failed ({result.returncode}): {result.stderr}")
    return result.stdout


def make_fixture(path: Path, *arguments: str) -> None:
    run("ffmpeg", "-nostdin", "-v", "error", "-n", *arguments, str(path))


def audio_packets(path: Path, stream: str = "a:0") -> dict:
    result = json.loads(run(
        "ffprobe", "-v", "error", "-select_streams", stream, "-show_streams",
        "-show_packets", "-show_data_hash", "SHA256", "-show_entries",
        "packet=pts,dts,duration,data_hash:stream=codec_name,sample_rate,channels,time_base,start_pts",
        "-of", "json", str(path),
    ))
    # The MP4 muxer can mark the sole output audio track as the default.
    for track in result["streams"]:
        track.pop("disposition", None)
    return result


def read_timeline(path: Path) -> list[tuple[int, int]]:
    with VideoReader(path) as reader:
        return [(frame.pts, frame.duration) for frame in reader]


class VideoIOTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        directory = tempfile.TemporaryDirectory(prefix="video-io-synthetic-")
        cls.addClassCleanup(directory.cleanup)
        cls.root = Path(directory.name)
        cls.silent = cls.root / "fractional.mp4"
        cls.variable = cls.root / "variable.mp4"
        cls.multiple = cls.root / "multiple.mp4"
        cls.rotated = cls.root / "rotated.mp4"
        cls.truncated = cls.root / "truncated.mp4"
        make_fixture(cls.silent, "-f", "lavfi", "-i",
                     "testsrc2=size=160x120:rate=30000/1001", "-frames:v", "12",
                     "-c:v", "libx264", "-threads:v", "1", "-pix_fmt", "yuv420p",
                     "-video_track_timescale", "30000")
        make_fixture(cls.variable, "-f", "lavfi", "-i", "testsrc2=size=160x120:rate=12:duration=2",
                     "-itsoffset", "0.5", "-f", "lavfi", "-i",
                     "sine=frequency=440:sample_rate=48000:duration=1.3",
                     "-map", "0:v:0", "-map", "1:a:0", "-vf", "select='not(eq(mod(n,4),1))',setpts=PTS+3",
                     "-fps_mode", "vfr", "-c:v", "libx264", "-threads:v", "1",
                     "-c:a", "aac", "-video_track_timescale", "12000",
                     "-metadata", "title=Synthetic source metadata")
        make_fixture(cls.multiple, "-i", str(cls.variable), "-f", "lavfi", "-i",
                     "sine=frequency=880:sample_rate=48000:duration=1",
                     "-map", "0:v:0", "-map", "0:a:0", "-map", "1:a:0", "-c:v", "copy",
                     "-c:a:0", "copy", "-c:a:1", "aac")
        make_fixture(cls.rotated, "-display_rotation", "90", "-i", str(cls.silent), "-c", "copy")
        make_fixture(cls.truncated, "-i", str(cls.silent), "-c", "copy", "-movflags", "+faststart")
        with cls.truncated.open("r+b") as damaged:
            damaged.truncate(cls.truncated.stat().st_size // 2)

    def test_fractional_cfr_and_writer_uses_submitted_pixels(self):
        destination = self.root / "black output.mp4"
        with VideoReader(self.silent) as reader:
            self.assertEqual((reader.info.width, reader.info.height), (160, 120))
            self.assertEqual(reader.info.codec, "h264")
            self.assertEqual(reader.info.average_rate, Fraction(30000, 1001))
            self.assertEqual(reader.info.time_base, Fraction(1, 30000))
            self.assertEqual(reader.info.audio_streams, ())
            with VideoWriter(destination, reader.info) as writer:
                for frame in reader:
                    self.assertEqual(frame.image.shape, (120, 160, 3))
                    self.assertEqual(frame.image.dtype, np.uint8)
                    writer.write(replace(frame, image=np.zeros_like(frame.image)))
                self.assertFalse(destination.exists())
        with VideoReader(destination) as reader:
            self.assertEqual(reader.info.average_rate, Fraction(30000, 1001))
            self.assertEqual(reader.info.audio_streams, ())
            for index, frame in enumerate(reader):
                self.assertEqual((frame.pts, frame.duration), (index * 1001, 1001))
                self.assertLessEqual(frame.image.max(), 2)
            self.assertEqual(index + 1, 12)

    def test_variable_timing_with_nonzero_starts_and_bit_exact_audio(self):
        destination = self.root / "variable output.mp4"
        with VideoReader(self.variable) as reader:
            self.assertEqual(reader.info.audio_streams, (AudioStream(1, "aac"),))
            self.assertEqual(reader.info.start_pts, 3000)
            with VideoWriter(destination, reader.info) as writer:
                for frame in reader:
                    writer.write(frame)
        timeline = read_timeline(destination)
        self.assertEqual(timeline, read_timeline(self.variable))
        self.assertEqual([pts for pts, _ in timeline],
                         [(index + 3) * 1000 for index in range(24) if index % 4 != 1])
        self.assertEqual(timeline[-1][1], 1000)
        source_audio = audio_packets(self.variable)
        self.assertGreater(source_audio["streams"][0]["start_pts"], 0)
        self.assertGreater(len(source_audio["packets"]), 0)
        self.assertIn("data_hash", source_audio["packets"][0])
        self.assertEqual(audio_packets(destination), source_audio)
        metadata = json.loads(run("ffprobe", "-v", "error", "-show_entries",
                                  "format_tags=title", "-of", "json", str(destination)))
        self.assertNotIn("title", metadata["format"].get("tags", {}))

    def test_audio_selection_or_explicit_omission(self):
        selected = self.root / "selected.mp4"
        muted = self.root / "muted.mp4"
        with VideoReader(self.multiple) as reader:
            self.assertEqual(len(reader.info.audio_streams), 2)
            with self.assertRaisesRegex(VideoIOError, "Select one audio"):
                VideoWriter(selected, reader.info)
            with self.assertRaisesRegex(VideoIOError, "No audio stream"):
                VideoWriter(selected, reader.info, audio_stream=9)
            index = reader.info.audio_streams[1].index
            with VideoWriter(selected, reader.info, audio_stream=index) as writer:
                for frame in reader:
                    writer.write(frame)
        with VideoReader(self.multiple) as reader, VideoWriter(muted, reader.info, copy_audio=False) as writer:
            for frame in reader:
                writer.write(frame)
        self.assertEqual(audio_packets(selected), audio_packets(self.multiple, "a:1"))
        self.assertEqual(read_timeline(muted), read_timeline(self.multiple))
        with VideoReader(muted) as reader:
            self.assertEqual(reader.info.audio_streams, ())

    def test_rejects_missing_corrupt_and_rotated_inputs(self):
        invalid = self.root / "invalid.mp4"
        invalid.write_bytes(b"invalid MP4")
        for path, message in [(self.root / "missing.mp4", "does not exist"),
                              (invalid, "Could not open")]:
            with self.subTest(path=path), self.assertRaisesRegex(VideoIOError, message):
                with VideoReader(path):
                    pass
        with VideoReader(self.rotated) as reader:
            with self.assertRaisesRegex(VideoIOError, "display transforms"):
                next(iter(reader))

    def test_no_overwrite_and_missing_output_directory(self):
        existing = self.root / "existing.mp4"
        existing.write_bytes(b"keep")
        with VideoReader(self.silent) as reader:
            for path, message in [
                (self.silent, "differ from the source"),
                (existing, "new MP4"),
                (self.root / "missing-dir" / "out.mp4", "directory does not exist"),
            ]:
                with self.subTest(path=path), self.assertRaisesRegex(VideoIOError, message):
                    with VideoWriter(path, reader.info):
                        pass
        self.assertEqual(existing.read_bytes(), b"keep")

    def test_failed_or_incomplete_writes_do_not_publish(self):
        for error, message in [("shape", "source dimensions"), ("pts", "Invalid frame timestamps"),
                               ("incomplete", "empty or incomplete")]:
            output = self.root / f"{error}.mp4"
            with self.subTest(error=error), VideoReader(self.silent) as reader:
                with self.assertRaisesRegex(VideoIOError, message):
                    with VideoWriter(output, reader.info) as writer:
                        first = next(iter(reader))
                        writer.write(first)
                        if error == "shape":
                            writer.write(replace(first, image=first.image[0:1]))
                        elif error == "pts":
                            writer.write(first)
                self.assertFalse(output.exists())
                self.assertEqual(list(self.root.glob(".video-*")), [])

    def test_failure_during_mux_cleans_up_staging(self):
        output = self.root / "failed mux.mp4"
        # Give the muxer a missing audio source while retaining valid decoded video.
        with VideoReader(self.variable) as reader:
            info = replace(reader.info, path=self.root / "missing audio.mp4")
            with self.assertRaisesRegex(VideoIOError, "audio stream copy failed"):
                with VideoWriter(output, info) as writer:
                    for frame in reader:
                        writer.write(frame)
        self.assertFalse(output.exists())
        self.assertEqual(list(self.root.glob(".video-*")), [])

    def test_truncated_input_does_not_publish(self):
        output = self.root / "truncated output.mp4"
        with VideoReader(self.truncated) as reader:
            with self.assertRaises(VideoIOError):
                with VideoWriter(output, reader.info) as writer:
                    for frame in reader:
                        writer.write(frame)
        self.assertFalse(output.exists())
        self.assertEqual(list(self.root.glob(".video-*")), [])


if __name__ == "__main__":
    unittest.main()
