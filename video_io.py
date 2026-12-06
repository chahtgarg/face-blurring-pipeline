"""Sequential, timestamp-aware video I/O for local SDR MP4 files."""

from __future__ import annotations

import hashlib
import os
import shutil
import struct
import subprocess
from dataclasses import dataclass
from fractions import Fraction
from itertools import zip_longest
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Iterator

import av
import numpy as np


class VideoIOError(RuntimeError):
    """The requested media operation could not be completed safely."""


@dataclass(frozen=True)
class AudioStream:
    index: int
    codec: str


@dataclass(frozen=True)
class VideoInfo:
    path: Path
    width: int
    height: int
    codec: str
    time_base: Fraction
    average_rate: Fraction | None
    start_pts: int | None
    duration: int | None
    frame_count: int | None
    audio_streams: tuple[AudioStream, ...]


@dataclass(frozen=True)
class VideoFrame:
    """A BGR uint8 image and its timing in integer ticks of time_base."""

    image: np.ndarray
    pts: int
    time_base: Fraction
    duration: int


def _fraction(value) -> Fraction:
    return Fraction(value.numerator, value.denominator)


class VideoReader:
    """Open a local MP4 and iterate over its decoded frames once."""

    def __init__(self, path: str | Path):
        self.path = Path(path).resolve()
        self._container = None
        self._started = False
        self.info: VideoInfo

    def __enter__(self) -> VideoReader:
        if self._container is not None:
            raise VideoIOError("The reader is already open.")
        if not self.path.is_file():
            raise VideoIOError(f"Input file does not exist or is not a file: {self.path}")
        if self.path.suffix.lower() != ".mp4":
            raise VideoIOError("The reader currently accepts local MP4 files.")
        try:
            self._container = av.open(str(self.path), mode="r")
            if "mp4" not in self._container.format.name.split(","):
                raise VideoIOError("The input is not recognized as an MP4-family file.")
            if len(self._container.streams.video) != 1:
                raise VideoIOError("Expected exactly one video stream.")
            stream = self._container.streams.video[0]
            if stream.disposition & av.stream.Disposition.attached_pic:
                raise VideoIOError("Attached cover art is not a video stream.")
            context = stream.codec_context
            context.thread_count = 1
            if not stream.time_base or not context.width or not context.height:
                raise VideoIOError("The video is missing dimensions or a time base.")
            if stream.sample_aspect_ratio and _fraction(stream.sample_aspect_ratio) != 1:
                raise VideoIOError("Non-square video pixels are not supported.")
            self.info = VideoInfo(
                self.path, context.width, context.height, context.name,
                _fraction(stream.time_base),
                _fraction(stream.average_rate) if stream.average_rate else None,
                stream.start_time, stream.duration, stream.frames or None,
                tuple(AudioStream(s.index, s.codec_context.name) for s in self._container.streams.audio),
            )
            self._started = False
        except (av.FFmpegError, OSError, VideoIOError) as exc:
            self.__exit__(None, None, None)
            if isinstance(exc, VideoIOError):
                raise
            raise VideoIOError(f"Could not open video: {self.path}") from exc
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        if self._container is not None:
            self._container.close()
            self._container = None

    def __iter__(self) -> Iterator[VideoFrame]:
        if self._container is None or self._started:
            raise VideoIOError("Video frames can be read once per open reader.")
        self._started = True
        last_pts = None
        previous = None
        count = 0
        try:
            for frame in self._container.decode(video=0):
                if frame.is_corrupt:
                    raise VideoIOError("The decoder flagged a corrupt video frame.")
                if (frame.width, frame.height) != (self.info.width, self.info.height):
                    raise VideoIOError("Video dimensions changed during decoding.")
                if frame.rotation or any(item.name == "DISPLAYMATRIX" for item in frame.side_data):
                    raise VideoIOError("Video display transforms are not supported.")
                if frame.format.name not in {"yuv420p", "yuvj420p"} or frame.color_trc in {16, 18}:
                    raise VideoIOError("Expected 8-bit SDR 4:2:0 video.")
                if (
                    frame.pts is None or not frame.time_base
                    or _fraction(frame.time_base) != self.info.time_base
                    or frame.pts < 0 or (last_pts is not None and frame.pts <= last_pts)
                ):
                    raise VideoIOError("Expected increasing, non-negative PTS in the source time base.")
                last_pts = frame.pts
                count += 1
                # Presentation order determines spacing, even when packet durations
                # describe decode order due to B-frame reordering.
                if previous is not None:
                    yield self._make_frame(previous, frame.pts - previous.pts)
                previous = frame
            if not count or (self.info.frame_count is not None and count != self.info.frame_count):
                raise VideoIOError("Decoded frame count does not match the input video.")
            if self.info.start_pts is not None and self.info.duration is not None:
                duration = self.info.start_pts + self.info.duration - previous.pts
            else:
                duration = previous.duration
            if not duration or duration < 0:
                raise VideoIOError("Could not determine the final video frame duration.")
            yield self._make_frame(previous, duration)
        except (av.FFmpegError, OSError) as exc:
            raise VideoIOError(f"Could not decode video: {self.path}") from exc

    def _make_frame(self, frame: av.VideoFrame, duration: int) -> VideoFrame:
        return VideoFrame(frame.to_ndarray(format="bgr24"), frame.pts, self.info.time_base, duration)


class VideoWriter:
    """Encode a complete sequence of source-timed frames to a new MP4."""

    def __init__(
        self, path: str | Path, source: VideoInfo, *,
        copy_audio: bool = True, audio_stream: int | None = None,
        ffmpeg: str | Path = "ffmpeg",
    ):
        target = Path(path).absolute()
        self.path = target.parent.resolve() / target.name
        self.source = source
        self._ffmpeg = str(ffmpeg)
        self._audio = self._select_audio(copy_audio, audio_stream)
        self._used = False
        self._active = False
        self._failed = False
        self._count = 0
        self._last_pts: int | None = None
        self._last_duration = 0
        self._timeline = hashlib.sha256()
        self._pending_durations: dict[int, int] = {}

    def _select_audio(self, copy_audio: bool, index: int | None) -> AudioStream | None:
        if not copy_audio:
            if index is not None:
                raise VideoIOError("An audio stream cannot be selected when audio is disabled.")
            return None
        streams = self.source.audio_streams
        if index is not None:
            streams = tuple(stream for stream in streams if stream.index == index)
            if not streams:
                raise VideoIOError(f"No audio stream at input stream index {index}.")
        if len(streams) > 1:
            raise VideoIOError("Select one audio stream explicitly or disable audio.")
        if streams and streams[0].codec != "aac":
            raise VideoIOError("Audio stream copy currently supports AAC. Set copy_audio=False to omit it.")
        return streams[0] if streams else None

    def __enter__(self) -> VideoWriter:
        if self._used:
            raise VideoIOError("A video writer can be opened only once.")
        self._used = True
        if self.path.resolve() == self.source.path:
            raise VideoIOError("Output must differ from the source video.")
        if self.path.exists() or self.path.is_symlink() or self.path.suffix.lower() != ".mp4":
            raise VideoIOError("Output must be a new MP4 file.")
        if not self.path.parent.is_dir():
            raise VideoIOError(f"Output directory does not exist: {self.path.parent}")
        if not (
            self.source.width > 0 and self.source.width % 2 == 0
            and self.source.height > 0 and self.source.height % 2 == 0
            and self.source.time_base.numerator == 1
        ):
            raise VideoIOError("Output requires positive even dimensions and an MP4-compatible time base.")
        if self._audio:
            resolved = shutil.which(self._ffmpeg)
            if resolved is None:
                raise VideoIOError("FFmpeg is required on PATH or by explicit path to copy audio.")
            self._ffmpeg = resolved

        self._temp = None
        self._container = None
        try:
            self._temp = TemporaryDirectory(prefix=".video-", dir=self.path.parent)
            self._staging = Path(self._temp.name) / "video.mp4"
            self._container = av.open(
                str(self._staging), mode="w", format="mp4",
                options={"video_track_timescale": str(self.source.time_base.denominator)},
            )
            self._stream = self._container.add_stream(
                "libx264", rate=self.source.average_rate or Fraction(30),
                options={"preset": "veryfast", "tune": "zerolatency", "crf": "18"},
            )
            self._stream.width = self.source.width
            self._stream.height = self.source.height
            self._stream.pix_fmt = "yuv420p"
            self._stream.time_base = self.source.time_base
            self._stream.codec_context.time_base = self.source.time_base
            self._stream.codec_context.thread_count = 1
        except (av.FFmpegError, OSError, ValueError) as exc:
            try:
                self._close_encoder()
            finally:
                if self._temp is not None:
                    self._temp.cleanup()
            raise VideoIOError(f"Could not initialize output: {self.path}") from exc
        self._active = True
        return self

    def _close_encoder(self) -> None:
        if self._container is not None:
            container, self._container = self._container, None
            container.close()

    def write(self, frame: VideoFrame) -> None:
        if not self._active or self._failed:
            raise VideoIOError("The video writer is closed or has failed.")
        try:
            if frame.image.dtype != np.uint8 or frame.image.shape != (
                self.source.height, self.source.width, 3
            ):
                raise VideoIOError("Expected a BGR uint8 frame at the source dimensions.")
            if (
                frame.time_base != self.source.time_base or type(frame.pts) is not int
                or not 0 <= frame.pts < 2**63 or type(frame.duration) is not int
                or not 0 < frame.duration < 2**63
                or (self._last_pts is not None and frame.pts <= self._last_pts)
            ):
                raise VideoIOError("Invalid frame timestamps for this output.")
            encoded = av.VideoFrame.from_ndarray(frame.image, format="bgr24")
            encoded.pts = frame.pts
            encoded.time_base = frame.time_base
            encoded.duration = frame.duration
            self._pending_durations[frame.pts] = frame.duration
            self._mux_video(self._stream.encode(encoded))
            # With the selected encoder settings the queue should remain very small.
            if len(self._pending_durations) > 32:
                raise VideoIOError("Video encoder exceeded its allowed frame backlog.")
            self._timeline.update(struct.pack(">q", frame.pts))
            self._last_pts = frame.pts
            self._last_duration = frame.duration
            self._count += 1
        except BaseException as exc:
            self._failed = True
            if isinstance(exc, (av.FFmpegError, OSError, ValueError)):
                raise VideoIOError("Could not encode or mux a video frame.") from exc
            raise

    def _mux_video(self, packets) -> None:
        for packet in packets:
            if packet.pts not in self._pending_durations:
                raise VideoIOError("Encoder returned an unexpected video timestamp.")
            packet.duration = self._pending_durations.pop(packet.pts)
            self._container.mux(packet)

    def _copy_audio(self) -> Path:
        muxed = self._staging.with_name("muxed.mp4")
        log_path = self._staging.with_name("ffmpeg.log")
        with log_path.open("w+b") as log:
            result = subprocess.run(
                [self._ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error",
                 "-xerror", "-n", "-copyts", "-i", str(self._staging), "-i", str(self.source.path),
                 "-map", "0:v:0", "-map", f"1:{self._audio.index}",
                 "-map_metadata", "-1", "-map_metadata:s", "-1", "-map_chapters", "-1",
                 "-c", "copy", "-avoid_negative_ts", "disabled",
                 "-video_track_timescale", str(self.source.time_base.denominator), str(muxed)],
                stdout=subprocess.DEVNULL, stderr=log, check=False,
            )
            if result.returncode:
                log.seek(max(0, log.tell() - 4096))
                details = log.read().decode("utf-8", errors="replace").strip()
                raise VideoIOError(f"FFmpeg audio stream copy failed: {details}")
        return muxed

    def _verify(self, candidate: Path) -> None:
        with av.open(str(candidate), mode="r") as output:
            if len(output.streams.video) != 1 or len(output.streams.audio) != int(bool(self._audio)):
                raise VideoIOError("Output contains an unexpected number of streams.")
            stream = output.streams.video[0]
            if (
                _fraction(stream.time_base) != self.source.time_base
                or (stream.width, stream.height) != (self.source.width, self.source.height)
            ):
                raise VideoIOError("Output video dimensions or time base changed.")
            timeline = hashlib.sha256()
            count = 0
            last_duration = None
            for packet in output.demux(stream):
                if packet.pts is not None:
                    timeline.update(struct.pack(">q", packet.pts))
                    count += 1
                    last_duration = packet.duration
            if (
                count != self._count or timeline.digest() != self._timeline.digest()
                or last_duration != self._last_duration
            ):
                raise VideoIOError("Output video PTS or final frame duration changed.")

        if self._audio is not None:
            # Use an independent demux pass so audio validation also stays bounded.
            with av.open(str(self.source.path), mode="r") as source, av.open(str(candidate), mode="r") as output:
                original = source.streams[self._audio.index]
                copied = output.streams.audio[0]
                if (
                    copied.codec_context.name != original.codec_context.name
                    or copied.codec_context.extradata != original.codec_context.extradata
                    or copied.time_base != original.time_base
                    or copied.start_time != original.start_time
                ):
                    raise VideoIOError("Output audio format or start time changed.")
                original_packets = (packet for packet in source.demux(original) if packet.size)
                copied_packets = (packet for packet in output.demux(copied) if packet.size)
                packet_count = 0
                for before, after in zip_longest(original_packets, copied_packets):
                    if before is None or after is None or (
                        (before.pts, before.dts, before.duration) != (after.pts, after.dts, after.duration)
                        or bytes(before) != bytes(after)
                    ):
                        raise VideoIOError("Output audio packet timing or payload changed.")
                    packet_count += 1
                if not packet_count:
                    raise VideoIOError("The selected audio stream contains no packets.")

    def __exit__(self, exc_type, exc, traceback) -> None:
        self._active = False
        try:
            if exc_type is not None or self._failed:
                if exc_type is None:
                    raise VideoIOError("Cannot publish after a failed write.")
                return
            if not self._count or (
                self.source.frame_count is not None and self._count != self.source.frame_count
            ):
                raise VideoIOError("Cannot publish an empty or incomplete video.")
            self._mux_video(self._stream.encode(None))
            if self._pending_durations:
                raise VideoIOError("Video encoder did not emit all submitted frames.")
            self._close_encoder()
            candidate = self._copy_audio() if self._audio else self._staging
            self._verify(candidate)
            # Both publication methods fail if a concurrent writer created the destination.
            if os.name == "nt":
                candidate.rename(self.path)
            else:
                os.link(candidate, self.path)
        except (av.FFmpegError, OSError) as error:
            raise VideoIOError(f"Could not finalize output: {self.path}") from error
        finally:
            try:
                self._close_encoder()
            finally:
                self._temp.cleanup()
