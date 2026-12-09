"""Generate, run and verify the public-image Android video benchmark fixture."""

import argparse
import json
import os
import subprocess
from hashlib import file_digest
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np

from face_detection import YuNetDetector
from video_io import VideoReader


SIZE = 512
FPS = 25
FRAMES = 125
FIXTURES = Path(".venv/smoke-data")
APP = "org.faceblur.day11"


def blank(index):
    return 50 <= index < 75


def create(path, ffmpeg):
    source = cv2.imread(str(FIXTURES / "astronaut.png"))
    if source is None or source.shape != (512, 512, 3):
        raise ValueError("Prepare the Day 11 astronaut fixture first.")
    image = cv2.resize(source, (448, 448), interpolation=cv2.INTER_AREA)
    command = [ffmpeg, "-hide_banner", "-loglevel", "error", "-xerror", "-n",
               "-f", "rawvideo", "-pixel_format", "bgr24", "-video_size", f"{SIZE}x{SIZE}",
               "-framerate", str(FPS), "-i", "pipe:0", "-an", "-vf",
               "scale=out_color_matrix=bt601:out_range=tv,format=yuv420p,"
               "setparams=range=limited:color_primaries=smpte170m:color_trc=bt709:colorspace=smpte170m",
               "-c:v", "libx264", "-preset", "medium", "-crf", "16", "-threads", "1",
               "-bf", "0", "-g", "25", "-color_range", "tv", "-colorspace", "smpte170m",
               "-color_primaries", "smpte170m", "-color_trc", "bt709",
               "-movflags", "+write_colr", "-video_track_timescale", "1000000", str(path)]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        with encoder.stdin as stream:
            for index in range(FRAMES):
                frame = np.full((SIZE, SIZE, 3), 25, np.uint8)
                if not blank(index):
                    left, top = 8 + index % 49, 16 + index % 33
                    frame[top:top + 448, left:left + 448] = image
                stream.write(frame.tobytes())
        if encoder.wait():
            raise RuntimeError("Fixture encoding failed.")


def stage_input(source, commands, run, *, name="day12-input.mp4"):
    if name not in ("day12-input.mp4", "det_500m.onnx"):
        raise ValueError("Unknown benchmark input name.")
    staged = f"/data/local/tmp/faceblur-day12-{run}"
    subprocess.run([*commands, "shell", "run-as", APP, "mkdir", "-p", "files"], check=True)
    subprocess.run([*commands, "push", str(source), staged], check=True)
    try:
        subprocess.run([*commands, "shell",
                        f"cat {staged} | run-as {APP} sh -c 'cat > files/{name}'"],
                       check=True)
    finally:
        subprocess.run([*commands, "shell", "rm", "-f", staged], check=True)
    remote_digest = subprocess.run(
        [*commands, "shell", "run-as", APP, "sha256sum", f"files/{name}"],
        check=True, capture_output=True, text=True,
    ).stdout.split()[0]
    with source.open("rb") as video:
        if file_digest(video, "sha256").hexdigest() != remote_digest:
            raise RuntimeError("ADB transfer changed the fixture bytes.")


def run_on_device(source, output, adb, *, audit=(), settings=None, detector="yunet"):
    run = uuid4().hex[:12]
    commands = [adb, "-d"]
    stage_input(source, commands, run)
    arguments = ["-e", "audit", ",".join(map(str, audit))] if audit else []
    arguments += ["-e", "detector", detector]
    if settings is not None:
        confidence, padding, width = settings
        arguments += ["-e", "confidence", str(confidence), "-e", "padding", str(padding),
                      "-e", "inference_width", str(width)]
    response = subprocess.run(
        [*commands, "shell", "am", "instrument", "-w", "-r", "-e", "run", run,
         *arguments, f"{APP}/.VideoProbe"],
        check=True, capture_output=True, text=True,
    ).stdout
    print(response, flush=True)
    prefix = "INSTRUMENTATION_RESULT: day12_result="
    data = next((line.removeprefix(prefix) for line in response.splitlines()
                 if line.startswith(prefix)), None)
    if data is None or "INSTRUMENTATION_CODE: -1" not in response.splitlines():
        raise RuntimeError("The phone did not produce a verified video.")
    result = json.loads(data)
    file_name = result["output"]
    if file_name != f"day12-{run}.mp4":
        raise ValueError("Unexpected app output path.")
    with output.open("xb") as video:
        subprocess.run([*commands, "exec-out", "run-as", APP, "cat", f"files/{file_name}"],
                       stdout=video, check=True)
    remote_digest = subprocess.run(
        [*commands, "shell", "run-as", APP, "sha256sum", f"files/{file_name}"],
        check=True, capture_output=True, text=True,
    ).stdout.split()[0]
    with output.open("rb") as video:
        if file_digest(video, "sha256").hexdigest() != remote_digest:
            raise RuntimeError("ADB retrieval changed the export bytes.")
    return result


def edge_energy(roi):
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_32F).var())


def verify(source, output, contact_sheet):
    ratios, background_difference, blanks = [], [], []
    sample_frames = {6, 48, 62, 79, 120}
    previews = []
    cv2.setNumThreads(1)
    detector = YuNetDetector(FIXTURES / "face_detection_yunet_2023mar.onnx")
    with VideoReader(source) as original, VideoReader(output) as exported:
        a, b = original.info, exported.info
        if (a.width, a.height, b.width, b.height, a.frame_count, b.frame_count) != (
            SIZE, SIZE, SIZE, SIZE, FRAMES, FRAMES
        ) or a.audio_streams or b.audio_streams:
            raise ValueError("Unexpected fixture dimensions, frame count or audio.")
        if a.average_rate != FPS or b.average_rate != FPS:
            raise ValueError("Frame rate changed.")
        for index, (x, y) in enumerate(zip(original, exported, strict=True)):
            if (x.pts * x.time_base != y.pts * y.time_base
                    or x.duration * x.time_base != y.duration * y.time_base):
                raise ValueError(f"Timeline changed at frame {index}.")
            full_difference = cv2.absdiff(x.image, y.image)
            if blank(index):
                blanks.append(float(full_difference.mean()))
                if detector.detect(x.image):
                    raise ValueError(f"Unexpected Windows reference detection in blank frame {index}.")
            else:
                faces = detector.detect(x.image)
                if len(faces) != 1:
                    raise ValueError(f"Expected one Windows reference face in frame {index}.")
                face = faces[0]
                left, top = round(face.x), round(face.y)
                right, bottom = round(face.x + face.width), round(face.y + face.height)
                roi = np.s_[top:bottom, left:right]
                ratios.append(edge_energy(y.image[roi]) / edge_energy(x.image[roi]))
                outside = np.ones(x.image.shape[:2], dtype=bool)
                outside[max(0, top - 40):bottom + 40, max(0, left - 40):right + 40] = False
                background_difference.append(float(full_difference[outside].mean()))
            if index in sample_frames:
                pair = np.hstack([cv2.resize(img, (240, 240)) for img in (x.image, y.image)])
                cv2.putText(pair, f"{index:03d} input / output", (8, 24), cv2.FONT_HERSHEY_SIMPLEX,
                            0.55, (255, 255, 255), 1, cv2.LINE_AA)
                previews.append(pair)
    if len(ratios) != 100 or len(blanks) != 25 or max(ratios) >= 0.20:
        raise ValueError(f"Face-blur checks failed: {len(ratios)} faces, max edge-energy ratio {max(ratios):.3f}.")
    if max(background_difference) > 9 or max(blanks) > 3:
        raise ValueError("Unexpected large changes away from the face or on the blank control.")
    if contact_sheet and not cv2.imwrite(str(contact_sheet), np.vstack(previews)):
        raise OSError(f"Could not write {contact_sheet}")
    print(json.dumps(dict(frames=FRAMES, average_fps=FPS, seconds=FRAMES / FPS,
                          comparison_faces=len(ratios), blank_frames=len(blanks),
                          mean_face_edge_energy_ratio=np.mean(ratios),
                          maximum_face_edge_energy_ratio=max(ratios),
                          mean_background_absolute_difference=np.mean(background_difference),
                          max_blank_absolute_difference=max(blanks))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fixture = commands.add_parser("create")
    fixture.add_argument("input", type=Path)
    fixture.add_argument("--ffmpeg", default="ffmpeg")
    run = commands.add_parser("run")
    run.add_argument("input", type=Path)
    run.add_argument("output", type=Path)
    run.add_argument("--adb", default=str(Path(os.environ.get("LOCALAPPDATA", ".")) /
                                           "Android/Sdk/platform-tools/adb.exe"))
    check = commands.add_parser("verify")
    check.add_argument("input", type=Path)
    check.add_argument("output", type=Path)
    check.add_argument("--contact-sheet", type=Path)
    args = parser.parse_args()
    if args.command == "create":
        create(args.input, args.ffmpeg)
    elif args.command == "run":
        run_on_device(args.input, args.output, args.adb)
    else:
        verify(args.input, args.output, args.contact_sheet)


if __name__ == "__main__":
    main()
