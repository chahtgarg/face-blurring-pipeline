"""Prepare, run and verify the fresh-footage Android comparison."""

import argparse
import json
import subprocess
from pathlib import Path
from uuid import uuid4

from research.day12_video_fixture import run_on_device, stage_input
from research.day13_validation import score
from research.day9_heldout import SETTINGS, file_hash


ROOT = Path(__file__).resolve().parent
SOURCES = {"city": "0.28", "pedestrians": "6.40", "lagos": "6.00",
           "earth": "0.40", "waterfall": "0"}
TRIALS = {
    "yunet25": ("yunet", 0.70, 0.25),
    "scrfd25": ("scrfd", 0.50, 0.25),
    "scrfd40": ("scrfd", 0.50, 0.40),
    "yunet40": ("yunet", 0.70, 0.40),
}
FILTER = (
    "fps=25,scale=1280:720:force_original_aspect_ratio=decrease:"
    "out_color_matrix=bt601:out_range=tv,pad=1280:720:(ow-iw)/2:(oh-ih)/2,"
    "setsar=1,format=yuv420p,"
    "setparams=range=limited:color_primaries=smpte170m:color_trc=bt709:colorspace=smpte170m"
)


def prepare(folder, ffmpeg, scene_only=None):
    for scene, start in SOURCES.items():
        if scene_only is not None and scene != scene_only:
            continue
        path = folder / f"{scene}.mp4"
        subprocess.run([ffmpeg, "-hide_banner", "-loglevel", "error", "-xerror", "-n",
                        "-ss", start, "-i", str(folder / f"{scene}.webm"), "-t", "1.6",
                        "-map", "0:v:0", "-an", "-vf", FILTER, "-c:v", "libx264", "-crf", "16",
                        "-threads", "1", "-bf", "0", "-g", "25", "-color_range", "tv", "-colorspace",
                        "smpte170m", "-color_primaries", "smpte170m", "-color_trc", "bt709",
                        "-movflags", "+write_colr", "-video_track_timescale", "1000000", str(path)],
                       check=True)
        print(scene, file_hash(path), flush=True)


def measure(folder, results, adb, model, scene_only=None):
    manifest = json.loads((ROOT / "fresh_android_labels.json").read_text(encoding="utf-8"))
    if file_hash(model) != SETTINGS["scrfd"][1]:
        raise ValueError("Expected the exact buffalo_sc SCRFD checkpoint.")
    for scene, digest in manifest["sha256"].items():
        if scene_only is not None and scene != scene_only:
            continue
        if file_hash(folder / f"{scene}.mp4") != digest:
            raise ValueError(f"The prepared {scene} fixture differs from the annotated input.")
    stage_input(model, [adb, "-d"], uuid4().hex[:12], name="det_500m.onnx")
    results.mkdir(exist_ok=False)
    for name, (detector, confidence, padding) in TRIALS.items():
        for scene, entries in manifest["labels"].items():
            if scene_only is not None and scene != scene_only:
                continue
            labels = ({int(i): faces for i, faces in entries.items()} if entries is not None
                      else {i: [] for i in range(40)})
            source = folder / f"{scene}.mp4"
            export = results / f"{name}-{scene}.mp4"
            observed = run_on_device(source, export, adb, audit=labels,
                                     settings=(confidence, padding, 640), detector=detector)
            observed["coverage"] = score(source, export, observed, labels, scale=2, fps=25)
            if entries is None:
                observed["face_free_frames_with_detections"] = sum(
                    bool(item["rectangles"]) for item in observed["mask_audit"])
            (results / f"{name}-{scene}.json").write_text(json.dumps(observed), encoding="utf-8")


def summarize(folders):
    for trial in TRIALS:
        runs = []
        for scene in SOURCES:
            candidates = [folder / f"{trial}-{scene}.json" for folder in folders]
            matches = [path for path in candidates if path.is_file()]
            if len(matches) != 1:
                raise ValueError(f"Expected exactly one verified record for {trial}/{scene}.")
            record = json.loads(matches[0].read_text(encoding="utf-8"))
            if (record["frames"] != 40 or record["duration_us"] != 1_600_000 or
                    not record["timeline_verified"]):
                raise ValueError(f"Incorrect timeline for {trial}/{scene}.")
            runs.append(record)
            print(trial, scene, record["coverage"],
                  f"{record['processing_fps']:.2f} FPS, {record['pss_max_sample_kib']} KiB PSS, "
                  f"{record['blur_ms']:.0f} ms blur")
        frames = sum(r["frames"] for r in runs)
        wall_ms = sum(r["wall_ms"] for r in runs)
        scores = {key: sum(r["coverage"][key] for r in runs) for key in
                  ("annotated", "covered", "partial", "completely_unmasked", "false_regions")}
        flagged = sum(r.get("face_free_frames_with_detections", 0) for r in runs)
        peak_pss = max(r["pss_max_sample_kib"] for r in runs)
        detect_ms = sum(r["detection_ms"] for r in runs) / frames
        print(trial, "total", scores, f"{flagged} face-free frames flagged, "
              f"{wall_ms / 1000:.2f} s, {frames * 1000 / wall_ms:.2f} FPS, "
              f"{peak_pss} KiB PSS, {detect_ms:.2f} ms detector per frame")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("folder", type=Path)
    prep.add_argument("--ffmpeg", default="ffmpeg")
    prep.add_argument("--scene", choices=SOURCES)
    run = commands.add_parser("run")
    run.add_argument("folder", type=Path)
    run.add_argument("results", type=Path)
    run.add_argument("--adb", required=True)
    run.add_argument("--model", type=Path, required=True)
    run.add_argument("--scene", choices=SOURCES)
    summary = commands.add_parser("summary")
    summary.add_argument("folders", nargs="+", type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.folder, args.ffmpeg, args.scene)
    elif args.command == "run":
        measure(args.folder, args.results, args.adb, args.model, args.scene)
    else:
        summarize(args.folders)


if __name__ == "__main__":
    main()
