"""Verify real-world Android exports and score their audited blur footprints."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import av
import cv2
import numpy as np

from video_io import VideoReader


def coverage(box, rectangles):
    left, top, right, bottom = box
    mask = np.zeros((bottom - top, right - left), dtype=bool)
    for x1, y1, x2, y2 in rectangles:
        x1, y1 = max(left, x1), max(top, y1)
        x2, y2 = min(right, x2), min(bottom, y2)
        if x1 < x2 and y1 < y2:
            mask[y1 - top:y2 - top, x1 - left:x2 - left] = True
    return float(mask.mean())


def score(source, output, observed, labels, *, scale, fps, preview=None):
    audit = {item["frame"]: item for item in observed["mask_audit"]}
    if audit.keys() != labels.keys() or not observed["timeline_verified"]:
        raise ValueError("Expected exactly the manually annotated audit frames.")
    fractions, false_regions, previews, count = [], 0, [], 0
    with VideoReader(source) as original, VideoReader(output) as exported:
        a, b = original.info, exported.info
        if (a.width, a.height) != (b.width, b.height) or (a.width, a.height) != (
            observed["width"], observed["height"]
        ) or a.average_rate != fps or b.average_rate != fps or a.audio_streams or b.audio_streams:
            raise ValueError("Geometry, frame rate, or stream mismatch.")
        for index, (x, y) in enumerate(zip(original, exported, strict=True)):
            count += 1
            pts = x.pts * x.time_base
            if pts != y.pts * y.time_base or x.duration * x.time_base != y.duration * y.time_base:
                raise ValueError(f"Timeline changed at frame {index}.")
            if index not in labels:
                continue
            if audit[index]["pts_us"] != pts * 1_000_000:
                raise ValueError(f"Audit timestamp mismatch at frame {index}.")
            boxes = [[pixel * scale for pixel in box] for box in labels[index]]
            regions = audit[index]["rectangles"]
            if any(not (0 <= l < r <= a.width and 0 <= t < d <= a.height)
                   for l, t, r, d in boxes + regions):
                raise ValueError(f"Invalid annotation or mask at frame {index}.")
            fractions.extend(coverage(box, regions) for box in boxes)
            false_regions += sum(coverage(region, boxes) == 0 for region in regions)
            if preview is not None:
                pairs = np.hstack([cv2.resize(frame.image, (480, 270)) for frame in (x, y)])
                cv2.putText(pairs, f"{index:02d} input / output", (6, 21),
                            cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 255), 1, cv2.LINE_AA)
                previews.append(pairs)
    if count != observed["frames"] or max(audit) >= count or len(fractions) != sum(map(len, labels.values())):
        raise ValueError("The export or its audit is incomplete.")
    if preview is not None and not cv2.imwrite(str(preview), np.vstack(previews)):
        raise OSError(f"Cannot write {preview}")
    unmasked = sum(value == 0 for value in fractions)
    covered = sum(value >= 0.95 for value in fractions)
    return dict(annotated=len(fractions), completely_unmasked=unmasked, covered=covered,
                partial=len(fractions) - unmasked - covered, false_regions=false_regions,
                mean_coverage=float(np.mean(fractions)) if fractions else None)


def packet_signature(path, kind):
    with av.open(str(path)) as media:
        stream, = [stream for stream in media.streams if stream.type == kind]
        return [
            (packet.pts * packet.time_base, packet.dts * packet.time_base,
             packet.duration * packet.time_base, sha256(bytes(packet)).hexdigest())
            for packet in media.demux(stream) if packet.size
        ]


def compare_aac(video, audio, muxed):
    source_video, source_audio = packet_signature(video, "video"), packet_signature(audio, "audio")
    muxed_video, muxed_audio = packet_signature(muxed, "video"), packet_signature(muxed, "audio")
    summaries = {}
    for kind, original, copied in (("video", source_video, muxed_video), ("audio", source_audio, muxed_audio)):
        if not original or len(original) != len(copied):
            raise ValueError(f"{kind} packet count changed")
        summaries[kind] = dict(
            packets=len(original),
            identical_payloads=all(a[3] == b[3] for a, b in zip(original, copied, strict=True)),
            max_pts_error_us=float(max(abs(a[0] - b[0]) for a, b in zip(original, copied, strict=True)) * 1e6),
            max_dts_error_us=float(max(abs(a[1] - b[1]) for a, b in zip(original, copied, strict=True)) * 1e6),
            max_duration_error_us=float(max(abs(a[2] - b[2]) for a, b in zip(original, copied, strict=True)) * 1e6),
            original_first_ms=float(original[0][0] * 1000), copied_first_ms=float(copied[0][0] * 1000),
            original_end_ms=float((original[-1][0] + original[-1][2]) * 1000),
            copied_end_ms=float((copied[-1][0] + copied[-1][2]) * 1000),
        )
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    folder = args.folder
    manifest = json.loads(Path("research/day13_labels.json").read_text())
    for scene, records in manifest["frames"].items():
        labels = {int(key): value for key, value in records.items()}
        for scale in (2, 3):
            name = f"{scene}-{manifest['coordinate_size'][1] * scale}"
            observed = json.loads((folder / f"{name}.json").read_text())
            coverage_result = score(folder / f"{name}.mp4", folder / f"{name}-blurred.mp4",
                                    observed, labels, scale=scale, fps=manifest["fps"],
                                    preview=folder / f"{name}-comparison.jpg")
            print(name, json.dumps(coverage_result))
    if (folder / "briefing-with-aac.mp4").exists():
        print("AAC", json.dumps(compare_aac(folder / "briefing-720-blurred.mp4",
                                           folder / "briefing-offset.m4a", folder / "briefing-with-aac.mp4")))


if __name__ == "__main__":
    main()
