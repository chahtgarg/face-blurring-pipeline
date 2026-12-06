# Day 6 YuNet exposure check

Measured on 6 December 2026 with the existing March 2023 YuNet ONNX model, OpenCV 4.13.0 CPU, confidence 0.80, NMS 0.30 and 25% padding on each side. The detector ran on every evaluated frame, with tracking disabled. The exported videos came from the existing blur CLI.

## Public excerpts

| Excerpt | Source and start | Duration | What it tests |
| --- | --- | ---: | --- |
| `pose.mp4` | Intel head-pose demo, 7.75 s | 1.5 s | Two large tilted faces against a plain wall |
| `hatch.mp4` | NASA CFT crew entry, 7.50 s | 1.5 s | Downward turns, people partially out of view, and a busy background |
| `archive.mp4` | NASA Astronauts montage, 11.50 s | 1.5 s | A moving transition into a photograph, tight side profiles, and faces clipping at the edges |
| `negative.mp4` | NASA Astronauts montage, 48.00 s | 1.0 s | Launch footage with text and no visible faces |

The Intel repository lists CC BY 4.0. Wikimedia Commons credits the other sources to NASA and labels them public domain in the United States. The excerpts were trimmed, resampled, scaled, muted and re-encoded locally. The source media and exports are excluded from the repository. [Intel sample videos and license](https://github.com/intel-iot-devkit/sample-videos) · [NASA CFT crew entry](https://commons.wikimedia.org/wiki/File:CFT_Crew_Entering_the_ISS.webm) · [NASA Astronauts montage](https://commons.wikimedia.org/wiki/File:NASA_Astronauts.webm)

## Measurement

- **Face instance** means one marked face in one frame. I visually marked each evaluated frame before running the detector, including visible faces in photographs. I excluded back-of-head views and transitions where facial features were indiscernible. Boxes are approximate and came from one annotator. A letter identifies a face within one excerpt.
- **Detector miss** means no one-to-one match at box intersection-over-union of 0.50 or more. Detections are assigned in decreasing confidence order. An unmatched detection can still blur a face if its padded region overlaps the target.
- **False blur** means a padded detection with zero overlap with any labeled face. I inspected the flagged regions in the actual export to distinguish non-target heads from background objects.
- **Exposure** means the union of padded blur rectangles covers less than 95% of a labeled face box. Completely unmasked means 0% coverage. A continuous run sums successive affected frame durations for the same face. Mask overlap measures footprint. It does not establish whether an obscured face can still be recognized.

## Measured results

| Excerpt | Frames | Face instances | Detector misses | False blurs by label rule | Under-covered (completely unmasked) | Frames with exposure | Longest continuous exposure |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Head tilt | 12 | 24 | 0 | 0 | 0 (0) | 0 | 0 s |
| Hatch entry | 12 | 25 | 2 | 2 | 5 (2) | 5 | 0.375 s |
| Archival transition | 12 | 37 | 13 | 0 | 14 (7) | 11 | 1.000 s |
| Launch control | 8 | 0 | 0 | 0 | 0 (0) | 0 | 0 s |
| **Total / max** | **44** | **86** | **15** | **2** | **19 (9)** | **16** | **1.000 s** |

- The hatch clip had two missed frames as a face turned downward. It was fully exposed for 0.250 s, followed by one partly covered frame. Both false-blur flags were on the side/back of a bystander's head, which the label rule excluded at those instants. Visual review confirmed zero background-object false blurs and the negative control produced zero detections.
- In the archival clip, the right-hand profile stayed below 95% coverage from 0.500 s through the end at 1.500 s. It was fully unmasked for three consecutive frames (0.375 s) inside that run, even while other people were successfully blurred.
- Across the set there were seven exposure runs totaling 2.375 exposed face-seconds. Face-seconds add simultaneous exposures for different people. The longest run ends at the excerpt boundary. It may extend past the measured footage.

All four rendered exports matched their prepared inputs in dimensions, frame count, presentation timestamps, time base and frame durations. The 15 existing integration tests and the YuNet still-image regression passed.

The data supports testing short tracking holds for the downward-turn gap. Also evaluate a threshold or detector change and better box placement for profiles. Carrying a box forward cannot recover visible detail outside the box unless the predicted mask covers it. This small, intentionally difficult sample cannot estimate real-world recall or false-blur rates. The 8 fps excerpts resolve exposure in 125 ms steps, so original-rate footage can contain gaps this test misses. Source audio was removed during test preparation.

## Reproduce the measurement

From the project root in PowerShell, use FFmpeg 9.1 on PATH and the [existing model setup](../README.md#reproduce-the-yunet-smoke-test). The following commands download public sources and prepare local, silent SDR MP4 excerpts in a new temporary directory. The raw inputs and exports stay outside the project.

```powershell
$scratch = Join-Path $env:TEMP ('yunet-day6-' + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $scratch | Out-Null
curl.exe -fL -o "$scratch/pose-source.mp4" 'https://raw.githubusercontent.com/intel-iot-devkit/sample-videos/master/head-pose-face-detection-female-and-male.mp4'
curl.exe -fL -o "$scratch/hatch-source.webm" 'https://upload.wikimedia.org/wikipedia/commons/f/f2/CFT_Crew_Entering_the_ISS.webm'
curl.exe -fL -o "$scratch/montage-source.webm" 'https://upload.wikimedia.org/wikipedia/commons/6/69/NASA_Astronauts.webm'

$clips = @(
    @('pose', 'pose-source.mp4', '7.75', '1.5'),
    @('hatch', 'hatch-source.webm', '7.50', '1.5'),
    @('archive', 'montage-source.webm', '11.50', '1.5'),
    @('negative', 'montage-source.webm', '48.00', '1.0')
)
foreach ($clip in $clips) {
    ffmpeg -hide_banner -loglevel error -xerror -n -ss $clip[2] -i (Join-Path $scratch $clip[1]) -t $clip[3] -map 0:v:0 -an -vf 'fps=8,scale=640:-2,setsar=1' -c:v libx264 -threads:v 1 -crf 16 -pix_fmt yuv420p -video_track_timescale 8000 (Join-Path $scratch ($clip[0] + '.mp4'))
    if ($LASTEXITCODE -ne 0) { throw "Could not prepare $($clip[0])." }
}
& .\.venv\Scripts\python.exe .\evaluate_yunet.py $scratch .\docs\day6_labels.json --model .venv/smoke-data/face_detection_yunet_2023mar.onnx
```

| Source | SHA-256 |
| --- | --- |
| Intel pose | `650166430c4bf9ddc470ac17a86d1fcbd6d76c64e60ed73675fdc6b3e3d3af38` |
| NASA hatch | `7ece1a16d61ebf28c51edf9faa6d9fddc321fd3550fd0a88101c9df2400eb84a` |
| NASA montage | `ebe26ce45ed775b580a74ea8b2cbb5022fe57706fd911ec0bf1c2dbacf2e4f04` |

The [frame labels](day6_labels.json) use half-open pixel boxes `[left, top, right, bottom]`. The evaluator prints each failure frame, coverage by track and the longest run for each excerpt.
