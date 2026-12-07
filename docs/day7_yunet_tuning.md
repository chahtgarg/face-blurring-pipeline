# Day 7 controlled YuNet tuning

**Best measured balance for this sample** was **0.75 confidence with 40% padding per side**. Relative to the Day 6 baseline, misses went from 15 to 12, under-covered face instances from 19 to 5, completely unmasked instances from 9 to 4, and the longest exposure from 1.000 s to 0.250 s. The false-blur count rose from 2 to 6. This is a candidate for held-out validation. The production defaults remain 0.80 and 25%.

## Controls and metrics

- Reused all 44 frames and 86 labeled face instances from the four Day 6 excerpts, including the 8-frame no-face control. SHA-256 checks matched the original prepared MP4s. The model and labels were unchanged. The baseline reproduced the saved Day 6 JSON exactly, including every failure event. [Day 6 methods and public sources](day6_yunet_evaluation.md) · [Frame labels](day6_labels.json)
- Kept the March 2023 YuNet ONNX, OpenCV 4.13 CPU, 640 × 360 input at 8 fps, NMS 0.30 and top-K 5,000 fixed. Detection ran on every frame. First varied one parameter at a time. Then tested four combinations informed by those results. There were 17 unique settings in total.
- Kept the Day 6 scoring. A **miss** is a labeled face with no one-to-one detection match at box IoU ≥ 0.50. **Under-covered** means less than 95% overlap with the union of padded masks, and **completely unmasked** means zero coverage. A **false-blur region** has zero overlap with any labeled face. **Longest exposure** sums the consecutive affected frame durations for one face track and takes the maximum across clips. It has 0.125 s granularity here.

Each result cell shows the measured value followed by its signed change from Day 6 in parentheses. Lower is better for all five listed metrics under these definitions.

## Confidence sweep, padding fixed at 25%

| Confidence | Padding per side | Detector misses | Under-covered | Completely unmasked | False-blur regions | Longest exposure (s) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.80 | 25% | 15 (0) | 19 (0) | 9 (0) | 2 (0) | 1.000 (0.000) |
| 0.90 | 25% | 71 (+56) | 72 (+53) | 70 (+61) | 0 (-2) | 1.500 (+0.500) |
| 0.75 | 25% | 12 (-3) | 17 (-2) | 4 (-5) | 6 (+4) | 1.000 (0.000) |
| 0.70 | 25% | 12 (-3) | 17 (-2) | 3 (-6) | 9 (+7) | 1.000 (0.000) |
| 0.65 | 25% | 12 (-3) | 17 (-2) | 3 (-6) | 10 (+8) | 1.000 (0.000) |
| 0.60 | 25% | 12 (-3) | 17 (-2) | 3 (-6) | 10 (+8) | 1.000 (0.000) |
| 0.50 | 25% | 12 (-3) | 17 (-2) | 3 (-6) | 11 (+9) | 1.000 (0.000) |
| 0.40 | 25% | 11 (-4) | 16 (-3) | 2 (-7) | 15 (+13) | 1.000 (0.000) |

## Padding sweep, confidence fixed at 0.80

| Confidence | Padding per side | Detector misses | Under-covered | Completely unmasked | False-blur regions | Longest exposure (s) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.80 | 15% | 15 (0) | 37 (+18) | 9 (0) | 2 (0) | 1.375 (+0.375) |
| 0.80 | 20% | 15 (0) | 28 (+9) | 9 (0) | 2 (0) | 1.375 (+0.375) |
| 0.80 | 25% | 15 (0) | 19 (0) | 9 (0) | 2 (0) | 1.000 (0.000) |
| 0.80 | 30% | 15 (0) | 16 (-3) | 9 (0) | 2 (0) | 1.000 (0.000) |
| 0.80 | 35% | 15 (0) | 12 (-7) | 9 (0) | 2 (0) | 0.625 (-0.375) |
| 0.80 | 40% | 15 (0) | 9 (-10) | 9 (0) | 2 (0) | 0.375 (-0.625) |

## Follow-up combinations

| Confidence | Padding per side | Detector misses | Under-covered | Completely unmasked | False-blur regions | Longest exposure (s) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.80 | 25% | 15 (0) | 19 (0) | 9 (0) | 2 (0) | 1.000 (0.000) |
| 0.75 | 35% | 12 (-3) | 10 (-9) | 4 (-5) | 6 (+4) | 0.625 (-0.375) |
| 0.75 | 40% | 12 (-3) | 5 (-14) | 4 (-5) | 6 (+4) | 0.250 (-0.750) |
| 0.70 | 40% | 12 (-3) | 4 (-15) | 3 (-6) | 9 (+7) | 0.250 (-0.750) |
| 0.40 | 40% | 11 (-4) | 3 (-16) | 2 (-7) | 15 (+13) | 0.250 (-0.750) |

## What the runs showed

- **Confidence rescues some detections.** At 25% padding, dropping confidence from 0.80 to 0.75 recovered three IoU matches and reduced completely unmasked instances from 9 to 4. The longest exposure stayed at 1.000 s. Thresholds from 0.70 to 0.50 had the same miss and coverage counts at this padding while false blurs rose from 9 to 11. Raising confidence to 0.90 missed both tilted faces on every frame of the head-pose clip.
- **Padding fixes partial coverage when a box is present.** At 0.80 confidence, 40% padding reduced under-coverage from 19 to 9 and the longest gap from 1.000 s to 0.375 s. Misses, fully unmasked instances and false-region count stayed at 15, 9 and 2. The share of all frame pixels inside the union of mask regions grew from 10.21% to 14.43%. The false-region count does not capture that increase in mask area.
- **The balanced candidate shortened the worst gap on both hard excerpts.** At 0.75 / 40%, the hatch gap dropped from 0.375 s to 0.250 s, and the archival gap from 1.000 s to 0.125 s. A downward-facing hatch subject still had one fully unmasked frame. All six flagged masks in the rendered hatch excerpt covered the side or back of the same person's head, excluded by the Day 6 label rule at those instants. The no-face launch excerpt had zero detections at every tested setting.
- **The most aggressive option had the lowest exposure counts.** At 0.40 / 40%, only three instances were under-covered and two entirely unmasked. The longest gap stayed at 0.250 s. It added nine false regions compared with 0.75 / 40%. In the rendered hatch excerpt I counted four masks on background equipment among the 15 flags. Total mask footprint was 17.46% of frame pixels, compared with 15.76% for 0.75 / 40% and 10.21% at baseline. The intermediate 0.70 / 40% option removed one additional fully unmasked instance compared with 0.75 / 40%, added three false regions, and left the longest gap unchanged.

**Conclusion.** If the goal is strictly to minimize the number of exposed instances on these clips, 0.40 / 40% performed best. Among settings tied for the shortest maximum exposure, 0.75 / 40% had the fewest false-blur regions and the smallest measured mask footprint. That makes it the candidate to validate for this balance. If extra false-blur regions are unacceptable, 0.80 / 40% is worth testing. These settings were selected using the same small set they were scored on. New clips at original frame rates and visual review of mask strength are needed before changing a default. No tracking or detector substitution was used in these runs.

## Reproduce

Prepare the exact excerpts with the [Day 6 commands](day6_yunet_evaluation.md#reproduce-the-measurement) or reuse the existing local normalized files. Run from the project root with PowerShell. Sum the four clips for counts and take the maximum of their longest-exposure values. The evaluator emits per-clip failure events. The footprint checks above summed the union of the same clipped, padded rectangles over all 10,137,600 image pixels in the 44 frames.

```powershell
$clips = Join-Path $env:TEMP 'face-blur-day6-jc/normalized'
$python = '.\.venv\Scripts\python.exe'
$model = '.venv/smoke-data/face_detection_yunet_2023mar.onnx'
$labels = '.\docs\day6_labels.json'
foreach ($c in @('0.80','0.90','0.75','0.70','0.65','0.60','0.50','0.40')) {
    & $python .\evaluate_yunet.py $clips $labels --model $model --confidence $c --padding 0.25
}
foreach ($p in @('0.15','0.20','0.30','0.35','0.40')) {
    & $python .\evaluate_yunet.py $clips $labels --model $model --confidence 0.80 --padding $p
}
foreach ($pair in @('0.75 0.35','0.75 0.40','0.70 0.40','0.40 0.40')) {
    $c,$p = $pair.Split(' ')
    & $python .\evaluate_yunet.py $clips $labels --model $model --confidence $c --padding $p
}
```

| Prepared MP4 | SHA-256 |
| --- | --- |
| `pose.mp4` | `067788961b6b4b68f3993ed672d47418f2a6a72f91569ceac8a0bd8bca6389d9` |
| `hatch.mp4` | `5d0d1bd00aa37a637e303cbe178e7b700c24c0eb4076cc51778c5f79774f47c0` |
| `archive.mp4` | `ebe36d83781d533d4aebff27460bd2b4d5f15fcf609e01232211170fff55c699` |
| `negative.mp4` | `e1e5e5bfbf7fcf0dfdb4c0cfb7f1ca97d4e5e7353a04ca32bb15b48bd4dce15d` |
