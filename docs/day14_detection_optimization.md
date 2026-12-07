# Day 14 face coverage and performance

Controlled comparison on the exact four [Day 13](day13_real_world_validation.md) 720p clips and their existing [sampled annotations](../research/day13_labels.json). The Windows experiment runs YuNet and SCRFD-500MF through the same media pipeline. The Galaxy S24 experiment retests YuNet in the existing Android video probe. Neither comparison is a final detector selection.

## What prompted the tests

- Day 6 documented misses on awkward poses and cropped faces. The Day 7 sweep showed that confidence and padding affect different failure modes. A lower cutoff admits additional boxes. More padding expands boxes that already exist and may enlarge unnecessary blur. The Day 8 comparison and Day 9 held-out evaluation showed that model rankings can change with the footage. SCRFD was the strongest coverage candidate on Day 9. [Day 6](day6_yunet_evaluation.md) · [Day 7](day7_yunet_tuning.md) · [Day 8](day8_model_comparison.md) · [Day 9](day9_heldout_evaluation.md)
- Day 10 tracking helped some short gaps after reliable detections and did not solve unseen faces or the longest exposures. Day 11 separated still-image inference from Day 12's video timing. Day 13 showed the same sampled face-coverage counts at 720p and 1080p despite much lower throughput at 1080p. [Day 10](day10_face_tracking.md) · [Day 11](day11_android_feasibility.md) · [Day 12](day12_android_video_benchmark.md) · [Day 13](day13_real_world_validation.md)
- The Day 13 audit and contact sheets show three distinct patterns. The dim hallway has two early frames without any accepted mask and one missed face entering behind the doorway. Four other instances receive masks that stop short of the 95% criterion. Small workers' profiles have detections on only some of the labeled instances. In the cabin the main face is covered, while the passenger's thin visible sliver at the frame edge is unmasked in both annotated appearances. Pose, scale, contrast and clipping co-occur in these scenes. The labels and output can identify the exposure and whether a setting recovers it, but they cannot isolate a single physical cause.

## Experimental controls

- **Fixed media and labels.** The four silent, 1280 × 720, 25 FPS prepared clips were byte-checked against their Day 13 hashes. Each arm processed the same 200 frames and produced four verified video exports. All arms scored the same 20 annotated frames and 29 face instances. Decode size, mask coordinates and export size remained at 1280 × 720. The smaller dimensions in the table apply only to the detector input.
- **One factor at a time.** The baseline is YuNet March 2023 at 0.80 confidence, 25% padding per side and 1280 × 720 inference, NMS 0.30. Compare cutoff 0.75 or 0.70 at baseline size and padding, 40% padding at baseline cutoff and size, and 960 × 540 or 640 × 360 inference at baseline cutoff and padding. The 0.75/40%/960 × 540 arm was preselected to test the combination. An exploratory 0.70/40%/1280 × 720 follow-up was added after the lower cutoff recovered faces in early paired results. Downscaling uses area resampling and maps coordinates back before blurring.
- **SCRFD alternative.** The Windows test uses the exact Day 8–9 `det_500m.onnx` from `buffalo_sc` on ONNX Runtime CPU, threshold 0.50, NMS 0.40, and a 640 × 640 canvas containing a 640 × 360 resized image at the top left. Both 25% and 40% padding were tested while SCRFD's detector settings stayed fixed. Score scales and preprocessing differ between detectors. The publisher limits these exact pretrained weights to non-commercial research. SCRFD was not deployed on the phone for this study. [Windows SCRFD adapter](../research/day8_detectors.py) · [Publisher weight terms](https://github.com/deepinsight/insightface#license)
- **Coverage.** At least 95% overlap with the union of actual padded rectangles is covered, positive overlap below 95% is partial, and zero is completely unmasked. A false blur is a padded region with zero overlap with all labels in its frame. The Windows audit also counts raw-box misses using score-ordered one-to-one matching at IoU ≥ 0.50. Its raw match count is a different measure from mask coverage. The Android probe logs actual mask rectangles and does not record raw-box matches.
- **Performance.** Windows 11 build 26300 on an Intel Core i5-12500H used OpenCV 4.13.0 CPU and ONNX Runtime 1.32.0, one worker per runtime, and the existing PyAV H.264 decoder and encoder. Each configuration is a separate process, one pass per clip. Processing FPS is 200 divided by summed export wall time, including mask application and writer verification, with model construction and the separate desktop audit outside the timer. Memory is Windows process lifetime peak working set read before that audit. On the Galaxy S24 SM-S921B, Exynos 2400, Android 17/API 37, native arm64, OpenCV 4.13.0 CPU ran with one OpenCV thread and the existing Exynos AVC codecs. Each clip runs in a fresh instrumentation process. Phone FPS includes model initialization, encoding and on-device verification, with ADB transfers and desktop verification outside the timer. Phone RAM is the maximum sampled app PSS across the four jobs. These operating-system memory metrics and timer boundaries differ. Individual wall times on this short, sequential test can vary with system load and thermal state.

## Measured Windows results

| Detector / trial | Cutoff | Input pixels | Padding | Covered | Partial | Fully unmasked | Raw misses | False blurs | Output FPS | Peak working set (MiB) |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| YuNet baseline | 0.80 | 1280 × 720 | 25% | 15 | 4 | 10 | 14 | 0 | 5.08 | 176.56 |
| YuNet cutoff 0.75 | 0.75 | 1280 × 720 | 25% | 18 | 5 | 6 | 12 | 0 | 5.43 | 176.15 |
| YuNet cutoff 0.70 | 0.70 | 1280 × 720 | 25% | 19 | 5 | 5 | 11 | 0 | 4.47 | 176.05 |
| YuNet wider padding | 0.80 | 1280 × 720 | 40% | 18 | 1 | 10 | 14 | 0 | 6.40 | 176.03 |
| YuNet width 960 | 0.80 | 960 × 540 | 25% | 11 | 4 | 14 | 18 | 0 | 8.69 | 141.05 |
| YuNet width 640 | 0.80 | 640 × 360 | 25% | 9 | 3 | 17 | 20 | 0 | 10.59 | 118.05 |
| YuNet preselected combination | 0.75 | 960 × 540 | 40% | 15 | 1 | 13 | 18 | 0 | 5.67 | 141.79 |
| YuNet native-size follow-up | 0.70 | 1280 × 720 | 40% | 22 | 2 | 5 | 11 | 0 | 6.18 | 176.74 |
| SCRFD-500MF | 0.50 | 640 × 640 canvas | 25% | 15 | 5 | 9 | 14 | 0 | 9.83 | 170.09 |
| SCRFD-500MF wider padding | 0.50 | 640 × 640 canvas | 40% | 20 | 0 | 9 | 14 | 0 | 8.40 | 170.06 |

“Output FPS” here means end-to-end processing throughput. All exported videos retain 25 FPS playback. Each content-count row totals 29 annotated faces across its three coverage columns.

## Measured Galaxy S24 results

The baseline reproduced every sampled Day 13 mask rectangle exactly. The Windows baseline independently reproduced the same aggregate counts.

| YuNet trial | Cutoff | Input pixels | Padding | Covered | Partial | Fully unmasked | False blurs | Output FPS | Highest sampled PSS (KiB) |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline | 0.80 | 1280 × 720 | 25% | 15 | 4 | 10 | 0 | 6.17 | 186,760 |
| Cutoff 0.75 | 0.75 | 1280 × 720 | 25% | 18 | 5 | 6 | 0 | 6.18 | 181,771 |
| Cutoff 0.70 | 0.70 | 1280 × 720 | 25% | 19 | 5 | 5 | 0 | 6.16 | 181,698 |
| Wider padding | 0.80 | 1280 × 720 | 40% | 19 | 0 | 10 | 0 | 5.76 | 182,165 |
| Width 960 | 0.80 | 960 × 540 | 25% | 11 | 4 | 14 | 0 | 7.25 | 142,887 |
| Width 640 | 0.80 | 640 × 360 | 25% | 9 | 3 | 17 | 0 | 9.08 | 115,352 |
| Preselected combination | 0.75 | 960 × 540 | 40% | 17 | 1 | 11 | 0 | 6.57 | 142,929 |
| Native-size follow-up | 0.70 | 1280 × 720 | 40% | 23 | 1 | 5 | 0 | 5.14 | 182,020 |

## What addressed the missed faces

- **Confidence recovered boxes.** At native inference size the 0.70 cutoff reduced fully unmasked instances from 10 to 5 on both platforms. In both sets of trials, four of those recovered instances were small workers and one was the trailing person entering the hallway. The two early dim-hallway instances and both cropped-passenger instances remained completely unmasked at 0.70. Thresholding explains the recovered cases because it was the only change. The remaining cases need more evidence.
- **Padding fixed some mask placement.** At baseline confidence, 40% padding changed four partially covered instances to covered on the phone and three on Windows. All were hallway instances. The fully unmasked count remained 10 on both. Windows still had 14 raw-box misses, including all seven hallway labels. Some raw boxes therefore failed the IoU match while their padded masks contributed meaningful coverage. On the phone, the larger rectangles expanded the mean union of mask pixels across the 20 sampled full frames from **1.35% to 1.94%** of the frame. The zero false-blur count does not capture extra blurred background inside regions that touch a label.
- **The native-size follow-up improved coverage further.** At 0.70 confidence, widening padding to 40% raised covered instances from 19 to 23 on the phone and from 19 to 22 on Windows. Both still had five completely unmasked instances. The measured phone throughput was 5.14 FPS versus 6.16 FPS for the 25% arm, with a 2.03% versus 1.41% mean mask footprint. The follow-up ran later and its detector stage was also slower. The one-pass timing does not isolate the cost of padding.
- **Inference downscaling traded coverage for speed.** The 640 × 360 setting reached 9.08 FPS and used about 62% of baseline sampled PSS on the phone, but left 17 faces entirely unmasked, including all ten annotated worker instances. The 960 × 540 setting kept only one of those worker instances covered at the baseline threshold. Adding 0.75 confidence and 40% padding at that size only recovered part of the loss. The Windows series showed the same direction for the downscale-only tests.
- **SCRFD remains worth testing on the phone.** On Windows its 640-square configuration at 40% padding covered 20 instances and left nine fully unmasked at 8.40 FPS. At 25% padding it left the same nine fully unmasked and covered 15, at 9.83 FPS. The smaller detection canvas and different model/runtime affect throughput. Against the faster 640 × 360 YuNet arm on Windows, SCRFD at 25% padding cost 0.76 FPS and about 52 MiB more working set while leaving eight fewer instances completely unmasked. The native-size YuNet 0.70 arms still left fewer unmasked instances on these clips. Galaxy S24 performance and coverage for SCRFD remain unknown.

## Limitations and next evaluation

These are four short excerpts already used in Day 13, with 20 sampled frames and 29 manually boxed instances, including repeated faces. They provide neither an independent validation set nor continuous exposure measurements. The samples contain no annotated face-free frames. A zero false-blur count therefore gives limited evidence about background false positives. The 95% boundary is sensitive to approximate manual boxes, as the Windows and Android padding-only difference illustrates. No claim is made about whether a person could still be recognized from the output.

Prioritize **0.70 confidence at native inference size with 25% padding** for a fresh handset trial. It halved fully unmasked instances on this sample at essentially the same measured throughput as the 0.80 baseline. Carry 40% padding as a second arm to test whether better coverage on partially masked faces justifies the larger mask footprint. Use densely annotated footage with face-free intervals, repeat the timings, and keep the cropped-edge cases. Measure SCRFD on Android separately with matching codec conditions and verify its boxes and masking against the Windows adapter.

## Verification

The experimental Android APK built successfully. All completed Windows and phone arms preserved the four source timelines under the independent Day 13 verifier. All 33 Windows regression tests passed, including three new tests for coordinate scaling, clipping, and one-to-one raw box matching. The Windows YuNet smoke check detected the astronaut at 0.9323 confidence and returned zero detections on the blank.

## Reproduce

Use the exact `<scene>-720.mp4` inputs from [Day 13](day13_real_world_validation.md#reproduce). The [Windows runner](../research/day14_coverage.py) validates their hashes and the selected model before starting. Run it in the same [isolated research environment](day8_model_comparison.md#reproduce), once per setting. The SCRFD settings take the `det_500m.onnx` path and the other settings take the March 2023 YuNet checkpoint path.

```powershell
$research = Join-Path $env:TEMP 'face-blur-day8-research'
$py = Join-Path $research '.venv/Scripts/python.exe'
$clips = Join-Path $env:TEMP 'face-blur-day13-real'
$yunet = '.venv/smoke-data/face_detection_yunet_2023mar.onnx'
$scrfd = Join-Path $research 'det_500m.onnx'
foreach ($trial in 'baseline','confidence75','confidence70','padding40','width960','width640','combined','confidence70-padding40') {
    & $py -m research.day14_coverage $trial $clips $yunet
}
foreach ($trial in 'scrfd','scrfd-padding40') {
    & $py -m research.day14_coverage $trial $clips $scrfd
}
```

For Android, rebuild and install the experimental APK as on [Day 12](day12_android_video_benchmark.md#reproduce). The `VideoProbe` instrumentation accepts `-e confidence <score> -e padding <fraction> -e inference_width <pixels> -e audit 0,12,25,37,49`. Use a unique run identifier for each clip. The existing Python `run_on_device` helper accepts the same settings via `settings=(confidence, padding, width)` and returns the phone's JSON including the mask audit. Score each output with `research.day13_validation.score`, the corresponding scene labels, `scale=2` and `fps=25`.
