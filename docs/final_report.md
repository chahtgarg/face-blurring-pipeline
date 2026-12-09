# Privacy-preserving video face blurring

## Findings and decision status

**Current face-detection coverage is insufficient for reliable unattended anonymisation.** Treat Windows and Android exports as candidates for human review. A successful media check does not establish privacy, and retained audio or other identifying details can still disclose identity. The Windows CLI keeps the YuNet `0.80` confidence and `0.25` padding defaults. The study configurations below are experimental. [Release checklist](limitations.md) · [Setup and usage](../README.md)

In the fresh-footage test on a Galaxy S24, YuNet at 0.70 with 40% padding covered at least 95% of 12 of 36 annotated face instances, up from 9 with 25% padding. Both YuNet settings left 20 faces completely unmasked. SCRFD-500MF at 0.50 left 21 completely unmasked at either tested padding and blurred 11 frames in a face-free clip. These results support retaining YuNet as the experimental reference on this phone and evaluating harder cases before choosing a production detector.

## Prior benchmark evidence

These studies used different footage, scoring samples, hardware or timing scopes. Counts and FPS apply to the cited runs. They are unsuitable for a pooled accuracy or runtime ranking.

| Study | Measured finding | Evidence |
| --- | --- | --- |
| Windows smoke and media I/O | The YuNet image smoke detected one astronaut face and zero on the blank. Video tests verified timestamp handling and AAC preservation. In two single-run silent video I/O tests, measured peak working set was 57.82 MiB at 60 frames and 57.54 MiB at 900 frames. | [Initial experiment records](experiments.md) |
| Windows YuNet failure analysis and tuning | The 0.80 / 25% baseline had 15 detector misses under the raw-box match rule and left 9 of 86 face instances completely unmasked. On the same footage, 0.75 / 40% left 4 completely unmasked, increased false-blur flags from 2 to 6 and reduced the longest under-coverage run from 1.000 to 0.250 seconds. | [Failure analysis](day6_yunet_evaluation.md#measured-results) · [Tuning](day7_yunet_tuning.md#follow-up-combinations) |
| Windows detector comparison | RetinaFace MobileNetV1-0.25 left the fewest completely unmasked faces on the original sample, at 3 of 86. Haar and BlazeFace Short-Range left more exposures. The BlazeFace Full-Range run stopped on a graph shape error. | [Comparison and incomplete runs](day8_model_comparison.md) |
| Windows held-out clips | SCRFD left 18 of 83 completely unmasked at 4.51 pipeline FPS, compared with RetinaFace at 37 and 3.63 FPS, and YuNet at 45 and 7.71 FPS. The ordering by completely unmasked faces changed from the original sample. | [Held-out evaluation](day9_heldout_evaluation.md#day-9-measured-results) |
| Experimental tracking | On the public Windows set, tracking reduced YuNet's completely unmasked instances from 45 to 43 and left SCRFD at 18. The longest measured exposure stayed at 1.500 s and 0.625 s respectively. | [Tracking results](day10_face_tracking.md#measured-results) |
| Galaxy S24 image and synthetic video | YuNet's 512 × 512 detector-only run measured 20.8455 ms mean and 47.97 FPS. The separate 512 × 512 synthetic video test averaged 17.72 pipeline FPS. | [Image benchmark](day11_android_feasibility.md#measured-galaxy-s24-results) · [Video benchmark](day12_android_video_benchmark.md#measured-on-the-physical-galaxy-s24) |
| Galaxy S24 real-world YuNet and AAC control | Pipeline rates were 6.15 FPS at 720p and 2.80 FPS at 1080p. At each resolution, 10 of 29 sampled face instances were completely unmasked. The separate AAC remux fixture preserved packet payloads and timing, including the test's 320 ms audio start offset. | [Real-world and AAC results](day13_real_world_validation.md) |
| Matched-clip tuning on the S24 | At native 720p inference size, lowering YuNet from 0.80 to 0.70 at 25% padding reduced the completely unmasked count from 10 to 5 of 29. Reducing input to 640 × 360 at baseline settings increased the count to 17 while raising measured throughput to 9.08 FPS. | [Coverage and resolution study](day14_detection_optimization.md#measured-galaxy-s24-results) |

See the [evidence index](benchmark_results.md) for the complete record, and the [topic guide](README.md) for setup and implementation.

## Fresh-footage dataset

Five new Wikimedia Commons source clips were checked against previous project fixtures. FFmpeg 9.1 prepared 1.60-second silent 1280 × 720 H.264 windows at 25 FPS, preserving source aspect ratio with letterboxing when needed. All four configurations processed the same 40 frames per clip. For the three clips with people, manual annotation covered decoded frame indices 0, 8, 16, 24, 32 and 39, at 0, 320, 640, 960, 1,280 and 1,560 ms relative to each prepared clip. The manifest records reference rectangles at 640 × 360 and hashes of the prepared inputs. Discernible faces were marked even if small, clipped or blurred. Rear-only views and indiscernible faces were excluded. All 80 frames in the two face-free intervals were checked. [Annotation and fixture manifest](../research/fresh_android_labels.json)

| Local source filename | Source start | What the sample tests | Annotated frames / faces | Credit and source license |
| --- | ---: | --- | ---: | --- |
| `city.webm` | 0.28 s | Moving pedestrians, profiles, top-edge truncation | 6 / 8 | Coverr, CC0. [Big City Life](https://commons.wikimedia.org/wiki/File:Big_City_Life.webm) |
| `pedestrians.webm` | 6.40 s | Crowds, small and distant faces, mixed poses | 6 / 21 | Taurus Media Technik, CC0. [Video Codec Test pedestrian area](https://commons.wikimedia.org/wiki/File:Video_Codec_Test_pedestrian_area_1080p25.y4m.webm) |
| `lagos.webm` | 6.00 s | Large foreground face and a background passerby | 6 / 7 | Dfertileplain, CC BY-SA 4.0. [A participant on the street of Lagos talks about Wikipedia](https://commons.wikimedia.org/wiki/File:A_participant_on_the_street_of_Lagos_talks_about_Wikipedia.webm) |
| `earth.webm` | 0.40 s | Face-free moving Earth imagery | 40 / 0 | NASA, U.S. public domain. [DSCOVR EPIC Earth Rotation](https://commons.wikimedia.org/wiki/File:DSCOVR_EPIC_Earth_Rotation.webm) |
| `waterfall.webm` | 0 s | Face-free moving water and foliage | 40 / 0 | Speedrunz, CC BY 4.0. [Waterfall in Xiamen Botanical Garden](https://commons.wikimedia.org/wiki/File:Waterfall_in_Xiamen_Botanical_Garden.webm) |

The prepared clips are excerpts that were resized, letterboxed and re-encoded. Preserve attribution and applicable license terms if redistributing them or their blurred exports. The fixtures and exports are kept outside the repository.

## Device and evaluation setup

- **Hardware and runtime.** Samsung Galaxy S24 SM-S921B, Exynos 2400, arm64-v8a, Android 17 / SDK 37, USB-connected. Native Exynos H.264 decode and encode via `MediaCodec`. Detector inference used one CPU thread with OpenCV DNN 4.13.0 for YuNet, and the ONNX Runtime Android 1.32.0 CPU provider with one intra-op and one inter-op thread for SCRFD. The host used Windows, Python 3.13.1 and Gradle 9.6.0. The package is experimental. [Android image benchmark](day11_android_feasibility.md) · [Android probe](../research/android-yunet)
- **Detector inputs.** All trials passed the same 640 × 360 downscaled BGR image content through the same Android resize path. YuNet used `face_detection_yunet_2023mar.onnx`, SHA-256 `8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4`, at confidence 0.70 with native YuNet preprocessing and NMS. Its OpenCV path can pad to multiples of 32. SCRFD used the `buffalo_sc` `det_500m.onnx` file, 2,524,817 bytes, SHA-256 `5e4447f50245bbd7966bd6c0fa52938c61474a04ec7def48753668a9d8b4ea3a`. Its adapter places the BGR image at the top left of a 640 × 640 black image, converts to RGB and normalises with `(pixel − 127.5) / 128`. It decodes boxes at strides 8, 16 and 32, uses confidence 0.50 and greedy IoU NMS at 0.40. The cutoffs came from prior studies. The confidence scales and network workloads differ. The exact SCRFD weights are published for non-commercial research. [YuNet model and license](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) · [InsightFace model terms](https://github.com/deepinsight/insightface#license) · [SCRFD adapter](../research/android-yunet/src/main/java/org/faceblur/day11/ScrfdProbeDetector.java)
- **Scoring.** Both detectors used the same Android blur and padding implementation. For each annotated face, the scorer intersects the face box with the union of applied mask rectangles. Covered means at least 95% overlap, partial means some overlap below 95%, and completely unmasked means zero overlap. A false-blur region is a mask with zero overlap against every annotated face in an audited frame. In the two fully face-free intervals, every accepted detection is a false positive. Boxes that touch a label can still cover excessive background, and the metric cannot establish whether someone is identifiable after blur. [Scorer](../research/day13_validation.py)
- **Timing and memory.** Each configuration was measured once per clip. Aggregate FPS divides 200 frames by the sum of on-device processing times across the five clips. The timed path includes decode, pixel conversion, face detection, blur and encoding. It excludes ADB transfers and host output verification. The detector column reports average time per processed frame in the detector stage of those same runs. Memory is the highest sampled app PSS across the five runs. It includes app/runtime allocations and can miss transients or separate system codec processes. The first four clips ran in configuration order YuNet 25%, SCRFD 25%, SCRFD 40%, YuNet 40%. The waterfall was run as a second batch in the same order. The phone was USB-powered. Thermal and power impact were outside this measurement.

## Measured results

Each configuration processed 200 frames, with 36 labeled face instances and 80 fully audited face-free frames. All 20 exported files passed frame count, duration, dimensions and timestamp verification. Coverage scores use the instrumentation's applied blur rectangles. Spot checks on decoded exports visually confirmed foreground blur on Lagos frame 8 with both detectors at 40% padding, and a false blur on Earth frame 28 with SCRFD at 25% padding.

| Model / confidence / padding | Covered ≥95% | Partial | Completely unmasked | False-blur regions | Face-free frames flagged / 80 | Total time | Pipeline FPS | Mean detector time / frame | Max sampled app PSS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| YuNet / 0.70 / 25% | 9 | 7 | 20 | 0 | 0 | 28.92 s | 6.91 | 20.13 ms | 135,891 KiB |
| YuNet / 0.70 / 40% | 12 | 4 | 20 | 0 | 0 | 35.39 s | 5.65 | 20.22 ms | 134,823 KiB |
| SCRFD-500MF / 0.50 / 25% | 9 | 6 | 21 | 11 | 11 | 58.73 s | 3.41 | 62.26 ms | 195,087 KiB |
| SCRFD-500MF / 0.50 / 40% | 10 | 5 | 21 | 11 | 11 | 74.13 s | 2.70 | 62.38 ms | 198,066 KiB |

| Scene | YuNet 25% covered / partial / unmasked | YuNet 40% | SCRFD 25% | SCRFD 40% |
| --- | --- | --- | --- | --- |
| City | 2 / 0 / 6 | 2 / 0 / 6 | 2 / 0 / 6 | 2 / 0 / 6 |
| Pedestrians | 1 / 7 / 13 | 4 / 4 / 13 | 1 / 6 / 14 | 2 / 5 / 14 |
| Lagos | 6 / 0 / 1 | 6 / 0 / 1 | 6 / 0 / 1 | 6 / 0 / 1 |

The pedestrian scene accounted for every improvement in coverage from wider padding. The wider masks cost time. For YuNet in Lagos, the combined blur time over 40 frames rose from 8.80 to 15.21 seconds. SCRFD's 11 false detections were all in the rotating Earth scene, where blur took 21.23 seconds at 25% and 30.04 seconds at 40%. No false positives occurred in the waterfall for either model. At 25% padding in the waterfall, with neither model applying a mask, YuNet ran at 10.30 FPS and SCRFD at 7.08 FPS. This helps separate detector cost from the additional work caused by large masks.

All four pipeline rates were below the 25 FPS source rate. Day 12's smaller silent video and Day 11's still-image detector benchmark are context only. Neither used the same content or processing workload. The SCRFD app PSS measurement includes its runtime and tensor workload. These results provide no GPU/NPU, AAC, higher-resolution, sustained throughput or battery estimate. The 18 manually labeled positive frames are sparse and were labeled by one reviewer, so they do not support continuous exposure duration, a general false-positive rate, production model selection or a privacy guarantee. A larger held-out set with more close and distant faces, side profiles, low light and negatives would test whether these findings generalize.

## Reproduce

Download each source's original WebM from the linked Commons page into a scratch directory as named above. Use the project virtual environment with the existing smoke-test assets. Obtain the research `det_500m.onnx` described in the [Day 8 setup](day8_model_comparison.md#reproduce). The runner verifies the model and prepared input hashes, launches the instrumentation through ADB, pulls the exports, verifies them and writes one scored JSON record per clip/configuration. Use FFmpeg and FFprobe 9.1 on `PATH` for the same preparation and verification. First resolve Gradle dependencies online if they are absent locally.

```powershell
$work = Join-Path $env:TEMP 'face-blur-fresh-android'
$results = Join-Path $work 'new-results'
$adb = Join-Path $env:ANDROID_HOME 'platform-tools/adb.exe'
$model = 'C:\path\to\det_500m.onnx'
$python = '.\.venv\Scripts\python.exe'
& $python -m research.fresh_android_benchmark prepare $work
gradle -p research/android-yunet --offline assembleDebug
& $adb devices -l
& $adb -d install -r research/android-yunet/build/outputs/apk/debug/Day11YuNet-debug.apk
& $python -m research.fresh_android_benchmark run $work $results --adb $adb --model $model
& $python -m research.fresh_android_benchmark summary $results
```

To split collection, run selected scenes using `--scene` and a new result directory each time. Pass all result directories to `summary`. The runner rejects duplicate or missing records when assembling the full comparison. [Benchmark runner](../research/fresh_android_benchmark.py)

For handover, a fresh Python 3.13 virtual environment installed the pinned dependencies and passed `pip check`. The public fixture hashes, Windows YuNet and FFmpeg smoke tests, CLI export and all 33 regression tests passed. An offline Android `assembleDebug` rebuild passed using the installed SDK and Gradle cache. The previous on-device YuNet smoke and video runs are recorded separately above.
