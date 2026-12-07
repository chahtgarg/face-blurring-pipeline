# Day 12 Galaxy S24 video face-blurring benchmark

The physical Galaxy S24 processed and verified three exports of a 5-second, 25 FPS clip. The aggregate throughput was **17.72 processed frames per second**, and the exported video played at **25 FPS** with its original duration and frame timestamps. This is a short, offline benchmark of a silent video at 512 × 512.

## Implementation and fixture

The Day 11 experimental APK now includes [VideoProbe](../research/android-yunet/src/main/java/org/faceblur/day11/VideoProbe.java), a separate ADB instrumentation entry point. It reuses the exact March 2023 YuNet ONNX model on OpenCV 4.13.0, OpenCV DNN CPU, and one OpenCV thread. The Windows production settings were used in the probe, with confidence 0.80, NMS 0.30, and 25% padding per side. The existing image probe remains a separate entry point.

1. `MediaExtractor` reads one compressed AVC track. The synchronous `MediaCodec` decoder returns flexible YUV 4:2:0 images. Plane copies honor the crop, row stride and pixel stride before conversion to BGR.
2. YuNet runs on every decoded frame. The probe applies the padded, clipped Gaussian mask for each valid box and uses a solid fill for very small regions. Image buffers are reused across the job.
3. The probe converts the modified pixels to YUV 4:2:0 and feeds the AVC encoder with the original presentation timestamp (PTS), including a final duration marker for `MediaMuxer`. It stages the result privately, checks the frame count, ordered timestamp digest, dimensions and duration, then moves it into the output path. An exception prevents publication. The benchmark refuses extra tracks, rotation and color formats outside the supported limited-range BT.601 SDR path.

Android used `c2.exynos.h264.decoder` and `c2.exynos.h264.encoder`. Measurements cover the Exynos codecs and CPU face detection in this configuration. [Android MediaCodec](https://developer.android.com/reference/android/media/MediaCodec) · [Android MediaMuxer sample timing](https://developer.android.com/reference/android/media/MediaMuxer#writeSampleData(int,%20java.nio.ByteBuffer,%20android.media.MediaCodec.BufferInfo)) · [Windows mask implementation](../face_blurring.py)

The [fixture script](../research/day12_video_fixture.py) generates a moving inset from the public astronaut image used on Day 11 and puts a blank control at frames 50–74 (zero-based). The two face segments contain 100 frames total. FFmpeg 9.1 made a silent 512 × 512 H.264 MP4 with no B-frames, limited-range BT.601 color, 125 frames, and a 5.000 s duration at 25 FPS. The tested input was 374,910 bytes, SHA-256 `474453ae0d61ece19ee1872869f92838a6cb9083e57289ea09c48379efb4243f`. An initial ADB stdin transfer failed the fixture checks. The measured runs used ADB file push and checked input and export hashes against the handset. [Pinned astronaut image](https://github.com/scikit-image/scikit-image/blob/v0.25.2/skimage/data/astronaut.png)

## Measured on the physical Galaxy S24

Samsung SM-S921B, Exynos 2400 (`s5e9945`), Android 17/API 37, native `arm64-v8a`. Each repeat started a new instrumentation process. The phone was powered over USB. During the last two repeats the battery readout was 83% and battery temperature went from 34.3°C to 34.7°C. These readings describe run conditions.

| Metric | Run 1 | Run 2 | Run 3 |
| --- | ---: | ---: | ---: |
| Full processing time (s) | 6.983 | 7.230 | 6.947 |
| Effective processing FPS | 17.90 | 17.29 | 17.99 |
| Input / output duration (s) | 5.000 / 5.000 | 5.000 / 5.000 | 5.000 / 5.000 |
| Input / output playback FPS | 25 / 25 | 25 / 25 | 25 / 25 |
| Input / output frames | 125 / 125 | 125 / 125 | 125 / 125 |
| YuNet time for all frames (ms) | 2,718.26 | 2,801.16 | 2,747.28 |
| Mean YuNet time per frame (ms) | 21.75 | 22.41 | 21.98 |
| Gaussian blur time (ms) | 932.39 | 971.15 | 932.79 |
| YUV/BGR and plane copies (ms) | 2,472.73 | 2,591.39 | 2,454.67 |
| Decoder/extractor API time (ms) | 135.04 | 128.09 | 134.48 |
| Encoder API time (ms) | 227.65 | 227.60 | 228.74 |
| Mux API time (ms) | 27.57 | 25.18 | 24.19 |
| Staged-output verification (ms) | 23.18 | 20.51 | 23.42 |
| App process CPU time (ms) | 7,146 | 7,418 | 7,157 |
| App CPU usage, one-core equivalent | 102.34% | 102.61% | 103.03% |
| PSS before OpenCV (KiB) | 23,459 | 22,441 | 22,512 |
| Highest sampled PSS (KiB) | 107,958 | 104,166 | 104,591 |
| Detected faces / frames with a detection | 100 / 100 | 100 / 100 | 100 / 100 |

Wall time starts before OpenCV and model initialization and ends after on-device verification and output publication. It excludes fixture transfer, APK install, ADB export retrieval and desktop verification. Decoder and encoder entries measure app time in codec calls, including waits. Asynchronous codec execution can overlap other work, so the entries do not measure hardware execution time. App CPU time excludes separate system codec processes and can exceed 100% of one core. PSS was sampled at processing setup, every 25 frames and at the end. The maximum is a sampled process value and does not cover the system-wide codec footprint or transient peaks. Battery impact, energy per processed minute and sustained throttling are unmeasured.

[Day 11](day11_android_feasibility.md#measured-galaxy-s24-results) measured 47.972 FPS on a resident still image. Day 12's detector stage averaged **22.04 ms per video frame** across all 375 processed frames, versus **20.8455 ms** per image in Day 11. The complete Day 12 jobs processed 375 frames in 21.159 s, yielding **17.72 FPS**, about **37%** of Day 11's detector-only throughput. The test ran slower than the input's 25 FPS playback rate. Color conversion and plane copies took about 2.51 s per run, making them a useful optimization target alongside detection. The two benchmarks differ in setup and workload, so the FPS gap is not a universal pipeline overhead.

## Output and regression verification

- Each file was reopened and verified on the phone before publication. An independent Windows decode of all three exports checked every frame's PTS and duration against the source, including the last frame. Each had 125 frames at 25 FPS, and frames were spaced by 40 ms from a zero start. The three downloaded MP4s each measured 1,215,576 bytes. The visually reviewed Run 1 export had SHA-256 `82e74b1ea0ba579e0fb82ca6d10279c080477f50a50433bb22945550dd1671a8`.
- The desktop verifier compared all 100 face regions using the Windows YuNet baseline boxes. The mean output-to-input Laplacian-variance ratio in those regions was 0.00927 and the largest ratio was 0.01085. Lower values indicate less high-frequency detail. The average outside-region pixel difference was 0.58 intensity levels on a 0–255 scale. All 25 decoded blank controls matched the source pixels. These checks apply to this fixture and do not establish anonymity.
- Visual review of paired input/output frames 6, 48, 62, 79 and 120 confirmed that the mask followed the visible face before and after the blank interval. The sampled blank stayed clear and surrounding content remained visible.
- The experimental APK built with Gradle `assembleDebug`. All 30 Windows regression tests passed. The Windows YuNet smoke test detected the astronaut at 0.9323 and returned zero blank detections. The audio negative control also passed on the phone.

## Audio and remaining scope

A separate copy of the fixture with a synthetic AAC tone was rejected by the Android probe with “Expected one video track without audio, found 2.” The instrumented job left neither an export nor a staging file. The video measurements above use the silent fixture.

An AAC preservation experiment can extract compressed AAC samples and keep their original timestamps and codec configuration, then add the AAC track before the MP4 muxer starts. Validate packet bytes, initial offset, end time and A/V sync, including encoder priming and edit lists. Unchanged audio can still identify speakers, so make passthrough explicit. Audio copying was not measured here. [Android MediaExtractor](https://developer.android.com/reference/android/media/MediaExtractor) · [Android MediaMuxer](https://developer.android.com/reference/android/media/MediaMuxer)

Next, test longer native footage at 720p and 1080p, mixed faces and motion, nonzero starts and variable PTS, with independent mask coverage checks. Profile plane transfers and compare more efficient color or surface paths at equal coverage. Measure sustained thermal and energy behavior separately under controlled conditions. This experiment did not run Android tracking, SCRFD, accelerated face detection, or general phone videos with rotation, HDR or reordered source timestamps.

## Reproduce

With the Android SDK, Gradle 9.6.0, the repository smoke assets and an authorized phone connected, start in the repository root. Use FFmpeg 9.1 and a new local output directory. The run command uploads the fixture privately, starts `VideoProbe`, emits the handset JSON and retrieves the verified export.

```powershell
$env:ANDROID_HOME = Join-Path $env:LOCALAPPDATA 'Android/Sdk'
gradle -p research/android-yunet --offline assembleDebug
$adb = Join-Path $env:ANDROID_HOME 'platform-tools/adb.exe'
$apk = Resolve-Path 'research/android-yunet/build/outputs/apk/debug/Day11YuNet-debug.apk'
& $adb -d install -r $apk.Path
$scratch = Join-Path $env:TEMP ('faceblur-day12-' + (New-Guid).Guid)
New-Item -ItemType Directory $scratch | Out-Null
$src = Join-Path $scratch 'sample.mp4'
$out = Join-Path $scratch 'export.mp4'
$py = '.\.venv\Scripts\python.exe'
& $py -m research.day12_video_fixture create $src --ffmpeg ffmpeg
& $py -m research.day12_video_fixture run $src $out --adb $adb
& $py -m research.day12_video_fixture verify $src $out --contact-sheet (Join-Path $scratch 'comparison.jpg')
```

Omit `--offline` on a first build if Gradle needs to fetch the pinned Android and OpenCV dependencies.
