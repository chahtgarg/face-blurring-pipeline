# Day 11 Android on-device feasibility

Investigation on 7 December 2026. The physical Galaxy S24 completed the YuNet image-based CPU benchmark. The Android experiment lives in [research/android-yunet](../research/android-yunet) and uses the same March 2023 checkpoint as the Windows production baseline.

## Why start with YuNet and keep SCRFD as the challenger

The Windows adapter uses OpenCV `FaceDetectorYN` with the DNN CPU backend, BGR input, 0.80 confidence and 0.30 NMS. OpenCV Android exposes the same detector and the same resize and output controls. The Windows pipeline separately decodes and encodes through PyAV, uses FFmpeg for compatible audio copy when needed, and applies Gaussian masks. The experiment ports detector inference only. [Windows detector](../face_detection.py) · [Architecture](architecture.md) · [OpenCV Android](https://docs.opencv.org/4.x/d5/df8/tutorial_dev_with_OCV_on_Android.html) · [FaceDetectorYN Java API](https://docs.opencv.org/4.x/javadoc/org/opencv/objdetect/FaceDetectorYN.html)

Day 9's separate Windows comparison ran YuNet at 0.75 and SCRFD at 0.50 with common 40% blur padding. On those clips YuNet was faster end-to-end, 7.71 versus 4.51 FPS. SCRFD left 18 face instances completely unmasked, compared with YuNet's 45. Day 10 tracking helped some short gaps and the worst exposure remained 1.500 s for YuNet and 0.625 s for SCRFD. The preliminary tensor and compute estimates are planning data. The Android smoke test uses 0.80 to reproduce the project's still-image check. [Day 9 measured results](day9_heldout_evaluation.md#day-9-measured-results) · [Day 10 measured results](day10_face_tracking.md#measured-results) · [Preliminary hardware analysis](preliminary_hardware_requirements.md)

| Candidate | CPU deployment route | Dependencies and parity checks |
| --- | --- | --- |
| YuNet March 2023 | Maven `org.opencv:opencv:4.13.0` AAR, Android Java API, OpenCV DNN CPU. The exact FP32 ONNX loads directly through `FaceDetectorYN`. | Native arm64 inference passed the still-image, blank-frame and resolution-change checks on the Galaxy S24. The original ONNX declares 640 × 640 and OpenCV's backend accepts alternate sizes by setting the source size and padding as needed. Full box and score parity on labeled video frames remains to be tested. [AAR](https://central.sonatype.com/artifact/org.opencv/opencv/4.13.0) · [OpenCV detector source](https://github.com/opencv/opencv/blob/4.13.0/modules/objdetect/src/face_detect.cpp) |
| SCRFD-500MF | Try the exact `det_500m.onnx` from `buffalo_sc` with the CPU provider in `com.microsoft.onnxruntime:onnxruntime-android:1.32.0`, matching the Windows runtime version. XNNPACK is an optimized CPU provider to compare after parity. | Port RGB normalization `(pixel − 127.5) / 128`, the 640 × 640 top-left padded input, stride 8/16/32 distance decoding, clipping and NMS. Check raw output shapes and box/score parity with Windows. Its exact pretrained weights are distributed for non-commercial research. [Research adapter](../research/day8_detectors.py) · [ONNX Runtime AAR](https://central.sonatype.com/artifact/com.microsoft.onnxruntime/onnxruntime-android/1.32.0) · [XNNPACK](https://onnxruntime.ai/docs/execution-providers/Xnnpack-ExecutionProvider.html) · [InsightFace weight terms](https://github.com/deepinsight/insightface#license) |

The proof explicitly requests YuNet's CPU backend. For any later GPU or NPU trial, first identify the handset SKU and SoC, then verify the installed runtime, driver and operator assignment. Qualcomm QNN HTP is a candidate only on compatible Qualcomm devices and graphs, with static-shape and precision constraints to check. Exynos is a separate path. Listing an accelerator in the hardware spec does not confirm that it runs the detector. Android deprecated NNAPI in Android 15. [Samsung regional processor notes](https://www.samsung.com/ae/support/mobile-devices/what-are-the-application-processors-and-expected-os-updates-for-s24/) · [QNN provider](https://onnxruntime.ai/docs/execution-providers/QNN-ExecutionProvider.html) · [NNAPI migration guide](https://developer.android.com/ndk/guides/neuralnetworks/migration-guide)

## Proof of concept and measurement method

- The isolated Android APK uses standard Java instrumentation and requires no camera, shared-storage or network permission. It packages the existing 512 × 512 astronaut PNG and model from `.venv/smoke-data` after SHA-256 verification. The model is copied into app-private cache for OpenCV's file loader. An APK need not be installed to verify its contents or native library ABIs.
- The instrumentation converts the local PNG to BGR and sets a single OpenCV thread. It warms up with 10 calls, then times 120 calls on the same resident frame using Android's monotonic elapsed-realtime clock. Mean and nearest-rank p95 include `FaceDetectorYN.detect` and its internal preprocessing and postprocessing. Detector-only FPS is 1,000 divided by mean milliseconds. Image decode and BGR conversion are outside the timed section, as are video I/O, masks and audio.
- The test asserts one plausible astronaut face, zero detections on a 640 × 360 blank, and successful return to 512 × 512. It emits one JSON result, or an error and a canceled instrumentation result.
- Process PSS in KiB is sampled immediately before OpenCV initialization, after warmup and after timing. These are point samples, so runtime peak and total system memory demand can be higher. [Android process memory API](https://developer.android.com/reference/android/os/Debug.MemoryInfo)

## Measured Galaxy S24 results

These measurements came from the physical device run supplied for this report. This is an **image-based detector benchmark**. Full video pipeline performance remains unmeasured. The timed loop reused one 512 × 512 image already converted to BGR. Image loading, BGR conversion, video decoding, blurring, encoding and audio processing were outside the timed loop.

| Device and runtime setting | Value |
| --- | --- |
| Device | Samsung Galaxy S24, `SM-S921B` |
| Chipset identifier | `s5e9945` (Exynos 2400) |
| Android / SDK | Android 17 / API 37 |
| ABI | `arm64-v8a` |
| OpenCV and backend | 4.13.0, OpenCV DNN CPU |
| OpenCV threads | 1 |
| Warmups / timed iterations | 10 / 120 |

| Measured outcome | Value |
| --- | ---: |
| Astronaut face confidence | 0.932327 |
| Blank detections | 0 |
| Dynamic resolution test | Passed |
| Mean detector latency | 20.8455 ms |
| p95 detector latency | 21.0499 ms |
| Detector-only throughput, derived from measured mean latency | 47.972 FPS |
| Process PSS before OpenCV | 22,610 KiB |
| Process PSS after warmup | 66,791 KiB |
| Process PSS after timing | 65,015 KiB |

PSS values are process-memory snapshots. Peak memory and device-wide available RAM were not measured in the supplied run. Sustained performance on video and GPU or NPU acceleration also remain unmeasured. The [preliminary hardware report](preliminary_hardware_requirements.md) provides separate theoretical tensor-memory and compute estimates.

## Build and Windows verification

| Target or test | Actual result |
| --- | --- |
| Android APK build and static checks | `assembleDebug` succeeded. The debug APK was 87,997,020 bytes with SHA-256 `936757ec818d3a53aa7758f8952f254fd9e18d298f1c902a73230a373901f2db`. APK signature v2 verified. Manifest inspection confirmed the instrumentation entry point and no requested permissions. Both packaged fixture hashes and the arm64-v8a and x86_64 OpenCV ELF headers verified. This is the two-ABI experimental package size. |
| Local Android emulator | The x86_64 Google Play API 37 AVD booted far enough to appear in ADB as `unauthorized`. The disposable read-only test sessions were stopped. No APK installation or emulator inference result was obtained. |
| Windows unit and integration suite | 30 tests passed, including video I/O, blur, detector adapters and experimental tracking. |
| Windows YuNet fixture replay | One astronaut face at confidence 0.9323 with box `(178.2, 62.9, 89.9, 113.3)` in x, y, width, height order. Zero detections on the blank control. |
| Windows SCRFD graph probe | ONNX Runtime 1.32.0 CPU loaded the hash-verified checkpoint and returned nine finite tensors for a zero input of shape `[1,3,640,640]`. Each stride produced scores, boxes and landmarks with respectively 1, 4 and 10 columns and 12,800, 3,200 or 800 rows per stride. This establishes an output contract for the Android port. |

The initial ADB check showed no handset. The Galaxy S24 later appeared and was authorized over USB, enabling the physical-device run above. The Windows regression establishes expected output for the bundled image.

## Build and test on an authorized handset

The Windows host has Android Platform-Tools 37.0.1 (ADB 1.0.41), Android SDK API 37.0, Build-Tools 36.0.0, Gradle 9.6.0 and JDK 25.0.2. The isolated module uses Android Gradle Plugin 9.5.0, Java 17 source compatibility, minSdk 26 and targetSdk 37. It includes arm64-v8a for the handset and x86_64 for local smoke testing. [AGP 9.5 compatibility](https://developer.android.com/build/releases/agp-9-5-0-release-notes)

Prepare the files using the [existing Windows YuNet smoke setup](../README.md#reproduce-the-yunet-smoke-test). With Gradle 9.6.0 on PATH and the Android SDK installed, build from the repository root in PowerShell. On the phone, enable USB debugging, connect with a data-capable cable, unlock the screen, and accept the host fingerprint. If ADB lists `unauthorized`, check the prompt before proceeding. If ADB lists no handset, check USB mode, cable and the Samsung Windows USB driver. Substitute the authorized physical device's selector when more than one target is connected. Avoid including its serial in shared results. [Android hardware-device setup](https://developer.android.com/studio/run/device)

```powershell
$env:ANDROID_HOME = Join-Path $env:LOCALAPPDATA 'Android/Sdk'
gradle -p research/android-yunet --no-daemon assembleDebug
$adb = Join-Path $env:ANDROID_HOME 'platform-tools/adb.exe'
& $adb devices -l
& $adb -d shell getprop ro.product.model
& $adb -d shell getprop ro.soc.manufacturer
& $adb -d shell getprop ro.soc.model
& $adb -d shell getprop ro.board.platform
& $adb -d shell getprop ro.build.version.release
& $adb -d shell getprop ro.product.cpu.abilist
& $adb -d shell cat /proc/meminfo | Select-String '^(MemTotal|MemAvailable):'
$apk = Resolve-Path 'research/android-yunet/build/outputs/apk/debug/Day11YuNet-debug.apk'
& $adb -d install -r $apk.Path
& $adb -d shell am instrument -w -r org.faceblur.day11/.YuNetProbe
```

`MemTotal` is OS-visible RAM and `MemAvailable` is a point-in-time estimate. Require a `day11_result` and `INSTRUMENTATION_CODE: -1` in the output. Repeat with the phone offline to verify the bundled path. Once detector parity is established, test labeled frames from the Day 9 clips, then benchmark decode through verified export on the handset before comparing complete-pipeline speed, memory or coverage.
