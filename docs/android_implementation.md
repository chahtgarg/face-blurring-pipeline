# Android build and device testing

The experimental instrumentation APK processed public clips on a Samsung Galaxy S24 SM-S921B with Exynos 2400, Android 17 / SDK 37 and arm64-v8a. It uses `MediaExtractor` and `MediaCodec` to process silent SDR H.264 clips and records timing and memory. YuNet uses OpenCV DNN CPU 4.13.0. The comparison also runs SCRFD-500MF on ONNX Runtime Android CPU 1.32.0. The module is a test harness for the experimental pipeline, with app-private inputs and outputs. [Source module](../research/android-yunet) · [Measured Android results](final_report.md)

## Build from Windows

1. Complete the [Windows setup](../README.md#windows-setup) to populate `.venv/smoke-data/`. The Android asset task verifies both public fixture hashes.
2. Install Android SDK Platform 37 and Platform-Tools. Use Gradle 9.6.0 and a compatible JDK. The project was verified with JDK 25.0.2, Build-Tools 36.0.0 and Android Gradle Plugin 9.5.0. Point `ANDROID_HOME` at your SDK and put Gradle on `PATH`. [Android SDK setup](https://developer.android.com/studio/intro/update#sdk-manager)
3. Run the build from the repository root. The first resolution needs network access to the configured Gradle repositories. Add `--offline` for later builds using the local dependency cache.

```powershell
gradle -p research/android-yunet assembleDebug
```

The APK is `research/android-yunet/build/outputs/apk/debug/Day11YuNet-debug.apk`. The APK bundles the YuNet fixture and astronaut image. The SCRFD benchmark supplies its exact research-only checkpoint separately to app-private storage. [Checkpoint and reproduction steps](final_report.md#reproduce)

## Run the device smoke test

Enable USB debugging, connect and unlock the phone, then accept the host fingerprint if prompted. Use a single USB target for these commands. Omit device serials from shared logs. [Android hardware-device setup](https://developer.android.com/studio/run/device)

```powershell
$adb = Join-Path $env:ANDROID_HOME 'platform-tools/adb.exe'
& $adb devices -l
& $adb -d install -r research/android-yunet/build/outputs/apk/debug/Day11YuNet-debug.apk
& $adb -d shell am instrument -w -r org.faceblur.day11/.YuNetProbe
```

A passing YuNet smoke test emits `day11_result` and `INSTRUMENTATION_CODE: -1`, with one detection on the astronaut, zero on the blank control, and a passing dynamic-size round trip. Reproduce video runs separately using the [synthetic fixture](day12_android_video_benchmark.md#reproduce) or [fresh-footage runner](final_report.md#reproduce).

## Scope and remaining measurements

- Device inference measurements use CPU. GPU and NPU execution, fallbacks, sustained speed, thermal behavior and battery impact still need device measurements. See the preliminary report for Android runtime options and for estimates kept separately from measured values. [Hardware research](preliminary_hardware_requirements.md)
- The AAC probe passed a separate packet-preservation and sync fixture. Android video benchmark exports were silent. [AAC evidence](day13_real_world_validation.md#separate-android-aac-passthrough-test)
- Compare only matched clips, detector settings and resolutions. The image smoke result measures detector speed. The video benchmarks include decode, conversion, inference, masking and encoding. App PSS is a sampled process measurement and has different scope from Windows working set. [Benchmark index](benchmark_results.md)
