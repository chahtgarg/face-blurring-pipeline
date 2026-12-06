# Android implementation plan

**Target** is the user's Samsung Galaxy S24 with 8 GB RAM. Confirm the variant, Android build and available acceleration on the physical device. No connection or device benchmark has been verified.

On 4 December 2026, the Windows setup check found Android Studio and its bundled JDK 25.0.4. ADB was absent from PATH and the default SDK path checked. Use Android Studio's SDK Manager to confirm the SDK location and provision Platform-Tools if needed.

## Runtime choice

| Runtime | Proposed use | Considerations |
| --- | --- | --- |
| MediaPipe Tasks | First Kotlin integration with a bundled BlazeFace artifact and synchronous video inference | Keeps model selection under project control. Supply monotonically increasing millisecond timestamps to the task, and preserve the original microsecond PTS separately for muxing. Use CPU first and test the GPU delegate if supported. [Face Detector](https://developers.google.com/edge/mediapipe/solutions/vision/face_detector) |
| LiteRT (TensorFlow Lite) | Optional lower-level TFLite path for controlled inference and delegate experiments | Requires explicit preprocessing and model-specific postprocessing. Use its model benchmark to isolate inference from decode and encode. [LiteRT benchmarks](https://developers.google.com/edge/litert/models/measurement) |
| ONNX Runtime Mobile | Optional cross-platform YuNet experiment with a verified model export | Decode outputs and reproduce preprocessing, NMS and coordinates yourself. Record execution provider and CPU fallback. [ONNX Runtime Mobile](https://onnxruntime.ai/docs/tutorials/mobile/) |
| ML Kit Face Detection | Bundled SDK fallback for an Android-only comparison | Bundling avoids downloading the model before first use. Google discloses SDK communication and performance/utilization metrics. Evaluate that behavior against the local-only requirement before using it with sensitive footage. [Android setup](https://developers.google.com/ml-kit/vision/face-detection/android), [Google terms and privacy](https://developers.google.com/ml-kit/terms) |

## Windows-to-phone setup after approval

1. Open Android Studio's SDK Manager and install SDK Platform-Tools if absent. Use the Gradle wrapper and a JDK supported by the chosen Android Gradle Plugin, preferably through Android Studio's configured Gradle JDK. Add the SDK's platform-tools directory to the PowerShell session PATH.
2. On the phone, enable Developer options and USB debugging. Use a data-capable USB-C cable, unlock the phone and accept the laptop's debugging fingerprint. If Windows does not detect it, check the cable, USB mode and OEM driver. [Run apps on a hardware device](https://developer.android.com/studio/run/device)
3. Run these commands in Windows PowerShell after authorization. Use a single connected device for this sequence. Omit device serials from published logs.

```powershell
adb version
adb devices -l
adb shell getprop ro.product.model
adb shell getprop ro.soc.model
adb shell getprop ro.product.cpu.abilist
adb shell getprop ro.build.version.release
adb shell dumpsys meminfo
```

Use an ARM64 build. After the app exists, select the phone in Android Studio and deploy a release-like build for measurement. Use a locally transferred consented fixture and pick it through the Android file picker. Repeat with the phone offline to confirm the bundled path works.

## Video pipeline

Use scoped storage and user-selected inputs. Read selected streams with MediaExtractor. Decode sequentially with MediaCodec, convert analysis images using a reusable buffer, run detection and tracking in oriented frame coordinates, then apply masks and encode with preserved video timestamps. Start with SDR H.264 MP4 and up to one compatible audio track. Mux authorized audio samples with MediaMuxer, maintaining timing and verifying the output. Prototype frame and color conversions early because image formats and stride behavior are codec-dependent. Stage processed output in app-private storage until validation. Publish the chosen export after a successful run. [MediaExtractor](https://developer.android.com/reference/android/media/MediaExtractor), [MediaCodec](https://developer.android.com/reference/android/media/MediaCodec), [MediaMuxer](https://developer.android.com/reference/android/media/MediaMuxer)

## Device measurement

- Run the same source clips and model artifact as Windows where possible. Record phone model, SoC, operating system, thermal state, battery level, charger/USB state, brightness and delegate. Stabilize conditions between runs.
- Use monotonic elapsed time for decode, preprocess, detection, tracking, masking and encode. Include startup and mux completion in full-job FPS. Compare cold and repeated runs.
- Sample the app process with `adb shell dumpsys meminfo <app-package>` for PSS (proportional set size). Note sample frequency and keep it distinct from Windows working set. Capture a profiler trace in a separate run if tracing affects timing.
- Use Perfetto power rails or battery current and voltage where exposed. Measure long enough to observe changes and compare with an idle baseline in matching conditions. Label battery-derived estimates as whole-device and record charging state. Report power as unavailable if rail or battery signals are unusable. [Perfetto power data sources](https://perfetto.dev/docs/data-sources/battery-counters)
