# Experiments and 15-day schedule

## Reproducible evaluation

- Assemble 12 short real clips with consent or explicit reuse permission, ideally 10–30 seconds each. Include well-lit controls, no-face negatives, 720p and 1080p, close and distant faces, profiles, occlusion, multi-person crossings, handheld pans, fast movement, dark/backlit scenes and hard cuts. Add synthetic fixtures for timing, orientation, audio and corrupt-input tests. Keep real footage, labels and detailed logs in non-synced local storage.
- Split by clip and recording session before tuning, aiming for four development and eight held-out clips. Annotate every frame in short evaluation segments with visible face boxes, temporary track IDs and difficulty tags. Review ambiguous boxes and mark ignore regions by a written rule. Use longer clips for throughput and memory stability.
- Run all three detectors on identical decoded frames with the same preprocessing budget (for example 640-pixel maximum input side before model-specific transforms), CPU/thread settings and source dimensions. Calibrate native thresholds on the development split. Record actual inference dimensions so the model-specific resize is visible. Run a separate model-specific tuned comparison and freeze each profile before opening the held-out split.
- Compare raw boxes, then apply the same temporal and masking policy for end-to-end coverage. Ablate detector-only, padding, short track hold and smoothing. Add accepted optical-flow or higher-resolution changes only with a recorded development-set result.
- Match detections one-to-one at box IoU ≥ 0.50, using descending scores for AP where meaningful. Count matched boxes as TP, unmatched detections as FP and unmatched annotated faces as FN according to the ignore policy. Report precision, recall and F1 with counts. Report AP only where scores are available. Background true negatives have no useful denominator in box detection.
- Measure privacy directly. Compute the fraction of each annotated face box covered by the union of output masks. Report faces below a provisional 95% coverage threshold, frames with any exposed face, longest consecutive under-covered interval per track using source timestamps, and false masking on no-face frames. Inspect first appearance, cuts and longest gaps manually. Box overlap is a geometry proxy, so also review anonymization strength, flicker, distortion and A/V sync in playback.
- Use one cold run and at least three independent timed runs per combination where feasible. Keep model initialization, warm inference and full-job timings distinct. Record stage mean and p95 latencies and completed frames divided by complete job wall time for end-to-end FPS. Record peak sampled working set for the process tree, plus its sample interval and any OS peak counter. Report on-disk model bytes and include a run manifest with clip IDs, permitted hashes, settings, exact command, build/model hashes, date, device and runtime.

## Hardware runs

- **Windows baseline:** CPU first, with plugged-in status and power profile recorded. Check OpenCV build info and available OpenCL targets on Iris Xe. Compare an accelerated path only after confirming execution and coverage parity. Record video codec hardware acceleration separately.
- **Windows constrained simulation:** First cap detector and codec threads and constrain inference resolution as separate changes. If the host supports it, launch the whole job tree in a Windows Job Object with a proposed 1 GiB committed-memory cap and a CPU hard cap, calibrated and recorded for the host. Verify enforcement and graceful handling before comparing coverage and throughput. Lower thread counts alone are a scheduling constraint. Report simulator settings separately from phone tests. [Windows Job Objects](https://learn.microsoft.com/en-us/windows/win32/procthread/job-objects), [CPU rate control](https://learn.microsoft.com/en-us/windows/desktop/api/winnt/ns-winnt-jobobject_cpu_rate_control_information)
- **Android device:** Use the same clips and corresponding frozen profiles where valid. Compare the same BlazeFace model across platforms if both load it. Record decoder/encoder, CPU or delegate, release build settings, thermal state, PSS and available power metrics. See the [Android plan](android_implementation.md).

## Fifteen-day development schedule

Day 1 covers the current planning phase. Days 2–15 begin after approval.

| Day | Objective and work | Test or deliverable | Dependency or risk |
| --- | --- | --- | --- |
| 1 | Inspect environment, read papers and survey existing systems. Agree on scope and initial models. | Planning documentation and approval checkpoint. | Done through planning. Real clips need consent or explicit reuse terms. |
| 2 | Set up Windows venv, pin packages and model hashes, provision FFmpeg and start Android SDK setup. Create clip manifest and annotation rules. | Import and model-load smoke tests, tiny local media fixture, tool/version log. | Windows wheel conflicts, SDK/JDK pairing, available clip rights. |
| 3 | Build the incremental decoder/writer and CLI skeleton. Probe streams and preserve original timing. | Round-trip a synthetic CFR clip and exercise corrupt-input failures. | Encoder availability and time-base conversions. |
| 4 | Implement YuNet, padded regions, Gaussian blur and pixelation. | Unit tests for edge clipping and overlap, first reviewed real-clip export. | Incorrect rotation or letterbox reversal can expose faces. |
| 5 | Add Haar and BlazeFace adapters, freeze preprocessing and start evaluation labels. | Same-frame model smoke comparison and annotated development sample. | Full-range compatibility. Use documented model and adapter fallback if needed. |
| 6 | Add box association, short holds and cut resets. Test smoothing against ground truth. | Crossing, fast motion, gap and cut tests. Detector versus tracker ablation. | Drift and stale masks across scene cuts. |
| 7 | Harden audio/timestamps, cancellation and staged publication. | CFR/VFR, silent/audio, offset and rotation tests. Verify no usable partial output after injected failure. | Mux compatibility, A/V sync and unsupported clips. |
| 8 | Complete ground truth, implement the evaluation harness and tune on development clips. | Reviewed labels, frozen profiles, reproducible run manifest. | Annotation labor and biased scenario sampling. |
| 9 | Run all three frozen Windows CPU configurations and review difficult clips. | Measured accuracy, mask coverage, latency, FPS, working set and quality tables. | Run variance and data quality. Repeat suspect runs. |
| 10 | Test constrained Windows and verified GPU paths. Reproduce any privacy regressions. | Clearly labeled constrained results and GPU data or recorded unavailability. | No supported acceleration or unavailable job caps. Reserve time for debugging. |
| 11 | Connect S24, validate ARM64 runtime and build Kotlin MediaPipe detector on real frames. | ADB authorization, runtime/model manifest and CPU smoke results. | USB cable, OEM driver, package compatibility and physical device access. |
| 12 | Wire Android sequential decoding, masks, encoding and muxing. | Reviewed offline short MP4 export with validated timestamps and selected audio. | Decoder/encoder format, rotation and mux interleaving. |
| 13 | Benchmark Galaxy S24 on representative real clips. | Per-stage and full-job latency/FPS, PSS and measured or unavailable power evidence. | Thermal throttling, rail support, USB charging. Repeat with controlled conditions. |
| 14 | Fix high-priority leaks and repeat regression and hardware tests. | Failure-case review, revised results with versioned configurations. | Keep held-out results tied to the frozen build. Use a fresh held-out slice for retuned profiles. |
| 15 | Run final reproducibility pass and complete the technical report and Android instructions. | Tested desktop and device deliverables or explicit open blockers, final measured tables and limitations. | Keep unsupported combinations and outstanding review findings visible. |

## Work log

| Date | Actions and results | Next |
| --- | --- | --- |
| 2026-12-01 | Read project brief. Workspace empty and Git status reported no repository. Inventory used PowerShell/Python and registry data after CIM access was denied. Read detector papers, model cards, product docs and runtime docs. Proposed YuNet/Haar/BlazeFace with per-frame detection and short geometric tracking. | Await approval. Then capture exact dependency pins, commands, fixture provenance, failures and fixes in this log. |
| 2026-12-04 | Approved Windows setup. Verified Windows x64 wheel resolution for Python 3.13.1, created an isolated virtual environment, installed pinned OpenCV and NumPy, and passed the CPU YuNet still-image and blank-frame checks. Network connections from the sandbox failed and the approved PyPI and GitHub calls succeeded. | Verify FFmpeg and video handling in the next smoke test. |
| 2026-12-04 | Installed checksum-verified portable FFmpeg and FFprobe 9.1. Passed PowerShell command checks, synthetic video metadata and frame extraction, variable timestamp checks, and AAC stream-copy verification. Reran YuNet and `pip check` successfully. | Video pipeline work and Android Platform-Tools remain pending. |
| 2026-12-04 | Implemented the Day 4 streaming reader and writer. Installed PyAV 19.0.2 after the sandboxed package lookup failed. Tested CFR, VFR, AAC offsets, packet preservation, and failure cleanup on synthetic clips. Reran FFmpeg and YuNet smoke tests. | Review the video I/O API before integrating frame processing. |
| 2026-12-04 | Implemented the Day 5 YuNet adapter, padded blur, and streaming CLI. Reused the existing model and Python dependencies. All integration and regression tests passed on public or synthetic inputs. | Temporal tracking, detector comparison and benchmarks are pending. |
| 2026-12-06 | Measured the [pre-tracking YuNet baseline](day6_yunet_evaluation.md) on four public excerpts. Reviewed the flagged blur regions in the exports and recorded exposure durations. | Compare against the same baseline if tracking is added. |

## YuNet smoke test

PyPI shows Windows x64 wheels compatible with CPython 3.13 for the selected OpenCV and NumPy releases. The installer dry run resolved both pins with `--only-binary=:all:` before installation. Published compatibility also covers PyAV, MediaPipe Tasks, ONNX Runtime, psutil and pytest. Those libraries have not been resolved or tested together here. [OpenCV wheels](https://pypi.org/project/opencv-python/4.13.0.92/), [NumPy wheels](https://pypi.org/project/numpy/2.4.5/), [PyAV wheels](https://pypi.org/project/av/), [MediaPipe Python support](https://developers.google.com/edge/mediapipe/solutions/setup_python), [ONNX Runtime wheels](https://pypi.org/project/onnxruntime/), [psutil](https://pypi.org/project/psutil/), [pytest](https://pypi.org/project/pytest/)

| Artifact | Size in bytes | SHA-256 |
| --- | --- | --- |
| OpenCV Zoo March 2023 YuNet ONNX | 232589 | `8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4` |
| scikit-image v0.25.2 NASA astronaut PNG | 791555 | `88431cd9653ccd539741b555fb0a46b61558b301d4110412b5bc28b5e3ea6cb5` |

The ONNX hash matches the upstream Git LFS pointer. The image depicts astronaut Eileen Collins and is sourced from NASA via the scikit-image fixture. Both files are stored under the ignored virtual environment. [OpenCV Zoo model](https://github.com/opencv/opencv_zoo/blob/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx), [image provenance](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.astronaut)

The [README](../README.md#reproduce-the-yunet-smoke-test) contains the PowerShell commands run from the workspace root. Python 3.13.1 with OpenCV wheel 4.13.0.92 and NumPy 2.4.5 passed `pip check`. YuNet via OpenCV DNN CPU at threshold 0.80 detected one face in the 512 × 512 astronaut fixture. The box was `(178.2, 62.9, 89.9, 113.3)` in x, y, width and height, with score 0.9323. The all-black 512 × 512 control produced zero detections. These checks validate model loading and basic inference on this configuration.

## FFmpeg video smoke test

Installed the portable Windows x64 FFmpeg 9.1 Essentials build from Gyan, a provider linked from the FFmpeg download page. The `ffmpeg-9.1-essentials_build.7z` archive matched the provider's SHA-256 `835b9a733445ba7a56a37a26cf7bde84e2f3ce7da2a8ec984276bb2abb1b922c`. After the default connection was blocked, the approved download succeeded. Windows `tar.exe` extracted FFmpeg, FFprobe and the upstream license and readme under `.tools`. Both commands returned version 9.1 from the PowerShell session PATH. [FFmpeg Windows downloads](https://ffmpeg.org/download.html), [Gyan package and checksum](https://www.gyan.dev/ffmpeg/builds/)

| Check | Observed result |
| --- | --- |
| Read container and streams | 2.000 s MP4, H.264 video at 320 × 240 and mono AAC at 48 kHz |
| Read decoded frame timestamps | 18 frames at time base 1/12000. The first three presentation times were 0.000000, 0.166667 and 0.250000 s, showing unequal spacing. |
| Extract and read individual images | Three PNGs, each 320 × 240. The source frame timestamps come from FFprobe's frame records. |
| Re-encode video | All 18 output video PTS values and the video time base exactly matched the source. |
| Copy audio | All 95 audio packets matched by PTS, duration and SHA-256 payload hash after conversion. |
| YuNet regression check | Still-image score 0.9323, zero detections on the blank control, and no broken Python requirements. |

The [README](../README.md#reproduce-the-video-smoke-test) contains the version and execution commands. The smoke test uses FFprobe's stream, frame and packet reports and FFmpeg's explicit stream mapping and audio stream copy. These results cover the generated MP4 and its H.264/AAC tracks. [FFprobe documentation](https://ffmpeg.org/ffprobe.html), [FFmpeg documentation](https://ffmpeg.org/ffmpeg.html)

## Day 4 streaming video I/O

Ran `python -m unittest discover -s tests -v` using the workspace virtual environment and portable FFmpeg/FFprobe on PATH. All **8 tests passed**. The tests checked 30000/1001 CFR and replacement pixels, VFR and nonzero video/audio starts, AAC packet identity and track selection, audio omission, missing and corrupt inputs, rejected rotation, truncated input, existing output protection, incomplete writes and failed mux cleanup. The existing FFmpeg smoke test again matched 18 video timestamps and 95 audio packets. The YuNet regression returned one face at 0.9323 and zero detections on the blank image. `pip check` reported no broken requirements.

The first two-track test compared FFprobe's audio disposition flags along with payloads. MP4 marks the single selected output track as default. The test now compares codec, sample rate, channel count, time base, start time, and packet timing and hashes independently of track disposition.

### Windows memory observation

Generated silent H.264 fixtures at 640 × 360 and 30 FPS with FFmpeg's `testsrc2`. For each fixture, started a fresh Python process, measured its working set after importing the module, then iterated over the reader and wrote each frame directly. Measured the process lifetime peak working set using Windows `GetProcessMemoryInfo` after validation and publication. These were single runs. Fixture generation and external FFmpeg audio muxing were outside the measured processes.

| Synthetic input | Frames | Working set before opening | Peak working set | BGR bytes if all decoded frames were retained |
| --- | ---: | ---: | ---: | ---: |
| 2 seconds | 60 | 40.57 MiB | 57.82 MiB | 39.55 MiB |
| 30 seconds | 900 | 40.85 MiB | 57.54 MiB | 593.26 MiB |

The longer clip decoded 15 times as many frames with a similar peak working set in this test. Memory can vary with resolution, codec, downstream frame retention and system conditions. This measurement covers Windows video I/O on synthetic silent input.

## Day 5 YuNet face blurring

The [CLI](../README.md#blur-faces-in-a-video) instantiates the existing March 2023 YuNet CPU model, calls it on every decoded BGR frame, and passes its boxes to a replaceable blur function. The initial method expands each side by 25% of the box dimension, clips at image edges, and applies size-scaled Gaussian blur. If the padded region is less than 8 pixels across on either axis, it uses a solid mask. The writer receives the original frame timing and publishes only after the full job succeeds. No new dependencies were installed.

| Check | Observed result |
| --- | --- |
| `python -m unittest discover -s tests -v` | 15 tests passed, including 7 new face-blurring tests and all 8 existing video I/O tests. |
| Mixed synthetic MP4 | A 1024 × 512 variable-frame-rate clip made from two copies of the public astronaut image and a blank frame produced 4 detections across 2 of 3 frames. Pixel checks confirmed both padded face regions changed and the blank frame remained black. |
| Timing and audio | All three presentation timestamps (0.000, 0.125 and 0.375 s), their durations and the video time base matched after blurring. FFprobe matched copied AAC packet timestamps, durations and SHA-256 payload hashes. |
| Blank-only MP4 | The 320 × 240 fixture completed with zero detections. The CLI stated that no face regions were blurred and requested review. |
| Failure handling | Injected a detector exception and a blur exception after one frame had been written. Each run left no output or staging folder. A CLI run with a missing model returned exit code 1 and left no output. |
| Existing smoke checks | YuNet detected one face in the source photo at confidence 0.9323 and zero faces on the blank image. FFmpeg matched 18 video timestamps and 95 audio packets in its own smoke test. `pip check` found no broken requirements. |

These checks use the [public astronaut fixture and model](#yunet-smoke-test). They verify processing behavior on known inputs. Per-frame detections may miss small, occluded or poorly lit faces, and heavy blur can still leave identifying features. Review exports before sharing. Android, performance and real-world accuracy were outside this milestone.

For subsequent entries, record the date, objective, command and working directory, dependency or artifact version, observed result, problem and fix, and next action. Capture `python -m pip freeze`, `ffmpeg -version`, `ffprobe -version`, and `Get-FileHash -Algorithm SHA256` for selected model files once the environment is provisioned. Use non-identifying filenames and clip IDs in shared records.
