# Three-video face-blurring evaluation

This Windows run evaluates the existing pipeline with the same defaults on `Mono.mp4`, `Stereo GS.mp4`, and `Stereo RS.mp4`. The clips were supplied by the user. The report contains no frames, and the exports and local review files are stored outside the synced workspace.

## Input metadata and compatibility

| Input | Resolution | Container duration | Video rate, nominal / average | Video frames | File size | Audio |
| --- | --- | ---: | --- | ---: | ---: | --- |
| `Mono.mp4` | 1280 × 720 | 132.703111 s | 30 / 29.999297 FPS | 3,981 | 45,925,939 bytes | One AAC-LC stream, 48 kHz, two channels |
| `Stereo GS.mp4` | 1712 × 480 | 143.635178 s | 30 / 29.999615 FPS | 4,309 | 18,861,590 bytes | One AAC-LC stream, 48 kHz, two channels |
| `Stereo RS.mp4` | 1712 × 480 | 152.000211 s | 30 / 29.999958 FPS | 4,560 | 24,471,834 bytes | One AAC-LC stream, 48 kHz, two channels |

FFprobe reported one progressive H.264 High video stream per file, 8-bit `yuv420p` with limited-range BT.709 signaling, zero start times, a `1/90000` video time base and even dimensions. The audio in each file is supported by the default AAC stream-copy path. Input video stream duration equals the listed container duration. The source audio stream durations are 132.640042, 143.625750, and 152.003542 seconds in table order. Timing was handled using the source presentation timestamps, including their small deviations from constant spacing.

The reader requires local MP4 with one video stream, square pixels if a pixel aspect ratio is declared, fixed dimensions, supported SDR 4:2:0 pixel formats and nonnegative increasing presentation timestamps. Rotation and display transforms, HDR, and audio transcoding are outside its current scope. The writer can copy a single AAC stream by default and refuses to overwrite a destination. It re-encodes the processed video with lossy H.264. Color and other source metadata are outside the verified preservation contract. The wide stereo inputs are processed as ordinary frames. The pipeline has no stereo-view association. [Video I/O](../video_io.py)

## Configuration used

The standard `blur_faces.py` entry point ran using OpenCV DNN CPU with `face_detection_yunet_2023mar.onnx`, SHA-256 `8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4`. Its default confidence is **0.80**, NMS threshold **0.30**, and candidate limit **5,000**. Detection runs once per frame at native resolution. Gaussian blur extends the detection box by **25% per side**, clips to the frame, and uses a solid fill when either padded side is smaller than eight pixels. Other regions use the existing face-size-dependent Gaussian sigma `max(3, 0.25 × longest ROI dimension)`. Each frame is independent. Audio was left enabled. [Entry point](../blur_faces.py) · [Detector](../face_detection.py) · [Masking](../face_blurring.py)

Processing used an Intel Core i5-12500H on Windows build 26300 with Python 3.13.1, OpenCV 4.13.0, PyAV 19.0.2 and FFmpeg 9.1 Essentials. An external observation harness called the normal CLI entry point, recorded its counters, timed elapsed wall time and queried Windows peak working set for that Python process. Measurements include initialization, inference, Gaussian blur, encode, AAC remux and the writer's output verification. Peak working set describes the Python process and excludes the separate FFmpeg process. The run used one job at a time and a fresh Python process for each input. These are single-run measurements.

## Processing results

| Input | CLI result | Frames processed | Frames with detections | Total detections | Wall time | Processing FPS | Peak working set |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Mono.mp4` | Completed | 3,981 | 170 (4.27%) | 171 | 670.95 s | 5.93 | 170.36 MiB |
| `Stereo GS.mp4` | Completed | 4,309 | 186 (4.32%) | 287 | 680.04 s | 6.34 | 170.25 MiB |
| `Stereo RS.mp4` | Completed | 4,560 | 223 (4.89%) | 344 | 712.04 s | 6.40 | 162.15 MiB |

Processing FPS is the frame count divided by elapsed wall time. It measures export throughput. The video stream's playback rate is listed separately. Detection counts include repeats across frames and may count a face once per stereo view.

## Export verification

The original input SHA-256 hashes matched before and after processing and again during verification. FFprobe confirmed the original resolution, nominal and exact average frame rates, video-stream durations and frame counts in all three exports. A separate PyAV check decoded all 12,850 source/export frame pairs in presentation order and matched their dimensions and exact presentation timestamps. It also matched the AAC codec configuration, packet timestamps, packet durations and payload bytes for every packet. The video encoder re-encoded every frame. All outputs are larger than the originals and the original explicit BT.709 color tags are absent from the new video streams.

| Export | Container duration | Output size | AAC packets |
| --- | ---: | ---: | ---: |
| `Mono - blurred.mp4` | 132.703111 s | 96,684,633 bytes | 6,217 |
| `Stereo GS - blurred.mp4` | 143.635178 s | 83,311,698 bytes | 6,732 |
| `Stereo RS - blurred.mp4` | 152.003542 s | 85,126,076 bytes | 7,125 |

FFprobe reports a 3.331 ms longer container duration for the `Stereo RS` export. Its video stream still ends at 152.000211 s and its AAC stream retains its original 152.003542 s duration. The output container duration includes the original AAC tail. Both other container durations match exactly to the reported precision.

The exports are in `%LOCALAPPDATA%/FaceBlurringPipeline/three-video-evaluation-20261212-213229-d6113e/exports/`. No footage was added to the repository. All 35 existing regression tests passed.

## Visual quality observations

Manual review compared 12 evenly spaced source/export frame pairs per clip plus close-ups of difficult scenes and likely blur regions. To find additional examples of unnecessary blur, a comparison sampled every 15th frame and flagged large local losses of detail for visual confirmation. Faces printed on packaging count as unnecessary blur for the purpose of protecting people in the scene. The source footage was not exhaustively labeled. These examples show observed misses, coverage gaps and false blurs. They cannot establish recall, a false-positive rate or the duration of continuous exposure.

| Input | Observed face coverage | Observed unnecessary blur |
| --- | --- | --- |
| `Mono.mp4` | A small, downward-facing face showed no visible mask at 18.001 s. A partly blocked profile was visibly blurred at 41.000 s and exposed at 42.001 s. A different profile was covered at 84.000 s and exposed again at 84.267 s. | A shelf product was visibly blurred at 1.500 s. |
| `Stereo GS.mp4` | At 21.000 s, a cropped face was blurred in the right view and visibly exposed in the left view. At 99.001 s, the dark side profile under a cap showed no clear mask in either view. A face was visibly blurred in both views at 102.001 s. | Printed faces on shelf products were blurred at 55.500 and 56.500 s. |
| `Stereo RS.mp4` | A small side profile in the left view showed no visible mask at 54.033 s. A closer face was blurred in both views at 57.033 s. The right-view mask at 107.500 s left the outer cheek/ear area visible. The turned face at 108.033 s and smaller face at 114.033 s were exposed in both views. | Shelved products were blurred at 61.000 s and a printed face on packaging was blurred at 134.500 s. |

The sampled pairs showed no obvious unintended scaling, crop or stereo layout change. The masks have visible rectangular boundaries, and nearby frames can switch between masked and exposed as a face moves. The color metadata difference remains relevant to playback software even where a sample pair looks similar.

## Overall comparison

The unchanged pipeline completed all three exports with matching video timelines and AAC data. Stereo RS had the highest processing throughput at 6.40 FPS and the most detection boxes at 344. Mono had the lowest throughput at 5.93 FPS. These three clips differ in duration, composition and face opportunities. In the stereo clips a person may appear twice in a frame, and shelf products account for some detections. The counts do not establish comparative face coverage.

Every export contains visibly exposed faces in the reviewed samples. Treat the files as review copies and check faces in both stereo views before sharing. Current coverage is insufficient for unattended anonymisation.
