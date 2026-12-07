# Day 9 held-out face detector evaluation

Run on 6 December 2026. The three Day 8 shortlisted checkpoints and thresholds were fixed before scoring. No tracking was used.

## Public footage and annotations

The material came from six public recordings distinct from the three evaluated on [Day 6](day6_yunet_evaluation.md) and reused on Days 7 and 8. Two excerpts come from different intervals of the same hallway recording. The seven excerpts contain 82 labeled frames, 83 face instances and 24 frames with no labeled face over 10.25 seconds. Frame counts include all prepared frames.

| Prepared excerpt | Source, start and duration | Frames / faces | Content |
| --- | --- | ---: | --- |
| `entrance.mp4` | Intel, [face-demographics-walking.mp4](https://github.com/intel-iot-devkit/sample-videos/blob/master/face-demographics-walking.mp4), 18.25 s / 1.75 s | 14 / 17 | Distant hallway faces, doorway occlusion and a second person emerging |
| `exit.mp4` | Intel, [face-demographics-walking.mp4](https://github.com/intel-iot-devkit/sample-videos/blob/master/face-demographics-walking.mp4), 24.75 s / 1.50 s | 12 / 13 | Faces grow toward camera, turn and leave past the image edges |
| `driver.mp4` | Intel, [driver-action-recognition.mp4](https://github.com/intel-iot-devkit/sample-videos/blob/master/driver-action-recognition.mp4), 252.75 s / 1.50 s | 12 / 17 | Driver looking down and sideways in a shadowed cabin with windshield reflections |
| `workers.mp4` | Intel, [worker-zone-detection.mp4](https://github.com/intel-iot-devkit/sample-videos/blob/master/worker-zone-detection.mp4), 39.25 s / 1.50 s | 12 / 24 | Two small workers at a distance, hard hats, side or downward angles |
| `briefing.mp4` | White House, [Final Days scene](https://commons.wikimedia.org/wiki/File:Final_Days_scene.ogv), 6.50 s / 1.50 s | 12 / 12 | Briefing-room speaker and a cut to a darker hallway, including a profile |
| `door.mp4` | Intel, [people-detection.mp4](https://github.com/intel-iot-devkit/sample-videos/blob/master/people-detection.mp4), 5.25 s / 1.50 s | 12 / 0 | Rear-view people and doorway occlusion, used as a no-target control |
| `graphic.mp4` | CDC, [Flu Can Be Very Serious](https://commons.wikimedia.org/wiki/File:Flu_Can_Be_Very_Serious_(-15).webm), 10.50 s / 1.00 s | 8 / 0 | No-face text and graphic control |

Intel publishes its sample videos under [CC BY 4.0](https://github.com/intel-iot-devkit/sample-videos/blob/master/LICENSE). Wikimedia Commons attributes the other two clips to the White House and CDC and lists them as U.S. public domain on the linked file pages. Changes to all clips were trimming, resampling, scaling, muting and re-encoding. Source media, exports and weights were kept local.

One annotator chose intervals and marked each prepared frame by visually inspecting contact sheets and enlarged details before seeing detector output. Boxes are approximate, half-open pixel coordinates `[left, top, right, bottom]`. A box covers the visible facial region, clipped at the frame boundary. Small faces, side or downward faces, and partially clipped faces are included when features can be discerned. Rear views and indistinct heads are excluded. Track letters link a person within one excerpt only. The [annotation manifest](day9_labels.json) records every box, excerpt-relative presentation timestamps in units of 1/8000 second, source offsets, source URLs and SHA-256 hashes for originals and prepared clips. Original source offsets identify the extraction window. Frame timestamps refer to the resampled excerpt.

## Evaluation setup

- The runner verifies the Day 8 model hashes, prepared clip hashes, dimensions, time base, timestamp and duration for every frame. Each detector saw the same decoded 640 × 360 frames at 8 FPS. All models used 40% blur padding on each side. Each kept its fixed Day 8 cutoff and preprocessing.
- The [Day 6 scoring rules](day6_yunet_evaluation.md#measurement) were reused. A detector miss means no score-ordered, one-to-one raw-box match at IoU ≥ 0.50. Exposure or under-coverage means that the union of padded blur rectangles covers less than 95% of a labeled box. Zero coverage is completely unmasked and is a subset of under-coverage. An unmatched detector box can still contribute to coverage. False-blur flags are padded detections with zero label overlap. Longest exposure is the largest sum of successive under-covered frame durations on a track within one excerpt.
- Host was Windows 11 x64 build 26300 with an Intel Core i5-12500H, 16 logical processors and 16,849,944,576 bytes OS-visible RAM, as in Day 8. The benchmark used the existing research environment with Python 3.13.1, OpenCV 4.13.0 (`opencv-contrib-python` 4.13.0.92), NumPy 2.4.5, PyAV 19.0.2, ONNX Runtime 1.32.0, PyTorch 2.9.1+cpu and torchvision 0.24.1+cpu. FFmpeg 9.1 Essentials prepared the clips. OpenCV used one worker, ONNX Runtime one intra-op and one inter-op thread, and PyTorch one intra-op and one inter-op thread.
- Each configuration ran in a fresh process. After four warm-up detections and one scoring pass, it ran three full decode, detect, mask, encode and output-verification passes. Mean and p95 detector latency include adapter preprocessing, inference and postprocessing on 246 frames. Full-pipeline FPS uses all 246 frames divided by the total processing time across the three passes. Peak RAM is the Windows process lifetime peak working set of the Python process, including imports and video I/O. Test media is silent. The runs include no audio-processing cost.

| Detector | Exact tested weights | Fixed configuration |
| --- | --- | --- |
| YuNet March 2023 | `face_detection_yunet_2023mar.onnx`, 232,589 bytes. [OpenCV Zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) | OpenCV DNN CPU, 640 × 360 BGR, score 0.75, built-in NMS 0.30 |
| SCRFD-500MF | `det_500m.onnx` from `buffalo_sc.zip`, 2,524,817 bytes. [InsightFace model pack](https://github.com/deepinsight/insightface/releases/download/model-zoo/buffalo_sc.zip) | ONNX Runtime CPU, top-left 640 × 640 padded canvas, RGB, normalization `(pixel − 127.5) / 128`, stride-head decoder, score 0.50, NMS 0.40 |
| RetinaFace MobileNetV1-0.25 | `mobilenet0.25_Final.pth`, 1,786,259 bytes. [Py-FEAT checkpoint](https://huggingface.co/py-feat/retinaface/blob/main/mobilenet0.25_Final.pth) | PyTorch CPU, 640 × 360 BGR minus (104, 117, 123), reference priors, score 0.60, NMS 0.40. [Pinned reference implementation](https://github.com/biubug6/Pytorch_Retinaface/tree/b984b4b775b2c4dced95c1eadd195a5c7d32a60b) |

Models have different internal input shapes, scoring distributions and suppression behavior. Holding each setting fixed measures how the shortlisted integrations generalize at their existing operating points. It does not match numerical confidence scores across models.

## Day 9 measured results

Each run completed all 82 frames and 83 labeled face instances. Under-coverage includes the completely unmasked instances. Inference latency includes preprocessing and postprocessing.

| Detector | Misses | Under-covered | Completely unmasked | False blurs | Longest exposure (s) | Mean latency (ms) | p95 latency (ms) | Full-pipeline FPS | Peak RAM (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| YuNet 0.75 | 47 | 45 | 45 | 0 | 1.500 | 79.04 | 106.36 | 7.71 | 95.77 |
| SCRFD-500MF 0.50 | 37 | 24 | 18 | 0 | 0.625 | 154.42 | 210.44 | 4.51 | 143.43 |
| RetinaFace MobileNetV1-0.25 0.60 | 38 | 37 | 37 | 0 | 1.500 | 201.47 | 259.30 | 3.63 | 322.65 |

The three full-pipeline pass times in seconds were 11.054, 10.629 and 10.215 for YuNet, 18.099, 18.783 and 17.647 for SCRFD, and 21.521, 23.250 and 22.959 for RetinaFace.

Each cell below shows misses / under-covered / completely unmasked / false blurs / longest exposure in seconds.

| Excerpt | YuNet | SCRFD | RetinaFace |
| --- | --- | --- | --- |
| Entrance | 13 / 11 / 11 / 0 / 1.125 | 11 / 5 / 5 / 0 / 0.500 | 9 / 8 / 8 / 0 / 0.875 |
| Exit | 5 / 5 / 5 / 0 / 0.625 | 2 / 2 / 1 / 0 / 0.125 | 0 / 0 / 0 / 0 / 0.000 |
| Driver | 5 / 5 / 5 / 0 / 0.625 | 5 / 5 / 5 / 0 / 0.625 | 5 / 5 / 5 / 0 / 0.625 |
| Workers | 24 / 24 / 24 / 0 / 1.500 | 19 / 12 / 7 / 0 / 0.375 | 24 / 24 / 24 / 0 / 1.500 |
| Briefing | 0 / 0 / 0 / 0 / 0.000 | 0 / 0 / 0 / 0 / 0.000 | 0 / 0 / 0 / 0 / 0.000 |
| Door control | 0 / 0 / 0 / 0 / 0.000 | 0 / 0 / 0 / 0 / 0.000 | 0 / 0 / 0 / 0 / 0.000 |
| Graphic control | 0 / 0 / 0 / 0 / 0.000 | 0 / 0 / 0 / 0 / 0.000 | 0 / 0 / 0 / 0 / 0.000 |

- **SCRFD** had the best mask coverage in the distant-worker and hallway-entrance excerpts. In the worker excerpt it missed 19 strict box matches but left only 7 instances completely unmasked. Padded detections covered at least part of several faces whose raw boxes failed the match. Its longest gap was the first five samples of the cropped cabin passenger, a failure shared by all three models.
- **RetinaFace** covered every labeled face in the hallway-exit excerpt and gave the fewest raw-box misses in the entrance. It still left 8 entrance instances completely unmasked and missed both workers throughout the excerpt.
- **YuNet** covered all 12 briefing instances and all 12 instances on the main cabin track, as did the other models. It left both workers entirely exposed and left 11 of 17 entrance instances unmasked. It finished the benchmark with the highest throughput and lowest peak working set.
- All three models had zero geometric false-blur flags. The controls cover only 24 no-target frames, and this metric ignores unnecessary mask area whenever some overlap exists.

## Comparison with Day 8 and recommendation

| Same fixed settings at 40% padding | Day 8 masks below 95% / completely unmasked, out of 86 | Day 9 masks below 95% / completely unmasked, out of 83 | Longest exposure, Day 8 → Day 9 |
| --- | ---: | ---: | ---: |
| YuNet 0.75 | 5 / 4 | 45 / 45 | 0.250 → 1.500 s |
| SCRFD-500MF 0.50 | 8 / 5 | 24 / 18 | 0.250 → 0.625 s |
| RetinaFace MobileNetV1-0.25 0.60 | 7 / 3 | 37 / 37 | 0.500 → 1.500 s |

The Day 8 privacy ranking did not hold. YuNet led on under-coverage and RetinaFace led on completely unmasked instances on Day 8. SCRFD led both measures and longest exposure on Day 9. Raw box misses also favored SCRFD on Day 9, by one instance over RetinaFace. The tests used separate footage and separate denominators. The held-out footage assigns substantial weight to small and edge cases, including 24 instances of the same two workers. These figures do not identify a single cause of the ranking change.

The Windows speed and memory order held across days. On Day 9, SCRFD's mean latency was about 1.95× YuNet's and its full-pipeline throughput was 4.51 versus 7.71 FPS. RetinaFace had the highest mean and p95 and used about 3.37× YuNet's peak working set. The absolute timings differ across days. These are short jobs with different scene and masking workloads, measured in separate sessions. No controlled attribution for the timing shift was measured.

**Advance SCRFD as the strongest privacy candidate for further evaluation.** At its frozen threshold it left 27 fewer instances fully unmasked than YuNet and shortened the longest exposure from 1.500 s to 0.625 s. It still left 18 of 83 instances completely unmasked, has a measurable Windows speed cost, and the exact weights have non-commercial research terms. Retain YuNet as the deployment baseline for Galaxy S24 testing. RetinaFace remains useful as a challenger for edge and exit cases, with a higher measured Windows resource cost and a mobile export to validate. These data are insufficient for final detector selection.

## Limitations and incomplete work

- All three detector experiments completed. A Wikimedia Marine One candidate returned HTTP 429 during source retrieval and was excluded before annotation. No previously evaluated clip was substituted.
- The six source videos cover lighting, pose, distance, multiple faces and entry or exit, but they contribute only 10.25 seconds of sampled footage. Instances from adjacent frames are correlated. Approximate boxes came from one annotator with no second review. The evaluation has no balanced, predefined label buckets for pose or lighting, so the clip-level observations do not isolate either effect.
- At 8 FPS an exposure sample spans 125 ms. Gaps shorter than that can go unobserved. The worker gaps for YuNet and RetinaFace reach both excerpt boundaries and may extend beyond them. Coverage measures mask placement and does not measure recognizability after blurring.
- No original-frame-rate, sustained-duration or Android benchmark was run. Longer, independently annotated videos from the intended workload and phone measurements are needed to assess selection criteria and acceptable risk.

## Android feasibility

| Detector | Runtime and integration | Weight terms |
| --- | --- | --- |
| YuNet | OpenCV Android arm64 with DNN and Java or native `FaceDetectorYN`. Try the exact March 2023 ONNX directly, with no planned conversion. Check input-size behavior, resolved backend and box parity before relying on it. Lowest expected integration effort because the existing code uses the same detector API. [OpenCV Android SDK](https://docs.opencv.org/4.x/d5/df8/tutorial_dev_with_OCV_on_Android.html) · [Java detector](https://docs.opencv.org/4.x/javadoc/org/opencv/objdetect/FaceDetectorYN.html) | MIT for this Zoo model. [Model license](https://github.com/opencv/opencv_zoo/blob/main/models/face_detection_yunet/LICENSE) |
| SCRFD-500MF | Start with ONNX Runtime Android CPU and validate the exact graph on arm64. The ONNX format can be tried directly. A reduced runtime may need an ORT-format conversion and an operator inventory. Moderate integration effort. Port resize and coordinate recovery, normalization, stride-head decoding and NMS. Measure any accelerated provider and its CPU fallbacks on the target SKU. [ONNX Runtime Mobile](https://onnxruntime.ai/docs/tutorials/mobile/) | Publisher-provided pretrained weights are scoped to non-commercial research. Establish rights or obtain a suitable alternative checkpoint before deployment outside those terms. [InsightFace license and model terms](https://github.com/deepinsight/insightface#license) |
| RetinaFace MobileNetV1-0.25 | Recreate the pinned network and export the state dict as an ONNX graph for ONNX Runtime Android or an ExecuTorch program for its Android runtime. Validate operators, shape support and parity against the PyTorch reference, then port BGR preprocessing, anchor decoding and NMS. Highest expected integration effort with these artifacts. [ONNX Runtime Mobile](https://onnxruntime.ai/docs/tutorials/mobile/) · [ExecuTorch on Android](https://docs.pytorch.org/executorch/stable/using-executorch-android.html) | The checkpoint card declares MIT. Py-FEAT identifies separate training-data terms and caveats about upstream weight rights. Verify the rights for the intended distribution before bundling it. [Model card](https://huggingface.co/py-feat/retinaface/blob/main/README.md) · [Py-FEAT licensing guidance](https://py-feat.org/pages/licensing_v1/) |

On the actual Galaxy S24, record the SKU, SoC, Android version and runtime backend. Test box and coverage parity, rotation and source dimensions, sustained decode-to-verified-export FPS, p95 detector and end-to-end latency, peak process PSS or RSS, thermal throttling, energy per processed video minute and installed app/runtime footprint. Include representative original-frame-rate videos and audio-preserving exports. Weight bytes, Windows working set and Android installation size measure different things. No Android numbers were measured.

## Reproduce

Use the [Day 8 research environment and exact artifacts](day8_model_comparison.md#reproduce). Download originals using the source URLs in the manifest and compare SHA-256 before trimming. Prepare each manifest window using FFmpeg 9.1 with that clip's `source_start_seconds` and `duration_seconds` values.

```powershell
ffmpeg -hide_banner -loglevel error -xerror -n -ss $start -i $source -t $duration -map 0:v:0 -an -vf 'fps=8,scale=640:-2,setsar=1' -c:v libx264 -threads:v 1 -crf 16 -pix_fmt yuv420p -video_track_timescale 8000 $preparedClip
```

Run separately from the repository root with `$clips` set to the prepared-clip directory. Each command emits JSON with per-clip failure events, counts and timing runs. Avoid other CPU-intensive tasks while measuring.

```powershell
$research = Join-Path $env:TEMP 'face-blur-day8-research'
$python = Join-Path $research '.venv/Scripts/python.exe'
& $python -m research.day9_heldout yunet --clips $clips --model .venv/smoke-data/face_detection_yunet_2023mar.onnx
& $python -m research.day9_heldout scrfd --clips $clips --model (Join-Path $research 'det_500m.onnx')
& $python -m research.day9_heldout retinaface --clips $clips --model (Join-Path $research 'mobilenet0.25_Final.pth') --retina-source (Join-Path $research 'retinaface-upstream')
```

## Verification

- `python -m unittest discover -s tests -v` passed all 22 tests, including the video I/O and blur regression tests and three new annotation-alignment tests.
- The YuNet still-image smoke test found one face at confidence 0.9323 and zero faces on the blank control.
- Replaying Day 6 through the research runner at 0.80 confidence and 25% padding matched the saved per-clip counts and frame events exactly.
