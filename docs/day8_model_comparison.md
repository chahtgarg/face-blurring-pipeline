# Day 8 face detector comparison

This is a Windows CPU comparison before detector selection. The [Day 6 baseline](day6_yunet_evaluation.md), [Day 7 tuning](day7_yunet_tuning.md), labels and production settings were preserved. No tracking was used.

## Research methodology and variants

Selected one deployable or readily testable checkpoint per family. Checked primary implementations, model cards and license terms, then downloaded the exact artifacts into a temporary local directory. SHA-256 checks matched the [previously verified model-size inventory](model_size_comparison.md). Only the SCRFD face detector was extracted from its model pack. Decimal MB uses 1 MB = 1,000,000 bytes.

| Candidate | Architecture and exact artifact | Bytes | CPU runtime | License and weight constraints | Android route and limitations |
| --- | --- | ---: | --- | --- | --- |
| YuNet March 2023 | Tiny anchor-free CNN with boxes and landmarks, `face_detection_yunet_2023mar.onnx`. [OpenCV Zoo weights and notes](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) · [Paper](https://link.springer.com/article/10.1007/s11633-023-1423-y) | 232,589 | OpenCV DNN CPU `FaceDetectorYN`. | OpenCV Zoo publishes this artifact with an [MIT license](https://github.com/opencv/opencv_zoo/blob/main/models/face_detection_yunet/LICENSE). | [OpenCV Java FaceDetectorYN](https://docs.opencv.org/4.x/javadoc/org/opencv/objdetect/FaceDetectorYN.html) is an integration route. Verify the detector backend and input shapes on-device. The March export and newer dynamic export are distinct artifacts. |
| Haar frontal-face default, OpenCV 4.13.0 | Stump-based 24 × 24 boosted cascade over Haar features, `haarcascade_frontalface_default.xml`. [Exact tagged classifier](https://github.com/opencv/opencv/blob/4.13.0/data/haarcascades/haarcascade_frontalface_default.xml) · [Cascade tutorial](https://docs.opencv.org/4.x/db/d28/tutorial_cascade_classifier.html) | 930,127 | OpenCV CPU `CascadeClassifier`. | Intel redistribution notice in the [XML header](https://raw.githubusercontent.com/opencv/opencv/4.13.0/data/haarcascades/haarcascade_frontalface_default.xml), including notice retention and non-endorsement terms. | [OpenCV Android SDK](https://docs.opencv.org/4.x/d5/df8/tutorial_dev_with_OCV_on_Android.html) and Java cascade API. Classical control with a frontal-pose bias and no neural confidence probability. |
| RetinaFace MobileNetV1-0.25 | MobileNetV1 backbone, FPN and SSH context blocks, with anchor-based face boxes and landmarks. Py-FEAT's `mobilenet0.25_Final.pth` from the biubug6 implementation. [Exact checkpoint](https://huggingface.co/py-feat/retinaface/blob/main/mobilenet0.25_Final.pth) · [Reference architecture](https://github.com/biubug6/Pytorch_Retinaface/blob/b984b4b775b2c4dced95c1eadd195a5c7d32a60b/models/retinaface.py) | 1,786,259 | PyTorch and torchvision CPU. The pinned upstream network source was loaded from the temporary workspace. | The [model card](https://huggingface.co/py-feat/retinaface/blob/main/README.md) declares MIT. Py-FEAT flags separate WIDER FACE data terms and says code licensing alone does not settle weight rights. [Py-FEAT licensing notes](https://py-feat.org/pages/licensing_v1/) | Requires an export or a compatible mobile runtime plus model-specific preprocessing and postprocessing. The measured PyTorch checkpoint is distinct from a tested Android asset. Multi-scale face features make it an accuracy challenger. |
| InsightFace SCRFD-500MF | Compact single-stage detector using sample and computation redistribution. Uses the stride-8/16/32 heads in `det_500m.onnx` from `buffalo_sc.zip`. [Official download](https://github.com/deepinsight/insightface/releases/download/model-zoo/buffalo_sc.zip) · [Model zoo](https://github.com/deepinsight/insightface/blob/master/python-package/docs/model_zoo.md) · [Paper](https://arxiv.org/abs/2105.04714) | 2,524,817 | ONNX Runtime CPU provider and an experimental NumPy/OpenCV decoder based on [upstream SCRFD](https://github.com/deepinsight/insightface/blob/master/python-package/insightface/model_zoo/scrfd.py). | InsightFace code is MIT. Publisher-provided pretrained weights are for [non-commercial research](https://github.com/deepinsight/insightface#license). | [ONNX Runtime Mobile](https://onnxruntime.ai/docs/tutorials/mobile/) provides an Android CPU path. Verify graph execution and port/verify the distance-to-box decoder and NMS. The 500MF variant has its own recall and speed trade-off. |
| MediaPipe BlazeFace Short-Range v1 | Lightweight SSD-style detector, 128 × 128 FP16 TFLite, `blaze_face_short_range.tflite`. [Exact Google download](https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite) · [Model and task documentation](https://developers.google.com/edge/mediapipe/solutions/vision/face_detector) | 229,746 | MediaPipe Tasks CPU, IMAGE mode, XNNPACK delegate logged by the runtime. | Apache 2.0 per the [publisher-linked model card](https://huggingface.co/litert-community/MediaPipe-FaceDetector-BlazeFace-Short-Range). | [MediaPipe Tasks Vision Android](https://developers.google.com/edge/mediapipe/solutions/vision/face_detector/android) has a Face Detector path. Short-range is optimized for close, selfie-like faces. Validate the phone workload including video decoding, blur and encoding. |
| MediaPipe BlazeFace Full-Range, regular | 192 × 192 FP16 TFLite, `blaze_face_full_range.tflite`, with a CenterNet-like anchor-free design. [Google model notes](https://developers.google.com/edge/mediapipe/solutions/vision/face_detector) · [Exact matching Google-hosted file](https://storage.googleapis.com/mediapipe-assets/face_detection_full_range.tflite) | 1,083,786 | Inference failed in the tested MediaPipe Tasks graph. See below. | Apache 2.0 per the [publisher-linked model card](https://huggingface.co/litert-community/MediaPipe-FaceDetector-BlazeFace-Full-Range). | Intended for wider scenes. This Windows result leaves the exact model/API/Android runtime combination unresolved. |

## Experimental setup

- Used the exact same 44 decoded frames and 86 labeled instances across four 640 × 360, 8 fps, silent MP4 clips. The worker verifies the prepared excerpt and annotation hashes before inference. The original [Day 6 scoring](day6_yunet_evaluation.md#measurement) compares raw boxes using one-to-one IoU ≥ 0.50, scores coverage from the union of clipped padded rectangles at 95%, and reports PTS-based longest continuous exposure. False-blur regions are zero-overlap flags under the label rule. They can include non-target partial heads as well as background objects.
- Compared model-specific reference thresholds at common 25% per-side padding. Also varied padding to a common 40% with reference thresholds fixed. The earlier YuNet 0.75/40% result was repeated as an additional tuned reference. Numerical scores across model families are not calibrated to the same meaning. The same footage was already used for Day 7 tuning and provides no held-out validation.
- **YuNet** ran at 640 × 360 with original BGR input and internal NMS 0.30. **Haar** used the same dimensions, equalized grayscale, scale factor 1.1, minimum box 24 × 24, and 3 neighbors. The cascade level weight is transformed monotonically for matching order. **RetinaFace** used 640 × 360 BGR minus (104, 117, 123), upstream priors and confidence 0.60, the example's display cutoff. **SCRFD** used a 640 × 640 top-left padded canvas, RGB and normalization (pixel − 127.5) / 128, and confidence 0.50. Both experimental decoders used OpenCV NMS at 0.40. **BlazeFace** used MediaPipe's internal input transformation and suppression at 0.30 with confidence 0.50, operating on the original RGB frame in IMAGE mode. The native detector resolutions and suppression policies reflect their real integrations and may affect the comparison.
- Host was Windows 11 x64 build 26300, Intel Core i5-12500H, 16 logical processors and 16,849,944,576 bytes of OS-visible RAM. The models ran on CPU. OpenCV and ONNX Runtime were configured for one worker/intra-op thread, with Torch set to one intra-op/inter-op thread. MediaPipe's public Face Detector configuration did not offer an equivalent XNNPACK thread cap.
- Each timed setting ran in a fresh process after four warm-up detections. Detector mean and p95 latency include adapter preprocessing, inference and postprocessing over 132 frames. Full-job FPS is the completed frame count divided by total wall time for three passes through each four-clip set, including decode, detection, Gaussian masking, H.264 encoding and output verification. Audio is absent in these excerpts. Peak RAM is the Windows lifetime process peak working set, including imports and video I/O. It does not represent standalone model RAM or Android app size.

Preprocessing and cutoff references are the [RetinaFace demo](https://github.com/biubug6/Pytorch_Retinaface/blob/b984b4b775b2c4dced95c1eadd195a5c7d32a60b/detect.py), [SCRFD adapter](https://github.com/deepinsight/insightface/blob/master/python-package/insightface/model_zoo/scrfd.py) and [MediaPipe task options](https://developers.google.com/edge/mediapipe/solutions/vision/face_detector). Default YuNet and Haar settings follow the existing project baseline and the classical-control protocol above.

## Measured results

Each completed setting processed all 44 frames and 86 labeled face instances. Both the original Day 6 baseline and the tuned Day 7 run exactly matched their saved per-clip scoring and event JSON. The timed rows below were recorded after dependency setup finished. An em dash means there was no valid measurement.

| Detector | Confidence / neighbors | Padding | Misses | Under-covered | Completely unmasked | False blurs | Longest exposure (s) | Mean detector (ms) | p95 detector (ms) | Full-job FPS | Peak working set (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| YuNet, Day 6 reference | 0.80 | 25% | 15 | 19 | 9 | 2 | 1.000 | 28.99 | 41.16 | 10.38 | 93.77 |
| Haar | 3 neighbors | 25% | 69 | 69 | 68 | 11 | 1.500 | 100.72 | 164.20 | 7.44 | 105.51 |
| RetinaFace MobileNetV1-0.25 | 0.60 | 25% | 12 | 15 | 3 | 10 | 1.250 | 61.76 | 82.83 | 6.79 | 324.91 |
| SCRFD-500MF | 0.50 | 25% | 14 | 19 | 5 | 11 | 1.375 | 51.19 | 66.55 | 7.88 | 143.50 |
| BlazeFace Short-Range | 0.50 | 25% | 44 | 41 | 41 | 0 | 1.375 | 4.73 | 6.49 | 17.17 | 128.41 |
| YuNet | 0.80 | 40% | 15 | 9 | 9 | 2 | 0.375 | 26.07 | 36.00 | 8.75 | 93.29 |
| Haar | 3 neighbors | 40% | 69 | 69 | 66 | 10 | 1.500 | 112.60 | 178.05 | 6.37 | 105.68 |
| RetinaFace MobileNetV1-0.25 | 0.60 | 40% | 12 | 7 | 3 | 10 | 0.500 | 77.39 | 146.19 | 4.67 | 324.00 |
| SCRFD-500MF | 0.50 | 40% | 14 | 8 | 5 | 11 | 0.250 | 52.48 | 67.57 | 6.12 | 143.50 |
| BlazeFace Short-Range | 0.50 | 40% | 44 | 41 | 41 | 0 | 1.375 | 4.61 | 6.39 | 12.74 | 128.62 |
| YuNet, Day 7 tuned | 0.75 | 40% | 12 | 5 | 4 | 6 | 0.250 | 26.47 | 36.60 | 8.20 | 94.05 |
| BlazeFace Full-Range | 0.50 | 25% | — | — | — | — | — | — | — | — | — |

Short-Range had the fastest detector latency, but at 40% padding its full-job throughput dropped from 17.17 to 12.74 FPS with the same coverage counts. Full-job timings depend on masking work as well as the inference runtime. Differences across these brief runs are observations on one host.

## Individual observations and shortlist

- **YuNet is the strongest overall candidate to carry forward on this sample.** Its Day 7 setting (0.75 confidence, 40% padding) had the fewest under-covered instances (5) and tied for the shortest gap (0.250 s). It produced 6 false-blur flags versus 10 for RetinaFace and 11 for SCRFD. At the original 0.80 confidence with 40% padding it still had 9 completely unmasked instances. The stronger result depends on tuning on these very clips.
- **SCRFD-500MF is the strongest alternate if the longest gap is the priority.** At shared 40% padding and reference thresholds it had the shortest gap of the reference runs (0.250 s) and 5 entirely unmasked instances versus 9 for YuNet at 0.80. It produced 11 false-blur flags, all in the hatch clip. Its weight terms may rule out the exact checkpoint for commercial deployment.
- **RetinaFace MobileNetV1-0.25 is the accuracy challenger for completely missed regions.** Its 3 completely unmasked instances were the lowest observed. At 40% padding it had 7 under-covered instances and a longest gap of 0.500 s. On the hatch clip only one face-frame was under-covered and the longest gap was 0.125 s. The tested PyTorch route carried the largest process working set and needs a validated mobile export for an Android comparison.
- **BlazeFace Short-Range is a candidate for close-up use.** It detected all 24 tilted-face instances in the pose clip at the matching criterion. It missed 14 of 25 hatch face instances and 30 of 37 archival face instances. Wider padding did not change those misses or its 41 completely unmasked instances. It produced zero false regions and was the fastest measured detector. This short-range model left too much exposure in the general-scene sample.
- **Haar is the classical control.** It missed all 24 tilted faces and flagged regions in all 8 no-face control frames. Raising padding removed one zero-overlap flag by increasing overlap with a labeled face. That count change alone does not show a classification improvement.

Carry YuNet, SCRFD and RetinaFace forward to a held-out, original-frame-rate set. Include BlazeFace Short-Range for close-up phone tests and evaluate an exact Full-Range graph/runtime combination separately. The shortlist leaves production selection open. The sample is deliberately small, takes just 5.5 seconds, has approximate labels from one annotator, and contains scene-specific, correlated frames. Coverage measures mask placement. Visual privacy, throughput on longer files, Android energy and acceptable false-blur rates still need separate evidence.

## Failed and incomplete runs

The Full-Range model could be opened by MediaPipe Tasks 0.10.32, but its first inference failed in `TensorsToDetectionsCalculator` with `raw_box_tensor->shape().dims[1] == num_boxes_ (2304 vs. 896)`. The Short-Range model succeeded in the same task API. Full-Range results are unmeasured. A separate graph or runtime would need validation before that variant could be compared.

No Android device runs were performed. Desktop performance, artifact bytes and runtime compatibility do not establish Android speed, energy use or installed footprint.

## Reproduce

Prepare the four exact excerpts using the [Day 6 instructions](day6_yunet_evaluation.md#reproduce-the-measurement). Place the verified model files in a temporary directory. Obtain the RetinaFace network source at commit `b984b4b775b2c4dced95c1eadd195a5c7d32a60b` from [biubug6/Pytorch_Retinaface](https://github.com/biubug6/Pytorch_Retinaface/tree/b984b4b775b2c4dced95c1eadd195a5c7d32a60b) and point `--retina-source` to that checkout. Prior code and model architecture come from that checkout. The model uses a fresh CPU instance and loads only the state dict with `weights_only=True`.

The research environment used Python 3.13.1, NumPy 2.4.5, PyAV 19.0.2, `opencv-contrib-python` 4.13.0.92, ONNX Runtime 1.32.0, MediaPipe 0.10.32, and the CPU wheels for PyTorch 2.9.1 and torchvision 0.24.1. MediaPipe pulled in a second OpenCV wheel during initial setup. Both conflicting wheels were removed from the temporary environment and replaced with the single pinned contrib wheel before recording the results. The workspace environment was left intact.

Run the following from the workspace root. Change the threshold and padding to the values in the results table. For the other models, supply their artifact filename, use `yunet`, `haar`, `scrfd` or `blazeface` as the detector name, and omit `--retina-source`. Haar's threshold is the minimum neighbor count. Omit `--quality-only` for all three timed processing passes.

```powershell
$research = Join-Path $env:TEMP 'face-blur-day8-research'
$python = Join-Path $research '.venv/Scripts/python.exe'
$clips = Join-Path $env:TEMP 'face-blur-day6-jc/normalized'
py -3.13 -m venv (Join-Path $research '.venv')
& $python -m pip install --only-binary=:all: opencv-contrib-python==4.13.0.92 numpy==2.4.5 av==19.0.2 onnxruntime==1.32.0 mediapipe==0.10.32
& $python -m pip install --only-binary=:all: --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple torch==2.9.1+cpu torchvision==0.24.1+cpu
& $python -m research.day8_compare retinaface --clips $clips --model (Join-Path $research 'mobilenet0.25_Final.pth') --retina-source (Join-Path $research 'retinaface-upstream') --threshold 0.60 --padding 0.25
```

The runner emits per-clip failure events, frame counts, timings, the measured file size and SHA-256. Keep detector packages and inputs outside the production environment to repeat this comparison without changing production.

## Verification

- The workspace environment passed all 19 tests from `python -m unittest discover -s tests -v`. The 15 existing tests exercised video I/O and face blurring. The four new tests checked NMS and clipped boxes, SCRFD distances, RetinaFace prior decoding and aggregation.
- The same four research tests passed in the isolated comparison environment. Its `pip check` reported no broken requirements.
- The YuNet still-image regression detected one face at 0.9323 and returned zero detections on the blank control.
