# Face detector model-size comparison

YuNet is the project's current Windows CPU baseline. The final detector selection remains open. The comparison uses specific artifacts and **decimal MB**, where 1 MB = 1,000,000 bytes. Values in the MB column are exact conversions of the byte counts.

## YuNet file used by the project

The README and regression tests use `.venv/smoke-data/face_detection_yunet_2023mar.onnx`. The CLI accepts this path through `--model`, and the adapter loads it through OpenCV `FaceDetectorYN`. The local file is exactly **232,589 bytes (0.232589 MB)**. Its SHA-256 matches the raw OpenCV Zoo download. [Project run command](../README.md#blur-faces-in-a-video) · [OpenCV Zoo model entry](https://github.com/opencv/opencv_zoo/blob/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx) · [Raw ONNX download](https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx)

## Exact artifact sizes

| Detector and exact variant | Format and file | Bytes | MB | CPU inference | Android / on-device suitability | Important limitations and source |
| --- | --- | ---: | ---: | --- | --- | --- |
| **OpenCV Haar Cascade** frontal-face default, OpenCV tag `4.13.0` | XML, `haarcascade_frontalface_default.xml` | 930,127 | 0.930127 | Yes, OpenCV `CascadeClassifier`. | Technically suitable with the OpenCV Android SDK and Java API. Useful as a classical baseline. | Frontal-face classifier. Test side profiles and occlusion before relying on its coverage. Its native classifier weights do not have the same meaning as a neural detector confidence score. [Tagged XML](https://github.com/opencv/opencv/blob/4.13.0/data/haarcascades/haarcascade_frontalface_default.xml) · [Raw download](https://raw.githubusercontent.com/opencv/opencv/4.13.0/data/haarcascades/haarcascade_frontalface_default.xml) · [Cascade docs](https://docs.opencv.org/4.x/db/d28/tutorial_cascade_classifier.html) |
| **OpenCV YuNet** March 2023 standard ONNX artifact | ONNX, `face_detection_yunet_2023mar.onnx` | 232,589 | 0.232589 | Yes, verified in this project with OpenCV 4.13 CPU. | Candidate via OpenCV Android's `FaceDetectorYN` Java API. Verify the exact OpenCV build and model on the device. | The March export has a fixed input shape in its ONNX graph. OpenCV documents different behavior for variable sizes across DNN engines. The project's small public evaluation found misses on profiles and downward turns. [Raw download](https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx) · [OpenCV Zoo notes](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) · [Java API](https://docs.opencv.org/4.x/javadoc/org/opencv/objdetect/FaceDetectorYN.html) · [Project exposure check](day6_yunet_evaluation.md) |
| **RetinaFace MobileNetV1-0.25** from the biubug6 PyTorch implementation, checkpoint distributed by Py-FEAT | PyTorch checkpoint, `mobilenet0.25_Final.pth` | 1,786,259 | 1.786259 | Yes, the reference PyTorch implementation offers a CPU mode. | Candidate after export and validation in a mobile runtime. The measured `.pth` requires the network definition and is not directly usable by ONNX Runtime Mobile or LiteRT. | Community implementation checkpoint, distinct from the original authors' MXNet ResNet-50 release. Any exported ONNX or TFLite file gets its own byte count and accuracy check. Confirm terms for the exact weights before redistribution. [Checkpoint and SHA-256](https://huggingface.co/py-feat/retinaface/blob/main/mobilenet0.25_Final.pth) · [Download](https://huggingface.co/py-feat/retinaface/resolve/main/mobilenet0.25_Final.pth) · [Checkpoint provenance](https://huggingface.co/py-feat/retinaface/blob/main/README.md) · [CPU implementation](https://github.com/biubug6/Pytorch_Retinaface/blob/master/detect.py) |
| **RetinaFace-R50**, original InsightFace ResNet-50 release | MXNet checkpoint pair, `R50-0000.params` and `R50-symbol.json` | 118,161,897 total | 118.161897 total | Yes, the upstream MXNet implementation offers a CPU context. | Better suited as a desktop accuracy reference. Android evaluation would require a validated mobile export and a fresh measurement of its size and performance. | The checkpoint pair is needed to reconstruct the model. InsightFace's research terms apply to its pretrained weights. [Original project listing](https://github.com/deepinsight/insightface/tree/master/detection/retinaface) · [Publisher's ZIP](https://drive.google.com/file/d/1_DKgGxQWqlTqe78pw0KavId9BIMNUWfu/view?usp=sharing) · [CPU implementation](https://github.com/deepinsight/insightface/blob/master/detection/retinaface/retinaface.py) |
| **InsightFace SCRFD-500MF** detector from the official `buffalo_sc` pack | ONNX, `det_500m.onnx` | 2,524,817 | 2.524817 | Yes, the upstream adapter supports ONNX Runtime's CPU execution provider. | Candidate via ONNX Runtime Mobile for Android. Requires model-specific preprocessing, box decoding and suppression. Verify compatibility and performance on the device. | InsightFace states non-commercial research terms for its pretrained models. The `500MF` variant name refers to compute, and larger SCRFD variants have different file sizes and accuracy. [Official pack download](https://github.com/deepinsight/insightface/releases/download/model-zoo/buffalo_sc.zip) · [Variant mapping](https://github.com/deepinsight/insightface/blob/master/python-package/docs/model_zoo.md) · [CPU adapter](https://github.com/deepinsight/insightface/blob/master/python-package/insightface/model_zoo/scrfd.py) · [Weight terms](https://github.com/deepinsight/insightface#license) |
| **MediaPipe BlazeFace Short-Range**, 128 × 128, float16 v1 | TFLite, `blaze_face_short_range.tflite` | 229,746 | 0.229746 | Yes, Google publishes a CPU result for the Face Detector task. | Direct Android candidate with MediaPipe Tasks Vision. | Optimized for selfie-like, close-range footage. Google’s published Pixel 6 detector-task timing does not cover our video decode, masking, and encode. [Google-hosted v1 download](https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite) · [Google model docs and benchmark](https://developers.google.com/edge/mediapipe/solutions/vision/face_detector) |
| **MediaPipe BlazeFace Full-Range**, 192 × 192, float16, regular variant | TFLite, `blaze_face_full_range.tflite` | 1,083,786 | 1.083786 | Yes, through the MediaPipe Tasks CPU path. This project has yet to measure this variant. | Android candidate with MediaPipe Tasks Vision. Its rear-camera use case is relevant to wider scenes. | Separate model from short-range and full-range sparse. Validate small and occluded faces on the actual footage. [Google-linked model download](https://huggingface.co/litert-community/MediaPipe-FaceDetector-BlazeFace-Full-Range/resolve/main/blaze_face_full_range.tflite) · [Google-hosted matching file](https://storage.googleapis.com/mediapipe-assets/face_detection_full_range.tflite) · [Google model docs](https://developers.google.com/edge/mediapipe/solutions/vision/face_detector) |

Java bindings and mobile runtime support establish a deployment route. None of these exact artifacts has been evaluated by this project on the Galaxy S24. [OpenCV Android SDK](https://docs.opencv.org/4.x/d5/df8/tutorial_dev_with_OCV_on_Android.html) · [ONNX Runtime Mobile](https://onnxruntime.ai/docs/tutorials/mobile/) · [MediaPipe Android integration](https://developers.google.com/edge/mediapipe/solutions/vision/face_detector/android)

### Verification

Lengths were measured from the downloaded files or the uncompressed model member in the publisher's ZIP. RetinaFace's byte count was independently checked against Py-FEAT's file metadata. BlazeFace downloads from Google-hosted storage and the model links in the MediaPipe docs matched byte for byte by SHA-256. Public artifacts were handled in temporary storage. No weights were added to the project.

| Measured artifact | SHA-256 |
| --- | --- |
| Haar frontal-face default XML | `0f7d4527844eb514d4a4948e822da90fbb16a34a0bbbbc6adc6498747a5aafb0` |
| YuNet March 2023 ONNX | `8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4` |
| RetinaFace MobileNetV1-0.25 checkpoint | `5f88f7957d9eaef82b49b9e0202bc56e97292e2aede2999209accd34442cc4df` |
| RetinaFace-R50 `R50-0000.params` | `20818d53adcefea4d3c4f31ba555910b9d052836588607af50af28cb414cb31e` |
| RetinaFace-R50 `R50-symbol.json` | `1da1d119fa67d36981c8c1eaa07ee093ac93bc94e933de38e5369172f42ee4a8` |
| SCRFD-500MF ONNX | `5e4447f50245bbd7966bd6c0fa52938c61474a04ec7def48753668a9d8b4ea3a` |
| BlazeFace Short-Range TFLite | `b4578f35940bf5a1a655214a1cce5cab13eba73c1297cd78e1a04c2380b0152f` |
| BlazeFace Full-Range TFLite | `3698b18f063835bc609069ef052228fbe86d9c9a6dc8dcb7c7c2d69aed2b181b` |

The official SCRFD distribution `buffalo_sc.zip` is **14,969,382 bytes (14.969382 MB)** and includes separate face-recognition weights. Only its **2,524,817-byte** detector member is counted in the comparison. The PyTorch checkpoint size is for the checkpoint file itself. [InsightFace release pack](https://github.com/deepinsight/insightface/releases/download/model-zoo/buffalo_sc.zip) · [Py-FEAT file metadata](https://huggingface.co/api/models/py-feat/retinaface/tree/main)

The original `retinaface-R50.zip` download is **109,631,292 bytes (109.631292 MB)**. Inside it, the weights are **118,010,124 bytes (118.010124 MB)** and the network graph is **151,773 bytes (0.151773 MB)**, for a combined **118,161,897 bytes (118.161897 MB)** uncompressed. [Original RetinaFace-R50 ZIP](https://drive.google.com/file/d/1_DKgGxQWqlTqe78pw0KavId9BIMNUWfu/view?usp=sharing)

## What these numbers measure

| Quantity | What to measure |
| --- | --- |
| **Model file size** | Exact bytes on disk for the selected detector artifact. XML, ONNX, TFLite, and PyTorch store different structures and metadata. |
| **Runtime RAM** | Peak process memory during inference and during the complete video job. Tensor buffers, decoded frames, and decoder and encoder state can dominate memory. |
| **Application and library size** | Release application download and installed footprint, including the inference runtime and native libraries for the Android ABI. Measure bundle and installed sizes separately. |
| **Inference speed** | Detector latency and full-pipeline throughput on the same device, resolution, and runtime. Include decoding and encoding when evaluating the user workflow. |
| **Power consumption** | Device energy or power while processing a fixed workload, with the runtime, thermal state and charging conditions recorded. |

File length was measured here. RAM, application size, speed and power figures for these variants need separate tests.

## Benchmark shortlist

- **Keep YuNet as the Windows baseline** and **Haar as the classical control**. Use the same labeled clips to measure how each handles small, off-axis and partly hidden faces.
- **Benchmark BlazeFace Full-Range on Android** for general scenes. Include Short-Range if close faces matter. Test both on the Galaxy S24 and record missed faces, latency, memory and energy where measurable.
- **Test SCRFD-500MF as an ONNX challenger** and **RetinaFace MobileNetV1-0.25 as a second challenger** if the integration cost is justified. The priority is to see whether either reduces the profile and downward-turn gaps observed with YuNet. The original RetinaFace-R50 can serve as a desktop accuracy reference if the project needs to quantify the trade-off against a larger backbone.

Select the final detector using missed faces, longest exposure, false blurs, measured device costs and deployment terms. Model bytes inform the storage decision. [Current YuNet failure baseline](day6_yunet_evaluation.md)
