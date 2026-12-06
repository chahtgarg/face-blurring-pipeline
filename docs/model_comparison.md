# Model comparison

## Initial lineup

| Priority | Detector | Question the experiment answers | Initial settings to validate |
| --- | --- | --- | --- |
| 1 | YuNet, OpenCV FaceDetectorYN CPU | Can a small detector cover faces at acceptable latency on the Windows laptop? | Use the March 2023 ONNX artifact with OpenCV 4.x. Validate the input shape and letterbox-to-source coordinate mapping. Try larger inputs on the development set for distant faces. |
| 2 | Haar frontal-face cascade, OpenCV CPU | How much recall and temporal coverage does the neural baseline gain over a classical detector? | Pin the XML, document scale factor, neighbor count and minimum face size. Tune native controls instead of treating stage scores as probabilities. |
| 3 | MediaPipe Face Detector with BlazeFace CPU | How does the mobile-oriented detector trade off distant-face recall, speed and portability? | Try full-range first on Windows and Android. If it fails the compatibility smoke test, document the reason and use short-range in the paired comparison. |

If a Windows MediaPipe dependency conflict remains after trying an isolated environment, use OpenCV DNN Res10 SSD as the third desktop detector and retain BlazeFace for Android. If coverage on difficult footage is inadequate, compare higher-resolution YuNet, overlapping inference tiles or a second detector such as RetinaFace or SCRFD on the development split before committing a change. Record attribution and terms for each exact model artifact.

## Published results

| Source and setting | Reported result | Reading the number |
| --- | --- | --- |
| OpenCV Zoo YuNet, repository evaluation table | WIDER FACE validation AP 0.8844 easy, 0.8656 medium, 0.7503 hard | The same page's introductory summary lists different values. The figures here use its labeled evaluation table. The March 2023 file is listed at about 227 KB by the OpenCV maintainers. [Zoo evaluation](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet), [model size](https://github.com/opencv/opencv/issues/25457) |
| RetinaFace paper | 91.4% AP on WIDER FACE Hard test | Strong published configuration. Lightweight variants require separate evaluation. [Paper](https://arxiv.org/abs/1905.00641) |
| InsightFace SCRFD_500M model zoo | 90.57%, 88.12%, 68.51% Easy/Medium/Hard; 0.57 million parameters | Repository reports VGA evaluation. Parameter count and artifact bytes are different metrics. [Model zoo](https://github.com/deepinsight/insightface/tree/master/detection/scrfd) |
| Google MediaPipe Face Detector, short-range BlazeFace | Average task latency 2.94 ms CPU and 7.41 ms GPU on Pixel 6 | This is detector-task latency. The Galaxy S24 workload will include video decoding, masking and encoding. [MediaPipe task benchmark](https://developers.google.com/edge/mediapipe/solutions/vision/face_detector#task-benchmarks) |
| Viola–Jones paper | 15 FPS in the original real-time setup | Historical detector throughput. The selected OpenCV cascade and input sizes will have their own measurements. [Paper](https://doi.org/10.1109/CVPR.2001.990517) |

Average precision (AP) summarizes a precision–recall curve. A fixed operating threshold is needed to report the missed-face rate on our footage. WIDER FACE is an image benchmark and cannot measure exposure duration, flicker or output masking. Published values with different splits, resizing or augmentation cannot rank our video pipeline. [WIDER FACE paper](https://openaccess.thecvf.com/content_cvpr_2016/html/Yang_WIDER_FACE_A_CVPR_2016_paper.html)

The [evaluation protocol](experiments.md) defines the controlled and tuned comparisons. [Benchmark results](benchmark_results.md) holds the project's measured numbers once runs exist.
