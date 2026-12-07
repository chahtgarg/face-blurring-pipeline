# Day 10 experimental face tracking

## Approach selection

The detector runs on every decoded frame and the experimental tracker may add masks during short gaps. The candidate is a conservative SORT-style tracker. Motion estimation makes it a better fit to test on moving faces than holding the last box fixed. Its state is small and it needs neither a second model nor an appearance database. Day 10 compares it with detection-only. The ranking among tracking algorithms remains an open question.

| Approach | Principle and trade-off | CPU and Android |
| --- | --- | --- |
| IoU-based | Associate current detections with previous boxes by their overlap. A hold can reuse the last box on a miss but lacks motion evidence and can drift off the target as the face moves. Closely spaced or rapidly moving faces may switch or lose tracks. [Bochinski et al., IoU Tracker](https://zenodo.org/records/1078521/files/1517Bochinski2017%283%29.pdf) | Small box comparisons and bookkeeping. Straightforward Kotlin or C++ port without an additional model. |
| SORT | Predict box state with a Kalman filter, then match detections to predictions through IoU and global Hungarian assignment in the original algorithm. It handles short regular motion. Turns, long occlusions and crossings can break the velocity or association assumptions. [Bewley et al., SORT](https://arxiv.org/abs/1602.00763) | Small filters and position comparisons suit CPU prototyping. OpenCV exposes Kalman filtering through its native and Java APIs. Our greedy variant avoids an assignment library. [OpenCV Java API](https://docs.opencv.org/4.x/javadoc/org/opencv/video/KalmanFilter.html) |
| Deep SORT | Adds a learned appearance descriptor and associates tracks using appearance as well as motion. It can reduce identity switches in crowded or occluded scenes. Transferring person re-identification results to face crops requires validation. An appearance model adds inference, weight and runtime requirements, and its embeddings create additional sensitive data to handle. [Wojke et al., Deep SORT](https://arxiv.org/abs/1703.07402) | CPU inference is possible with a compatible embedding model and runtime. Android would need a model export or supported graph, per-face compute budgeting and a retention policy for embeddings. |
| Optical flow | Sparse pyramidal Lucas–Kanade tracks selected feature points between frames and can estimate a face box shift when the detector misses. Points can drift onto the background, disappear under occlusion or be unreliable on tiny faces. A practical implementation needs checks on point count, error and motion fit, and resets on cuts. [OpenCV optical flow](https://docs.opencv.org/4.x/dc/d6b/group__video__track.html) | Sparse flow can run on CPU and OpenCV Android exposes it. Cost depends on resolution, feature count, pyramid levels and iterations. It needs previous image data. Dense flow generally does more pixel work. [OpenCV Android](https://docs.opencv.org/4.x/d5/df8/tutorial_dev_with_OCV_on_Android.html) |

## Implementation and safeguards

The [tracker](../research/day10_tracker.py) and [experiment runner](../research/day10_experiment.py) live under `research/`. The runner uses the existing streaming reader and verified writer. It runs detection on the source frame, updates the tracker using the presentation timestamp (PTS), applies the existing Gaussian blur to the emitted regions, and writes the frame using its original timing. A detector or processing exception aborts that export. The test runner disables audio for its silent inputs.

- **Kalman prediction.** Each track has center `(cx, cy)`, size `(w, h)` and center velocity `(vx, vy)` in pixels and pixels per second. Prediction advances the center by velocity times the actual PTS interval, keeps the size estimate constant and increases uncertainty. A matched detection measures center and size. The filter balances that measurement with its prior estimate and corrects the velocity through covariance with position. A measured box is always used directly for masking when available.
- **IoU association.** Intersection over union is the area two boxes share divided by the combined area they cover. Candidate pairs must meet the minimum IoU. The experiment uses descending-IoU, one-to-one greedy matching with deterministic ties. A track or detection with a near tie among eligible candidates is excluded from matching. This can split an ID rather than carrying a potentially wrong prediction forward. Each new track receives a unique integer within the clip.
- **Prediction eligibility.** Predictions require recent reliable evidence and live within both a missed-frame cap and an elapsed-PTS cap. Each predicted box must remain strictly inside the image, overlap its last measured box, and pass a Kalman edge-uncertainty limit relative to face size. Competing hypotheses are dropped. A weak measured box is still masked and it revokes prediction confirmation for that track.
- **Reset and audit.** The runner uses one new tracker per clip. A gap greater than the elapsed cap or a hard-cut heuristic clears active tracks. The cut heuristic compares 32 × 18 BGR thumbnails from consecutive frames, with a mean absolute channel difference of at least 35 on the 0–255 scale. It can miss cuts with similar colors or reset on abrupt illumination and camera motion. JSON records PTS, time base, cut flag, each region's track ID, detected or predicted origin and missed-frame age. A predicted region inherits the last detector score for the existing box interface. It has no current detector confidence, and the audit records it as predicted. A mask attempt does not establish face protection.

| Experimental parameter | Value used |
| --- | --- |
| Max missed frames | 2, configurable with `--max-missed` |
| Max age since last reliable location | 0.250 s at the frame's PTS, with a reset on a longer interval between decoded frames |
| Confirmation | 2 reliable consecutive detections to start prediction. A weak match revokes confirmation |
| Reliable detector score | 0.80 YuNet, 0.55 SCRFD, 0.80 synthetic. Public detection thresholds remained 0.75 and 0.50 |
| Association and last-box IoU | 0.25 |
| Ambiguity margin | 0.05 IoU between the top two eligible pairs for a track or detection |
| Predicted edge uncertainty | Maximum edge standard deviation at most 30% of the shorter estimated box side |
| Gaussian mask padding | 40% on each side in both modes |

A 0.250-second cap permits predictions on two absent frames at 8 FPS when all other gates allow them. At 30 FPS the same missed-frame cap permits only two absent frames, about 67 ms of masks. A track can receive a new ID after the PTS horizon expires even if the detector reacquires the same person.

## Controlled measurement

- **Synthetic.** Three encoded 256 × 144, 8 FPS clips contain 23 frames and 32 labeled face instances. Drawn faces move, enter at the frame edge, appear together, vanish, and cross. The fixture provides the scripted detector boxes and drops configured detections, including a face with no detection history. A distinct cut to an empty bright image checks reset behavior. Synthetic timings include the box replay and media processing.
- **Labeled public footage.** Ran frozen YuNet March 2023 and SCRFD-500MF settings on the same seven [Day 9 excerpts and annotations](day9_heldout_evaluation.md#public-footage-and-annotations), 82 frames and 83 face instances at 640 × 360 and 8 FPS per arm. No tracking parameter sweep was performed on these clips. This is a reuse of the public labels to measure the paired tracking change. The two detectors use their Day 9 preprocessing. Synthetic and public counts stay separate.
- **Scoring.** The [Day 6 scorer](day6_yunet_evaluation.md#measurement) takes the regions actually supplied to the blur implementation in the first run. Under-coverage means the union of clipped padded masks covers under 95% of a labeled box. Completely unmasked means zero coverage. The longest continuous exposure sums consecutive under-covered frame durations on the same labeled track within a clip. A false blur is a padded region with zero overlap with all labels. The scorer's auxiliary IoU misses include predicted regions as boxes when tracking is active. Use the detected/predicted audit for detector-only attribution.
- **Timing.** Windows 11 x64 build 26300, Intel Core i5-12500H with 16 logical processors and about 15.69 GiB OS-visible RAM. Research environment used Python 3.13.1, OpenCV 4.13.0, NumPy 2.4.5, PyAV 19.0.2 and ONNX Runtime 1.32.0. OpenCV and ONNX Runtime used the existing single-thread settings. The real detector ran four warm-ups per process before three measured decode-to-verified-export passes. Each row represents a fresh process and 69 synthetic or 246 public frame latencies. Mean and p95 cover detection (including adapter preprocessing and postprocessing), scene check and tracking when active, and mask-region construction. Pixel blur and encoding are part of full-pipeline FPS. Peak RAM is the process lifetime peak working set taken after the timed exports, including initialization, video buffers and the first-pass box audit. It is distinct from tracker state memory.

## Measured results

| Dataset and configuration | Completely unmasked | Under-covered | Longest exposure (s) | False-blur regions | Predicted regions | Pipeline FPS | Mean latency (ms) | p95 latency (ms) | Peak RAM (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Synthetic, detection-only | 9 | 9 | 0.500 | 0 | 0 | 98.14 | 0.014 | 0.023 | 61.40 |
| Synthetic, tracking | 5 | 5 | 0.500 | 2 | 6 | 86.70 | 0.850 | 1.050 | 61.51 |
| Public, YuNet detection-only | 45 | 45 | 1.500 | 0 | 0 | 10.63 | 53.99 | 69.53 | 92.50 |
| Public, YuNet tracking | 43 | 45 | 1.500 | 0 | 2 | 10.19 | 53.83 | 67.49 | 93.14 |
| Public, SCRFD detection-only | 18 | 24 | 0.625 | 0 | 0 | 6.64 | 102.44 | 129.56 | 142.90 |
| Public, SCRFD tracking | 18 | 23 | 0.625 | 0 | 1 | 6.19 | 108.50 | 129.39 | 144.55 |

All six arms completed. Actual detected boxes and scores were identical frame by frame within each pair. The public detection-only arms matched the saved Day 9 per-clip scores and events exactly.

- **Synthetic motion.** Four missed instances became fully covered, two across each short moving-face gap. The tracker did not mask the third consecutive miss. A face that was never detected kept the overall longest exposure at 0.500 s. Two additional masks on the departed face's predicted path were false blurs. At the hard cut the tracker cleared confirmed state. In the crossing clip it masked the ambiguous detection with a new ID and emitted no motion-only region.
- **YuNet on public clips.** Both predictions were in the hallway exit. They raised coverage from 0% to 91.73% and 78.57% on two frames. Both remained under the 95% threshold. The longest gap remained 1.500 s because both distant workers stayed fully unmasked for the whole excerpt.
- **SCRFD on public clips.** Its one prediction was also in the hallway exit, raising an under-covered face box to 100% coverage. The longest gap stayed at 0.625 s, during the cropped cabin passenger sequence. The under-covered count moved from 24 to 23 while fully unmasked instances remained at 18.
- **Measured cost.** Throughput fell in every pair. On public footage, YuNet changed from 10.63 to 10.19 FPS and SCRFD from 6.64 to 6.19 FPS. YuNet's measured mean and both public p95 values were slightly lower with tracking despite the extra work. The independently timed, short jobs vary with the host and mask workload. They do not establish that tracking speeds up inference or isolate tracker-only overhead. Execution order was detection-only then tracking for synthetic and YuNet, tracking then detection-only for SCRFD.

## Privacy limitations and Android

Keep this tracker experimental. It helped synthetic short gaps and some public hallway exit frames, while worst-case exposure stayed the same in all three pairs. A face needs reliable history before the tracker can predict anything. Fast motion, strong scale changes, abrupt disappearance, overlapping targets and inaccurate last measurements can move the prediction off the face or over the wrong region. The gates intentionally reject some plausible masks. The synthetic disappearance shows why even a confirmed short prediction can cause a false blur. The geometric measure also cannot verify how recognizable a blurred face is.

The public footage covers only 10.25 seconds at 8 FPS, where each sample lasts 125 ms. Its zero false-blur count does not bound the risk on longer or faster footage. The comparison establishes the effect of this motion-and-gating configuration against detection-only. A fixed-box hold at identical gates and sparse optical flow with feature-quality checks would help isolate the value of the motion model on original-rate footage.

For Android, port the geometry and filter logic through the OpenCV Java or native API and retain source PTS after rotation and scaling. The tracker has one small Kalman state per active track, a temporary track-by-detection IoU grid and one previous 32 × 18 thumbnail in the experiment runner. Greedy association sorts eligible pairs and can cost more as the scene gets crowded. There are no additional model weights. On the Galaxy S24, verify coverage parity, runtime and memory with realistic face counts, timestamp gaps and scene cuts, and measure sustained full-pipeline FPS, tail latency, power and thermal behavior. No Android measurements were made. [OpenCV Kalman API](https://docs.opencv.org/4.x/javadoc/org/opencv/video/KalmanFilter.html) · [OpenCV Android SDK](https://docs.opencv.org/4.x/d5/df8/tutorial_dev_with_OCV_on_Android.html)

## Reproduce

From the repository root use the [existing Day 8 research environment](day8_model_comparison.md#reproduce) and the hash-checked [Day 9 prepared clips](day9_heldout_evaluation.md#reproduce). The synthetic command generates its own media. Run each arm separately and save stdout outside the repository for the coverage events and per-frame region audit.

```powershell
$research = Join-Path $env:TEMP 'face-blur-day8-research'
$python = Join-Path $research '.venv/Scripts/python.exe'
$clips = Join-Path $env:TEMP 'face-blur-day9-heldout/normalized'
foreach ($mode in @('baseline','tracking')) {
    & $python -m research.day10_experiment synthetic $mode
    & $python -m research.day10_experiment yunet $mode --clips $clips --model .venv/smoke-data/face_detection_yunet_2023mar.onnx
    & $python -m research.day10_experiment scrfd $mode --clips $clips --model (Join-Path $research 'det_500m.onnx')
}
```

## Verification

- `python -m unittest discover -s tests -v` passed all 30 tests, including eight new tracking tests and the existing video I/O and blurring regressions.
- The YuNet still-image smoke test detected one face at confidence 0.9323 and zero faces on the blank control.
- All six table rows were checked against the measured JSON. Outputs from the detector itself matched between each detection-only and tracking pair.
