# Benchmark evidence index

Use the original records for complete settings, counts, timing, memory, exceptions and reproduction steps. The [final report](final_report.md) summarizes what the studies support and contains the full fresh-footage Galaxy S24 comparison. Keep measured project results, published specifications and theoretical estimates separate.

| Platform | Study | Primary evidence |
| --- | --- | --- |
| Windows | YuNet model loading, video I/O and pipeline verification | [Smoke tests, media fixtures and memory checks](experiments.md) |
| Windows | YuNet failures and threshold/padding controls | [44 frames and 86 face instances](day6_yunet_evaluation.md) · [Same-label tuning study](day7_yunet_tuning.md) |
| Windows | Five detector candidates and held-out shortlist evaluation | [Matched candidate comparison](day8_model_comparison.md) · [Independent held-out clips](day9_heldout_evaluation.md) |
| Windows | Detection-only versus tracking | [Synthetic gaps and labeled public footage](day10_face_tracking.md#measured-results) |
| Windows and Galaxy S24 | Coverage versus inference size, confidence and padding | [Same-clip Day 14 trials](day14_detection_optimization.md) |
| Galaxy S24 | Image-based YuNet CPU test | [Detector latency, FPS and sampled PSS](day11_android_feasibility.md) |
| Galaxy S24 | Synthetic silent video | [512 × 512 end-to-end throughput and export verification](day12_android_video_benchmark.md) |
| Galaxy S24 | Real-world YuNet video and separate AAC control | [720p and 1080p, sampled coverage, timing and packet identity](day13_real_world_validation.md) |
| Galaxy S24 | Fresh YuNet/SCRFD comparison | [720p matched clips, coverage, two face-free controls and memory](final_report.md#measured-results) |

## How to compare measurements

- Match data, annotation coverage, detector settings and stage boundaries before comparing results. Keep sample-specific counts and denominators with every result. Image-only FPS, full-pipeline FPS and output playback FPS describe different measurements.
- Keep Windows peak working set, Android sampled proportional set size (PSS), model bytes and application footprint separate. Record hardware, runtime, thread count, input resolution, warm-up and timing scope.
- Record misses, partial or zero mask coverage, false blurs and continuous exposure if the labels support it. Check output dimensions, frame timing, audio and visual quality separately. Preserve source references and settings with the results.
- The hardware report is a historical planning study. Its tensor and compute estimates remain theoretical, while CPU device measurements are now available in the studies above. Sustained throughput, power and verified GPU/NPU execution remain open. [Hardware analysis](preliminary_hardware_requirements.md) · [Evaluation protocol](experiments.md)
