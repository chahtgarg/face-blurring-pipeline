# Benchmark results

The [Day 6 YuNet exposure check](day6_yunet_evaluation.md) contains the limited pre-tracking baseline. Published detector and product results are in [model comparison](model_comparison.md) and [market research](market_research.md).

## Windows laptop

| Detector and backend | Accuracy and masking | Performance and memory | Output quality |
| --- | --- | --- | --- |
| Haar CPU | Pending | Pending | Pending |
| YuNet CPU | Exploratory 44-frame check with 15 detector misses in 86 face instances and 19 under-covered faces | Pending | Visual review of flagged cases in the Day 6 report |
| BlazeFace CPU | Pending | Pending | Pending |
| Verified accelerator if available | Pending | Pending | Pending |

## Windows constrained simulation

| Configuration | Limits verified | Coverage change | FPS, latency and peak memory |
| --- | --- | --- | --- |
| Reduced threads | Pending | Pending | Pending |
| CPU and memory cap | Pending | Pending | Pending |
| Lower inference resolution | Pending | Pending | Pending |

## Galaxy S24 physical device

| Configuration | Latency and FPS | PSS and power | Coverage and output |
| --- | --- | --- | --- |
| CPU baseline | Pending | Pending | Pending |
| GPU delegate if supported | Pending | Pending | Pending |

For each run record manifest ID, clip and scenario counts, model bytes, TP/FP/FN, precision/recall/F1, AP where score semantics allow it, unmasked faces and frames, longest gap, mean and p95 stage latencies, total duration, throughput, measured memory, and manual playback findings. Note output dimensions, timing, codec, audio behavior and file size. Report missing instrumentation as unavailable. Preserve raw aggregates and record the definition and units of every result. See the [protocol](experiments.md).
