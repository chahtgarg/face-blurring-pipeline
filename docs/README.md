# Project handover

Use this guide to navigate by topic. Original experiment records retain their filenames, commands, labels and measurement tables so results remain traceable.

| Topic | Start here | Supporting evidence |
| --- | --- | --- |
| Setup and operation | [Windows setup and usage](../README.md#windows-setup) | [Streaming architecture and media contract](architecture.md), [initial smoke and video I/O records](experiments.md) |
| Privacy and release | [Limitations and release checklist](limitations.md) | [Final report and decision status](final_report.md) |
| Detector evaluation | [Benchmark evidence index](benchmark_results.md) | [Failure analysis](day6_yunet_evaluation.md), [YuNet tuning](day7_yunet_tuning.md), [model comparison](day8_model_comparison.md), [independent held-out comparison](day9_heldout_evaluation.md), [resolution and padding study](day14_detection_optimization.md) |
| Tracking | [Experimental tracking and safeguards](day10_face_tracking.md) | [Tracker implementation](../research/day10_tracker.py) |
| Android | [Build, smoke test and device scope](android_implementation.md) | [Image benchmark](day11_android_feasibility.md), [synthetic video benchmark](day12_android_video_benchmark.md), [real footage and AAC](day13_real_world_validation.md), [fresh-footage comparison](final_report.md#measured-results) |
| Models, licensing and hardware | [Model files and source links](model_size_comparison.md), [preliminary hardware analysis](preliminary_hardware_requirements.md) | [Model selection background](model_comparison.md), [architecture research](architecture_research.md), [related products and tools](market_research.md) |

The Windows CLI is the supported experimental workflow. Use the Android module for controlled research. The fresh-footage results show that current detectors leave too many faces completely unmasked for reliable unattended anonymisation. [Release decision](final_report.md#findings-and-decision-status)
