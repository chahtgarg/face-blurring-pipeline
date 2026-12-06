# Technical report

**Planning baseline, 1 December 2026**

The proposed pipeline uses local, timestamp-aware video processing and per-frame face detection followed by short-term geometric tracking. The initial experiment compares Haar, YuNet and BlazeFace, with YuNet as the first build. The Windows host inventory is recorded in the [README](../README.md). The physical Galaxy S24, model imports and GPU execution remain unverified.

Published evidence supports using small neural detectors as candidates. It also shows the importance of measuring by filming condition. The EgoBlur paper reports substantially different recall on its CCV2 and Aria Pilot data, and lower recall for truncated faces on Aria RGB. The project will measure exposed frames and gap duration directly on annotated clips. [EgoBlur evaluation](https://arxiv.org/html/2308.13093)

| Final section | Evidence required |
| --- | --- |
| Problem and scope | Privacy target, supported media and release review policy |
| Related work and design | Detector and tracker choices with reasons, source references and resolved trade-offs |
| Implementation and reproducibility | Commands, dependency and model hashes, fixture permissions, path and media conventions |
| Tests and evaluation | Test outcomes, controlled and tuned configurations, coverage and failure examples approved for sharing |
| Hardware | Windows CPU and supported acceleration, constrained simulation settings, and physical S24 results |
| Results and limitations | Accuracy and performance with denominators, measurement limits, anomalous runs and residual exposure risks |
| Conclusion | Which operating profile is supported by measured results and where manual review is required |

Update the [experiment log](experiments.md) as decisions and fixes occur. Add measured results to [benchmark results](benchmark_results.md) before drawing conclusions about deployment.
