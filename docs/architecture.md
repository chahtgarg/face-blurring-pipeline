# Proposed architecture

```text
Input + stream probe
  -> decode frame with presentation timestamp
  -> orient frame and run detector
  -> update tracks and build mask regions
  -> blur or pixelate
  -> encode and mux with selected audio
  -> validate output, then publish
```

| Component | Contract and purpose |
| --- | --- |
| Media reader | Probe codec, dimensions, orientation, color, time base, audio tracks and duration. In presentation order, yield a frame plus integer PTS (presentation timestamp) and rational time base. Normalize orientation exactly once and keep mask coordinates in displayed pixels. |
| Detector adapter | Produce zero or more boxes in oriented source coordinates plus adapter-native scores where available. Each adapter owns input scaling, confidence and NMS. Validate configurations before decoding. |
| Temporal stage | Match boxes geometrically and retain recent tracks for a bounded time. Emit the padded current detection and, where valid, short-term predicted or smoothed coverage. Always mask new valid detections, including tentative tracks. Reset at cut or discontinuity before associating the new frame. |
| Anonymizer | Clip regions to the frame, merge or union overlapping masks and apply face-size-aware Gaussian blur or coarse pixelation. Validate minimum strength and small-ROI behavior. A solid mask is the proposed option for use cases requiring stronger obscuration. |
| Media writer | Encode the modified frame with rescaled source timing. Copy compatible selected audio packets where feasible, preserving offsets. Offer explicit audio-drop or compatible re-encode settings. Never substitute an original video stream. |
| Job orchestration | Handle input validation, progress, cancellation and aggregate metrics. Publish through a same-directory staging file only after decode, encode, mux and verification succeed. |

## Initial media scope

Start with local SDR MP4 and a single video stream, with no audio or one selected audio stream. Test constant-frame-rate (CFR) clips early and add variable-frame-rate (VFR) verification before claiming support. Use Python with OpenCV for detectors and image operations. Prototype PyAV for timestamp-aware decode, encode and compatible audio muxing. Use FFmpeg and FFprobe for fixture generation, metadata checks and a verified remux fallback if needed. CFR convenience APIs that take a single FPS are insufficient for reconstructing a phone clip with irregular frame spacing. [PyAV timing](https://pyav.org/docs/stable/api/time.html), [FFmpeg documentation](https://ffmpeg.org/ffmpeg.html)

Decode incrementally. Bound frame queues and retained track history, with at most a previous frame for cut detection or flow. Apply backpressure to the decoder if encoding is slower. Validate frame PTS after rescaling, image orientation, expected stream count, frame count where available, duration and A/V sync. If recoverable timestamp behavior cannot be verified, report the clip type as unsupported. Reject ambiguous multiple video streams, HDR or unsupported color handling in the first version.

## Streaming video I/O

`video_io.py` implements the reader and writer. PyAV decodes sequentially with one-frame lookahead to compute presentation duration from adjacent PTS values. It returns BGR `uint8` images at source dimensions. The caller controls downstream retention by iterating and writing one frame at a time. PyAV encodes the submitted frames to H.264 using a low-latency software preset and one encoder thread. The MP4 time base retains the source clock.

When AAC audio is selected, FFmpeg explicitly maps the staged video and the requested input audio stream. It stream-copies both tracks in a disk pass and excludes source metadata and chapters. Validation walks the output video packets and checks all submitted timestamps, frame count, time base, dimensions and final duration. For AAC it also compares the track format, start time, and each packet's timing and payload. A same-directory staging folder keeps partial outputs out of the final path. Publication refuses an existing destination.

The current scope is local MP4 with one video stream, even dimensions for H.264 output, square pixels, 8-bit SDR 4:2:0 video, and non-negative increasing video timestamps. Verified fixtures use H.264, optional AAC, fractional CFR, VFR and nonzero track offsets. Rotation and display transforms, HDR, missing or unsupported timing, audio transcoding, and alternative containers are unsupported. Re-encoding is lossy. Source color metadata and advanced audio side data are outside the verified contract.

## Failure and privacy behavior

- Open inputs read-only and resolve paths before rejecting aliases to the proposed output. Stage output on the destination filesystem and refuse overwrite unless requested.
- Abort the export on known decode, inference, mask, encode or mux failure. Close handles and remove the job's partial output where possible. Treat ordinary no-face frames as valid detector results and route the completed file through review for missed faces.
- Put staging files next to the destination in a non-synced local location. Keep decoded originals in memory. Use no image dumps, face crops, embeddings, network calls or path-bearing logs by default.
- Log aggregate counts, configuration and timings with a non-identifying run ID. Treat per-frame annotations, trajectories and debug overlays as sensitive artifacts.
- Explicitly select streams. Exclude extra video, attachments, thumbnails, subtitles and location metadata from the first version. Retained audio can identify speakers.
- Mark successful files as candidates for review. Use the [limitations checklist](limitations.md) before releasing sensitive footage.
