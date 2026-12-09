# Pipeline architecture

```text
Input + stream probe
  -> decode frame with presentation timestamp
  -> run YuNet on the decoded BGR frame
  -> pad and clip mask regions
  -> blur or fill each region
  -> encode and mux with selected audio
  -> validate output, then publish
```

| Component | Contract and purpose |
| --- | --- |
| Media reader | Yield BGR images in presentation order with integer PTS (presentation timestamp), duration and rational time base. Reject unsupported display transforms to keep mask coordinates in source pixels. |
| Detector adapter | Return boxes and confidence scores in source coordinates. The CLI uses YuNet CPU on every frame. The detector interface allows controlled research adapters. |
| Face masking | Pad and clip each detection and apply size-dependent Gaussian blur. Fill padded regions less than eight pixels across either axis with a solid mask. |
| Media writer | Encode the processed video to H.264, preserve frame timing and optionally copy selected AAC packets. |
| Job orchestration | Track aggregate frame and detection counts. Publish the staged output after processing and verification succeed. |

Temporal association is a separate experiment using bounded predictions across short detection gaps. The active CLI processes each frame independently. The Android pipeline uses a separate codec and detector implementation for experiments. [Tracking evaluation](day10_face_tracking.md) · [Android build and implementation](android_implementation.md)

## Initial media scope

The Windows CLI accepts local SDR MP4 with one video stream, and can omit audio or copy one selected compatible AAC stream. Constant and variable frame spacing use source timestamps. Average FPS describes the stream and is unsuitable for reconstructing irregular timing. [PyAV timing](https://pyav.org/docs/stable/api/time.html) · [FFmpeg documentation](https://ffmpeg.org/ffmpeg.html)

## Streaming video I/O

`video_io.py` implements the reader and writer. PyAV decodes sequentially with one-frame lookahead to compute presentation duration from adjacent PTS values. It returns BGR `uint8` images at source dimensions. The caller controls downstream retention by iterating and writing one frame at a time. PyAV encodes the submitted frames to H.264 using a low-latency software preset and one encoder thread. The MP4 time base retains the source clock.

When AAC audio is selected, FFmpeg explicitly maps the staged video and the requested input audio stream. It stream-copies both tracks in a disk pass and excludes source metadata and chapters. Validation walks the output video packets and checks all submitted timestamps, frame count, time base, dimensions and final duration. For AAC it also compares the track format, start time, and each packet's timing and payload. A same-directory staging folder keeps partial outputs out of the final path. Publication refuses an existing destination.

The current scope is local MP4 with one video stream, even dimensions for H.264 output, square pixels, 8-bit SDR 4:2:0 video, and non-negative increasing video timestamps. Verified fixtures use H.264, optional AAC, fractional CFR, VFR and nonzero track offsets. Rotation and display transforms, HDR, missing or unsupported timing, audio transcoding, and alternative containers are unsupported. Re-encoding is lossy. Source color metadata and advanced audio side data are outside the verified contract.

## Failure and privacy behavior

- Open inputs read-only and reject output paths that already exist or alias the source. Stage output on the destination filesystem.
- Abort the export on known decode, inference, mask, encode or mux failure. Close handles and remove the job's partial output where possible. Treat ordinary no-face frames as valid detector results and route the completed file through review for missed faces.
- Put staging files next to the destination in a non-synced local location. Keep decoded originals in memory. Use no image dumps, face crops, embeddings, network calls or path-bearing logs by default.
- The CLI reports aggregate counts. Treat any research logs with frame-level annotations, trajectories or overlays as sensitive artifacts.
- Explicitly select streams. Exclude extra video, attachments, thumbnails, subtitles and location metadata from the first version. Retained audio can identify speakers.
- Mark successful files as candidates for review. Use the [limitations checklist](limitations.md) before releasing sensitive footage.
