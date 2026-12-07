# Day 13 real-world Galaxy S24 validation

The Galaxy S24 exported all eight clips with the full video pipeline. Aggregate processing was **6.15 FPS at 720p** and **2.80 FPS at 1080p**, compared with **17.72 FPS** on Day 12's 512 × 512 animation. At both resolutions, **10 of 29 annotated face instances were completely unmasked** and another four were partially covered. This establishes a baseline for the tested footage. It does not establish adequate privacy coverage.

## Footage and controls

Four previously downloaded public source recordings from Day 9 were reused, with new 2.000-second, 25 FPS preparations and new sampled-frame labels for this experiment. The Intel samples carry CC BY 4.0. Wikimedia Commons identifies the White House clip as U.S. public domain. No private footage was used. [Intel sample repository and license](https://github.com/intel-iot-devkit/sample-videos/blob/master/LICENSE) · [White House source and license](https://commons.wikimedia.org/wiki/File:Final_Days_scene.ogv)

| Excerpt | Source and start | Native dimensions / rate | Conditions |
| --- | --- | --- | --- |
| Walk | [Intel face-demographics-walking.mp4](https://github.com/intel-iot-devkit/sample-videos/blob/master/face-demographics-walking.mp4), 18.25 s | 768 × 432 / 12 FPS | Distant faces approaching in a dim hallway, occlusion by a doorway, two people visible late |
| Driver | [Intel driver-action-recognition.mp4](https://github.com/intel-iot-devkit/sample-videos/blob/master/driver-action-recognition.mp4), 252.75 s | 1920 × 1080 / 30 FPS | Large moving face turning down and sideways, clipped passenger, bright windows and shaded cabin |
| Workers | [Intel worker-zone-detection.mp4](https://github.com/intel-iot-devkit/sample-videos/blob/master/worker-zone-detection.mp4), 39.25 s | 1920 × 1080 / 59.94 FPS | Two small moving profiles, hard hats and pools of light on the floor |
| Briefing | [White House Final Days scene](https://commons.wikimedia.org/wiki/File:Final_Days_scene.ogv), 6.50 s | 1920 × 1080 / 29.97 FPS | Large face at a bright lectern, then a cut to a darker room with a smaller upward-facing face |

The two resolutions use the same source windows. FFmpeg 9.1 trimmed, resampled, scaled, muted and re-encoded the excerpts with zero-start 25 FPS PTS, AVC without B-frames, and explicit limited-range BT.601 SDR tags because those are the Day 12 path's constraints. The walk clip is upscaled at both resolutions, and 25 FPS repeats some of its original 12 FPS source frames. The other 1080p variants retain their source spatial dimensions. These are realistic scenes in normalized inputs. Native device files with different color tags, rotation, variable frame rate, or reordered input packets were outside this experiment.

## Experimental method

- Used the same SM-S921B Galaxy S24, Exynos 2400, Android 17/API 37 and arm64-v8a CPU path as Day 12. The APK kept YuNet March 2023, OpenCV 4.13.0, one OpenCV thread, confidence 0.80, NMS 0.30 and 25% per-side padding. Video decode and encode used the same Exynos AVC codecs. The probe added per-frame mask rectangles for five requested frames and ran the same detection and masking on every frame. No optimization or detector tuning was applied.
- One fresh Android instrumentation process per excerpt and resolution. Run order was walk, driver, workers, briefing, with 720p then 1080p within each scene. Wall time covers model initialization, video processing, muxing, on-device verification and publication. It excludes ADB transfers and desktop verification. RAM is maximum sampled app PSS from the existing Day 12 sampling method. It excludes memory in separate codec services and can miss transient peaks.
- Independently marked visible faces on source frames **0, 12, 25, 37 and 49** of each 25 FPS excerpt, corresponding to **0, 480, 1,000, 1,480 and 1,960 ms**. [Labels](../research/day13_labels.json) use approximate half-open boxes in a 640 × 360 coordinate grid, scaled by two or three for scoring. Rear-only or indiscernible views were excluded. The same 20 source frame positions and 29 face instances were evaluated at each resolution.
- The [Windows verifier](../research/day13_validation.py) decodes source and export independently and checks every frame PTS and duration. It scores the union of the actual Android mask rectangles against each labeled face. At least 95% counts as covered, positive overlap below 95% as partial, and 0% as completely unmasked. A false region has zero overlap with all labels in the sampled frame. This measures mask placement and does not measure recognizability.

## Measured results

Every row processed 50 frames and exported a 2.000-second, 25 FPS silent video. The Android timeline verifier and independent Windows decoder both passed for all eight files. The exported playback rate is distinct from processing throughput.

| Excerpt | Resolution | Processing time (s) | Pipeline FPS | Maximum sampled PSS (KiB) | Mean YuNet time (ms/frame) | Covered / partial / unmasked |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Walk | 720p | 7.841 | 6.38 | 186,519 | 77.37 | 0 / 4 / 3 |
| Walk | 1080p | 16.982 | 2.94 | 326,614 | 173.15 | 0 / 4 / 3 |
| Driver | 720p | 8.632 | 5.79 | 187,872 | 77.52 | 5 / 0 / 2 |
| Driver | 1080p | 19.223 | 2.60 | 328,673 | 173.14 | 5 / 0 / 2 |
| Workers | 720p | 7.786 | 6.42 | 186,971 | 77.67 | 5 / 0 / 5 |
| Workers | 1080p | 16.996 | 2.94 | 326,651 | 174.73 | 5 / 0 / 5 |
| Briefing | 720p | 8.243 | 6.07 | 187,309 | 78.61 | 5 / 0 / 0 |
| Briefing | 1080p | 18.327 | 2.73 | 327,431 | 174.70 | 5 / 0 / 0 |

| Comparison | Frames / wall seconds | Aggregate FPS | Maximum sampled PSS across runs | Coverage basis |
| --- | ---: | ---: | ---: | --- |
| [Day 12 moving single-image fixture](day12_android_video_benchmark.md#measured-on-the-physical-galaxy-s24) | 375 / 21.159 | 17.72 | 107,958 KiB | Image-derived synthetic fixture and pixel comparison |
| Day 13 at 720p | 200 / 32.502 | 6.15 | 187,872 KiB | 15 covered, 4 partial, 10 completely unmasked out of 29 sampled instances |
| Day 13 at 1080p | 200 / 71.528 | 2.80 | 328,673 KiB | 15 covered, 4 partial, 10 completely unmasked out of 29 sampled instances |

No zero-overlap mask regions occurred on the 20 sampled frames per resolution. Visual review of before/after contact sheets confirmed that the driver was blurred while the clipped passenger was exposed, and that the workers and dim hallway had intermittent or partial coverage. All five sampled briefing faces met the coverage criterion. The measured counts were identical across resolutions, although 1080p covered different individual worker instances and the full-video number of detections differed. Small-box annotation error can affect the 95% cutoff. The five samples per clip cannot capture the longest exposure or yield a reliable privacy failure rate for general footage.

The 720p and 1080p jobs ran at about 35% and 16% of the Day 12 throughput. On the matched Day 13 scenes, 1080p took about 2.20 times the wall time of 720p. Most time was spent in YuNet and conversion/plane copies at both sizes. The Day 12 comparison also changes scene content, clip length, and number of faces, so it does not isolate resolution. The handset runs were short and do not establish sustained throughput, thermal behavior or battery cost.

## Separate Android AAC passthrough test

The original White House clip uses Vorbis. For the test, its audio was encoded once to mono 32 kHz AAC, assembled into an M4A starting at a deliberate **320 ms** offset, and passed to the separate [AAC mux probe](../research/android-yunet/src/main/java/org/faceblur/day11/AacMuxProbe.java). On the phone the probe copied compressed AAC alongside the already verified silent 720p briefing export, without involving the detector or encoder during remux. None of these timings enter the silent video benchmark.

| Check | Actual result |
| --- | --- |
| AAC packet length and count | 45 packets at 32 ms per packet |
| Audio timeline before and after remux | First PTS 320 ms, last PTS 1,728 ms, audio ends at 1,760 ms |
| Video timeline | First PTS 0 ms, video ends at 2,000 ms, all 50 packets retained |
| A/V offset and tail | Audio began 320 ms after video and ended 240 ms before video in both inputs and the output |
| Packet verification | All 45 AAC and 50 AVC packet payload hashes matched their sources. Maximum PTS, DTS and duration error was 0 µs for both tracks |
| Decoded audio check | AAC codec configuration, decoded PCM SHA-256 and the 45 decoded frame positions and sample counts matched |

This verified preservation of the intentional offset and packet timing on one controlled mux case. It did not verify perceptual lip sync or preservation of the source Vorbis track. General AAC edit lists, encoder priming, multiple audio streams, long-file drift and integrated audio-preserving face-blur export still require separate tests. Audio can identify speakers even when faces are blurred. [Android MediaExtractor](https://developer.android.com/reference/android/media/MediaExtractor) · [Android MediaMuxer](https://developer.android.com/reference/android/media/MediaMuxer)

## Reproduce

Use the [Day 12 build and install steps](day12_android_video_benchmark.md#reproduce). The source filenames and offsets are in the table above. In the commands below, set `$source` to a downloaded recording, `$start` to its excerpt offset, `$width`/`$height` to 1280/720 or 1920/1080, and `$prepared` to `<excerpt>-<height>.mp4` in a new working directory.

```powershell
$filter = "fps=25,scale=${width}:${height}:out_color_matrix=bt601:out_range=tv,setsar=1,format=yuv420p,setparams=range=limited:color_primaries=smpte170m:color_trc=bt709:colorspace=smpte170m"
ffmpeg -hide_banner -loglevel error -xerror -n -ss $start -i $source -t 2 -map 0:v:0 -an -vf $filter -c:v libx264 -crf 16 -threads 1 -bf 0 -g 25 -color_range tv -colorspace smpte170m -color_primaries smpte170m -color_trc bt709 -movflags +write_colr -video_track_timescale 1000000 $prepared
```

For each prepared file, call `research.day12_video_fixture.run_on_device` with the prepared path, an output named `<excerpt>-<height>-blurred.mp4`, the ADB executable and `audit=(0,12,25,37,49)`. Save its returned JSON as `<excerpt>-<height>.json`. From the repository root, run `python -m research.day13_validation <working-directory>` to verify the eight exports and regenerate the contact sheets.

To reproduce AAC, encode the briefing source audio from 6.50 s for 1.408 s as mono 32 kHz AAC in ADTS. Remux it with `-itsoffset 0.320` and `-c:a copy` to `briefing-offset.m4a`, then transfer it into app-private `files/day13-source.m4a`. Run `adb -d shell am instrument -w -r -e video <briefing-720-output-name> -e run <unique-name> org.faceblur.day11/.AacMuxProbe`. Retrieve the returned file as `briefing-with-aac.mp4` in the same working directory and run the verifier again for the packet-by-packet comparison.
