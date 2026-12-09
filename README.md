# Privacy-Preserving Video Face Blurring Pipeline

This project provides a local Windows command-line tool that detects and blurs faces in recorded MP4 videos. It processes frames incrementally, preserves verified video timing and can copy compatible AAC audio. The separate Android research app runs YuNet and SCRFD-500MF on the Samsung Galaxy S24 for comparison.

**Current face detection is insufficient for reliable unattended anonymisation.** A successful export means the media pipeline completed. Faces can still be visible, and retained audio can identify speakers. Review the entire output before sharing and withhold footage when coverage cannot be verified. [Release review checklist](docs/limitations.md)

<a id="reproduce-the-yunet-smoke-test"></a>

## Windows setup

From the repository root in PowerShell, use 64-bit Python 3.13. The project was verified on Python 3.13.1. Install FFmpeg with FFprobe and make both commands available on this shell's `PATH`. The project used FFmpeg 9.1 Essentials. For a portable copy extracted in `.tools`, prepend its `bin` directory to `PATH` as shown below. [FFmpeg Windows builds](https://www.gyan.dev/ffmpeg/builds/)

```powershell
# Use this line if you extracted the verified portable build under .tools.
$env:Path = "$(Join-Path $PWD '.tools\ffmpeg-9.1-essentials_build\bin');$env:Path"
ffmpeg -version
ffprobe -version

py -3.13 -m venv .venv
$python = '.\.venv\Scripts\python.exe'
& $python -m pip install --only-binary=:all: -r requirements-video.txt
& $python -m pip check

New-Item -ItemType Directory -Force .venv/smoke-data | Out-Null
$model = '.venv/smoke-data/face_detection_yunet_2023mar.onnx'
$image = '.venv/smoke-data/astronaut.png'
curl.exe --fail --location --output $model 'https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx'
curl.exe --fail --location --output $image 'https://raw.githubusercontent.com/scikit-image/scikit-image/v0.25.2/skimage/data/astronaut.png'
Get-FileHash -Algorithm SHA256 -LiteralPath $model,$image
```

Compare the downloads with these SHA-256 hashes before use. The image is a public test fixture used by the tests and Android build. [Fixture provenance](docs/experiments.md#yunet-smoke-test)

| File | SHA-256 |
| --- | --- |
| `face_detection_yunet_2023mar.onnx` | `8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4` |
| `astronaut.png` | `88431cd9653ccd539741b555fb0a46b61558b301d4110412b5bc28b5e3ea6cb5` |

<a id="blur-faces-in-a-video"></a>

## Usage

Supply a local input MP4 and a new output path. Keep sensitive inputs, outputs and any temporary exports in a local directory outside synced folders.

```powershell
& $python .\blur_faces.py 'C:\local\input.mp4' 'C:\local\blurred.mp4' --model $model
```

- The CLI uses YuNet CPU at confidence `0.80` with `0.25` padding on each side of a detection box. `--confidence` and `--padding` override those values for one run.
- One compatible AAC track is copied by default when present. Use `--audio-stream <input stream index>` when selecting a track from a file with multiple audio streams, or `--no-audio` when the export should be silent. `--ffmpeg <path>` selects the FFmpeg executable.
- Successful runs report the number of frames and detections, including when no face was detected. The writer refuses an existing output and publishes after media verification. A detected decode, inference, blur, encode or mux failure stops the export.

## Architecture and supported media

| Stage | Current implementation |
| --- | --- |
| Decode | [PyAV reader](video_io.py) yields BGR frames in presentation order with source dimensions, timestamps, durations and time base. |
| Detect | [YuNet adapter](face_detection.py) uses OpenCV DNN CPU to return boxes and confidence scores for every frame. |
| Mask | [Gaussian face blur](face_blurring.py) handles multiple faces, pads and clips each box, and applies solid coverage to very small regions. |
| Export | [PyAV writer](video_io.py) encodes H.264. FFmpeg copies selected AAC when requested. The writer verifies timing, dimensions and supported audio before publishing. |

Verified inputs use local 8-bit SDR H.264 MP4, one video stream, even dimensions and square pixels, with constant or variable frame timing and optional AAC. Rotation/display transforms, HDR, alternate containers and audio transcoding are outside the supported scope. Tracking and alternate detectors run in isolated research code. [Architecture and media contract](docs/architecture.md)

<a id="reproduce-the-video-smoke-test"></a>

## Run the checks

```powershell
& $python .\smoke_yunet.py $model $image
& .\smoke_video.ps1 | Format-List
& $python -m unittest discover -s tests -v
```

The video smoke test writes synthetic fixtures under ignored `.video-smoke/`. The optional Android instrumentation project builds and runs separately. [Android build and device commands](docs/android_implementation.md)

## Benchmark summary

The latest S24 comparison used five fresh 720p clips, 36 annotated face instances and 80 audited face-free frames per configuration. YuNet at `0.70` ran at **6.91 FPS** with 25% padding and **5.65 FPS** with 40%. Both settings left **20 of 36** faces completely unmasked. SCRFD-500MF ran at **3.41** and **2.70 FPS** at equivalent padding, left **21 of 36** faces completely unmasked and falsely blurred 11 face-free frames at either padding. The earlier **47.97 FPS** S24 YuNet result was an image-based detector test. [Measured results and limitations](docs/final_report.md#measured-results)

## Documentation

Start with the [topic guide](docs/README.md) or the [final report](docs/final_report.md). The guide links the original experiment records, reproduction steps, model and hardware research, and release review checklist.
