# Privacy-Preserving Video Face Blurring Pipeline

This project will detect and obscure multiple faces in recorded videos on Windows and Android. The pipeline will process frames in order with bounded memory and preserve video timing and compatible audio. Face coverage is the primary evaluation criterion because a single exposed frame can reveal someone's identity.

Windows setup, the smoke tests, streaming video I/O, and the first per-frame YuNet blurring pipeline are complete. Detector comparison, temporal tracking, benchmarks and Android are pending.

## Blur faces in a video

From the workspace root in PowerShell, prepare the existing [YuNet model](#reproduce-the-yunet-smoke-test), enable [FFmpeg on PATH](#reproduce-the-video-smoke-test) for AAC copying, and install `requirements-video.txt` in the virtual environment. Supply a local input MP4 and a new output path.

```powershell
& .\.venv\Scripts\python.exe .\blur_faces.py .\input.mp4 .\blurred.mp4 --model .venv/smoke-data/face_detection_yunet_2023mar.onnx
```

YuNet runs on every frame and returns source-pixel boxes with confidence scores. Default confidence is `0.80`. The blur adds `0.25` of the detection width or height on each side and clips to the frame. Set `--confidence` or `--padding` to change those values. The blur uses solid coverage for very small padded regions. The writer preserves video timestamps and copies supported AAC. Use `--no-audio` to omit sound or `--audio-stream <input stream index>` to select a track.

Detection or processing errors abort publication. The CLI explicitly reports clips with zero detections and asks for review on every successful export. Missed faces and weak blur remain possible, and retained audio can identify speakers. No temporal tracking is applied yet. The [media scope](docs/architecture.md#streaming-video-io) still applies. Keep originals and outputs for sensitive jobs outside OneDrive and review the complete export before sharing.

Run the full test suite from the workspace root with `python -m unittest discover -s tests -v` using the virtual environment. The tests reuse the public astronaut image and generate local MP4 fixtures. [Day 5 test results](docs/experiments.md#day-5-yunet-face-blurring)

## Proposed first build

1. Use **OpenCV YuNet** as the initial detector. Its compact ONNX model and OpenCV API keep the first implementation small.
2. Compare **Haar Cascade** as a classical CPU baseline and **MediaPipe BlazeFace** as a lightweight detector with a direct Android path.
3. Run detection on every frame and apply padded Gaussian blur. Later, associate boxes across frames to cover short misses and reduce flicker, and evaluate pixelation.
4. Stream decode and encode with timestamp-aware video I/O. Verify output before publishing it locally.

## Windows environment

| Item | Observed in this session |
| --- | --- |
| Workspace | Empty before planning, with no Git repository detected |
| Windows and disk | 64-bit, build 26300, about 243 GiB workspace drive space free at inspection |
| CPU and RAM | Intel Core i5-12500H, 16 logical processors visible, 15.69 GiB OS-visible RAM |
| GPU | Intel Iris Xe Graphics, driver 32.0.101.7088, acceleration untested |
| Development tools | 64-bit Python 3.13.1, pip 24.3.1, Git 2.56.0, Java 25.0.2 |
| Python packages | OpenCV 4.13.0.92, NumPy 2.4.5 and PyAV 19.0.2 installed in the project virtual environment |
| Media and Android | FFmpeg and FFprobe 9.1 Essentials are installed under `.tools`. Android Studio and its bundled JDK 25.0.4 are available. ADB was absent from PATH. SDK Platform-Tools and the Galaxy S24 connection remain unverified. |

Use **64-bit Python 3.13** for Windows development. The pinned OpenCV and NumPy wheels were verified on Python 3.13.1. Use the most recent supported 3.13 patch release when refreshing the environment. Keep private clips, labels, outputs and scratch files in a verified non-synced local directory outside this OneDrive workspace.

Read-only checks to reproduce from the workspace in PowerShell:

```powershell
py -0p
python -m pip --version
python -m pip show opencv-python numpy mediapipe onnxruntime psutil pytest
Get-Command ffmpeg,ffprobe,adb,java,gradle -ErrorAction SilentlyContinue
git status --short --branch
```

## Reproduce the YuNet smoke test

Run in Windows PowerShell from the workspace root. Call the virtual environment's Python directly to keep dependencies isolated without changing shell activation policy.

```powershell
py -3.13 -m venv .venv
& .\.venv\Scripts\python.exe -m pip install --only-binary=:all: -r requirements-smoke.txt
& .\.venv\Scripts\python.exe -m pip check

New-Item -ItemType Directory -Force .venv/smoke-data | Out-Null
$modelUrl = 'https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx'
$imageUrl = 'https://raw.githubusercontent.com/scikit-image/scikit-image/v0.25.2/skimage/data/astronaut.png'
curl.exe --fail --location --output .venv/smoke-data/face_detection_yunet_2023mar.onnx $modelUrl
curl.exe --fail --location --output .venv/smoke-data/astronaut.png $imageUrl
Get-FileHash -Algorithm SHA256 -LiteralPath '.venv/smoke-data/face_detection_yunet_2023mar.onnx','.venv/smoke-data/astronaut.png'
```

Compare both hashes with the [experiment log](docs/experiments.md#yunet-smoke-test). Then run the fixture and blank control locally:

```powershell
& .\.venv\Scripts\python.exe .\smoke_yunet.py .venv/smoke-data/face_detection_yunet_2023mar.onnx .venv/smoke-data/astronaut.png
```

## Reproduce the video smoke test

In a new Windows PowerShell session, open the workspace root and add the portable FFmpeg executables to that session's PATH. The path setup leaves Windows user and system PATH settings intact.

```powershell
$ffmpegBin = (Resolve-Path .\.tools\ffmpeg-9.1-essentials_build\bin).Path
$env:Path = "$ffmpegBin;$env:Path"
ffmpeg -version
ffprobe -version
& .\smoke_video.ps1 | Format-List
```

The smoke test synthesizes an MP4 and a tone, decodes three PNGs, and re-encodes the video while copying audio. Each run saves its synthetic files in a separate ignored `.video-smoke` subdirectory. The [experiment log](docs/experiments.md#ffmpeg-video-smoke-test) records the package and verified results.

## Use the streaming reader and writer

From the workspace root, enable FFmpeg and FFprobe using the PowerShell commands above. Install the video requirements and run the synthetic integration tests:

```powershell
& .\.venv\Scripts\python.exe -m pip install --only-binary=:all: -r requirements-video.txt
& .\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Use the synthetic `source.mp4` from a smoke-test run for this round trip. Save the output under a **new** path.

```python
from video_io import VideoReader, VideoWriter

with VideoReader("path/to/source.mp4") as reader:
    print(reader.info)
    with VideoWriter("path/to/new-output.mp4", reader.info) as writer:
        for frame in reader:
            writer.write(frame)
```

Each frame holds an OpenCV-compatible BGR array, integer presentation timestamp and duration, and a rational time base. Average FPS comes from metadata and describes the stream. Use the timestamps for frame spacing. Audio defaults to copying a single AAC track. Supply `audio_stream=<input stream index>` if there are multiple tracks, or `copy_audio=False` to omit audio. See [current media scope](docs/architecture.md#streaming-video-io) and the [test and memory results](docs/experiments.md#day-4-streaming-video-io).

## Project documentation

| Document | Contents |
| --- | --- |
| [Architecture research](docs/architecture_research.md) | Detector families and temporal methods |
| [Model comparison](docs/model_comparison.md) | Initial picks and published evidence |
| [Market research](docs/market_research.md) | Open-source and commercial references |
| [Architecture](docs/architecture.md) | Streaming, timing, failure paths and privacy |
| [Experiments](docs/experiments.md) | Evaluation protocol and 15-day schedule |
| [Benchmark results](docs/benchmark_results.md) | Measurement status and reporting schema |
| [Android implementation](docs/android_implementation.md) | S24 setup, design and device measurements |
| [Limitations](docs/limitations.md) | Exposure risks and review criteria |
| [Final report](docs/final_report.md) | Findings to date and final report outline |
