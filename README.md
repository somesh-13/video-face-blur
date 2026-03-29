# video-face-blur

Automatically detect and blur faces in videos using OpenCV's YuNet DNN face detector.

## Features

- Auto-detects faces in every frame using YuNet (deep learning-based)
- Applies Gaussian blur to detected face regions
- Optional `--start` and `--end` flags to limit blur to a time range
- Preserves audio from the original video
- Works with any video format supported by OpenCV/ffmpeg

## Setup

```bash
pip install opencv-python opencv-contrib-python
```

Download the YuNet face detection model (place it in the same directory as the script):

```bash
curl -sL -o face_detection_yunet_2023mar.onnx \
  https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx
```

Requires `ffmpeg` installed on your system for audio remuxing.

## Usage

```bash
# Blur all faces in entire video
python3 blur_faces.py video.mp4

# Blur faces only in a time range (seconds)
python3 blur_faces.py video.mp4 --start 90 --end 92

# Custom output path
python3 blur_faces.py video.mp4 -o output.mp4

# Adjust detection sensitivity (higher = fewer false positives)
python3 blur_faces.py video.mp4 --confidence 0.7

# Adjust blur strength (must be odd number)
python3 blur_faces.py video.mp4 --blur 149
```

## Options

| Flag | Default | Description |
|------|---------|-------------|
| `--start` | None | Start time in seconds |
| `--end` | None | End time in seconds |
| `-o, --output` | `<name>_blurred.mp4` | Output file path |
| `--blur` | 99 | Blur kernel size (must be odd) |
| `--confidence` | 0.5 | Face detection confidence threshold (0-1) |
| `--model` | `face_detection_yunet_2023mar.onnx` | Path to YuNet ONNX model |
