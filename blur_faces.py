#!/usr/bin/env python3
"""Auto-detect and blur faces in a video using OpenCV's YuNet DNN face detector."""

import argparse
import os
import subprocess
import sys
import tempfile

import cv2


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MODEL = os.path.join(SCRIPT_DIR, "face_detection_yunet_2023mar.onnx")


def blur_faces(input_path, output_path, start=None, end=None, blur_strength=99, confidence=0.5, model_path=DEFAULT_MODEL):
    if not os.path.exists(model_path):
        print(f"Error: Face detection model not found at {model_path}")
        print("Download it: curl -sL -o face_detection_yunet_2023mar.onnx https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx")
        sys.exit(1)

    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        print(f"Error: Cannot open {input_path}")
        sys.exit(1)

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # Initialize YuNet face detector
    detector = cv2.FaceDetectorYN.create(model_path, "", (width, height), confidence, 0.3, 5000)

    # Write to a temp file first (video-only), then remux with ffmpeg
    tmp_out = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False).name
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(tmp_out, fourcc, fps, (width, height))

    frame_idx = 0
    faces_found = 0
    print(f"Processing {total_frames} frames at {fps:.1f} fps ({width}x{height})...")
    if start is not None or end is not None:
        s = f"{start:.1f}s" if start else "0s"
        e = f"{end:.1f}s" if end else "end"
        print(f"Blurring faces from {s} to {e}")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        current_time = frame_idx / fps
        in_range = True
        if start is not None and current_time < start:
            in_range = False
        if end is not None and current_time > end:
            in_range = False

        if in_range:
            _, detections = detector.detect(frame)

            if detections is not None:
                for det in detections:
                    x, y, w, h = int(det[0]), int(det[1]), int(det[2]), int(det[3])
                    # Add padding around the face
                    pad = int(max(w, h) * 0.3)
                    x1 = max(0, x - pad)
                    y1 = max(0, y - pad)
                    x2 = min(width, x + w + pad)
                    y2 = min(height, y + h + pad)

                    face_roi = frame[y1:y2, x1:x2]
                    blurred = cv2.GaussianBlur(face_roi, (blur_strength, blur_strength), 30)
                    frame[y1:y2, x1:x2] = blurred
                    faces_found += 1

        writer.write(frame)
        frame_idx += 1

        if frame_idx % 500 == 0:
            print(f"  {frame_idx}/{total_frames} frames processed...")

    cap.release()
    writer.release()

    print(f"Done. Blurred {faces_found} face detections across {frame_idx} frames.")

    # Check if original has audio, and remux if so
    probe = subprocess.run(
        ["ffprobe", "-v", "quiet", "-select_streams", "a", "-show_entries",
         "stream=codec_type", "-of", "csv=p=0", input_path],
        capture_output=True, text=True,
    )
    has_audio = "audio" in probe.stdout

    out_ext = os.path.splitext(output_path)[1].lower()
    out_path = output_path if out_ext == ".mp4" else os.path.splitext(output_path)[0] + ".mp4"

    if has_audio:
        print("Remuxing audio from original...")
        result = subprocess.run(
            ["ffmpeg", "-y", "-i", tmp_out, "-i", input_path,
             "-c:v", "libx264", "-preset", "medium", "-crf", "18",
             "-c:a", "aac", "-map", "0:v:0", "-map", "1:a:0",
             "-movflags", "+faststart", out_path],
            capture_output=True, text=True,
        )
    else:
        result = subprocess.run(
            ["ffmpeg", "-y", "-i", tmp_out, "-c:v", "libx264", "-preset", "medium",
             "-crf", "18", "-movflags", "+faststart", out_path],
            capture_output=True, text=True,
        )

    if result.returncode != 0:
        print(f"ffmpeg error:\n{result.stderr[-500:]}")
        sys.exit(1)

    os.unlink(tmp_out)
    print(f"Saved to: {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Auto-detect and blur faces in a video.")
    parser.add_argument("video", help="Path to input video")
    parser.add_argument("--start", type=float, default=None, help="Start time in seconds (e.g. 90)")
    parser.add_argument("--end", type=float, default=None, help="End time in seconds (e.g. 92)")
    parser.add_argument("--output", "-o", default=None, help="Output path (default: <name>_blurred.mp4)")
    parser.add_argument("--blur", type=int, default=99, help="Blur kernel size (default: 99, must be odd)")
    parser.add_argument("--confidence", type=float, default=0.5, help="Face detection confidence (0-1, default: 0.5)")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Path to YuNet ONNX model")
    args = parser.parse_args()

    if args.output is None:
        base, ext = os.path.splitext(args.video)
        args.output = f"{base}_blurred{ext}"

    blur_faces(args.video, args.output, args.start, args.end, args.blur, args.confidence, args.model)
