"""OpenCV webcam helpers for local real-time capture."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np


@dataclass
class CameraCapture:
    """Result from collecting frames from a webcam."""

    frames: list[np.ndarray]
    error: str | None = None


def capture_webcam_frames(
    camera_index: int = 0,
    seconds: float = 3.0,
    max_frames: int = 24,
) -> CameraCapture:
    """Capture RGB webcam frames for a short analysis window."""

    try:
        import cv2
    except Exception as exc:
        return CameraCapture(frames=[], error=f"OpenCV is unavailable. Install requirements.txt first: {exc}")

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        return CameraCapture(frames=[], error="Could not open webcam. Check camera permissions.")

    frames: list[np.ndarray] = []
    start = time.time()
    try:
        while time.time() - start < seconds and len(frames) < max_frames:
            ok, frame = cap.read()
            if not ok:
                continue
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(rgb)
            time.sleep(0.05)
    finally:
        cap.release()

    if not frames:
        return CameraCapture(frames=[], error="Webcam opened, but no frames were captured.")
    return CameraCapture(frames=frames)


def decode_uploaded_image(uploaded_file) -> np.ndarray | None:
    """Decode a Streamlit uploaded image into an RGB numpy array."""

    try:
        import cv2
    except Exception:
        return None

    if uploaded_file is None:
        return None
    data = np.frombuffer(uploaded_file.getvalue(), dtype=np.uint8)
    bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if bgr is None:
        return None
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
