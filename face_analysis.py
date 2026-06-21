"""Face Mesh landmark feature extraction."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

from emotion import analyze_emotion_and_embedding, neutral_emotion_features, zero_embedding_features
from sorting_hat_ai.config import VISION_FEATURES

LOGGER = logging.getLogger(__name__)


@dataclass
class FaceAnalysisResult:
    """Aggregated face-analysis output for one or more frames."""

    features: dict[str, float]
    annotated_frame: np.ndarray | None
    warnings: list[str]


def default_face_features() -> dict[str, float]:
    """Return neutral vision features when a face cannot be analyzed."""

    return {
        "smile_intensity": 0.35,
        "eye_openness_left": 0.5,
        "eye_openness_right": 0.5,
        "eye_center_offset": 0.0,
        "face_aspect_ratio": 1.25,
        "landmark_confidence": 0.0,
    }


def _distance(a, b) -> float:
    """Calculate Euclidean distance between two MediaPipe landmarks."""

    return float(np.linalg.norm(np.array([a.x - b.x, a.y - b.y])))


def _landmark_features(landmarks) -> dict[str, float]:
    """Extract smile, eye, and face shape signals from MediaPipe landmarks."""

    left_eye = _distance(landmarks[159], landmarks[145]) / (_distance(landmarks[33], landmarks[133]) + 1e-6)
    right_eye = _distance(landmarks[386], landmarks[374]) / (_distance(landmarks[362], landmarks[263]) + 1e-6)
    mouth_width = _distance(landmarks[61], landmarks[291])
    mouth_open = _distance(landmarks[13], landmarks[14])
    face_width = _distance(landmarks[234], landmarks[454])
    face_height = _distance(landmarks[10], landmarks[152])
    nose_x = landmarks[1].x
    eye_center_x = (landmarks[33].x + landmarks[263].x) / 2.0

    smile = min((mouth_width / (face_width + 1e-6)) + mouth_open * 2.0, 1.0)
    return {
        "smile_intensity": float(np.clip(smile, 0.0, 1.0)),
        "eye_openness_left": float(np.clip(left_eye * 4.0, 0.0, 1.0)),
        "eye_openness_right": float(np.clip(right_eye * 4.0, 0.0, 1.0)),
        "eye_center_offset": float(np.clip(eye_center_x - nose_x, -0.5, 0.5)),
        "face_aspect_ratio": float(np.clip(face_height / (face_width + 1e-6), 0.5, 2.5)),
        "landmark_confidence": 1.0,
    }


def _annotate_frame(frame_rgb: np.ndarray, landmarks) -> np.ndarray:
    """Draw a lightweight face mesh overlay on an RGB frame."""

    try:
        import cv2
    except Exception:
        return frame_rgb

    annotated = frame_rgb.copy()
    height, width = annotated.shape[:2]
    key_points = [33, 133, 362, 263, 61, 291, 10, 152, 1]
    for index in key_points:
        point = landmarks[index]
        cv2.circle(annotated, (int(point.x * width), int(point.y * height)), 2, (245, 211, 91), -1)
    return annotated


def analyze_frames(frames: list[np.ndarray]) -> FaceAnalysisResult:
    """Analyze one or more RGB frames and aggregate facial, emotion, and embedding features."""

    warnings: list[str] = []
    if not frames:
        features = default_face_features() | neutral_emotion_features() | zero_embedding_features()
        return FaceAnalysisResult(features=features, annotated_frame=None, warnings=["No frames provided."])

    try:
        import mediapipe as mp
    except Exception as exc:  # pragma: no cover - depends on native deps
        warnings.append(f"MediaPipe unavailable: {exc}")
        emotion, embedding, deepface_warning = analyze_emotion_and_embedding(frames[0])
        if deepface_warning:
            warnings.append(deepface_warning)
        return FaceAnalysisResult(
            features=default_face_features() | emotion | embedding,
            annotated_frame=frames[0],
            warnings=warnings,
        )

    extracted: list[dict[str, float]] = []
    annotated_frame = frames[0]
    with mp.solutions.face_mesh.FaceMesh(
        static_image_mode=False,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ) as face_mesh:
        for frame in frames:
            result = face_mesh.process(frame)
            if not result.multi_face_landmarks:
                continue
            landmarks = result.multi_face_landmarks[0].landmark
            extracted.append(_landmark_features(landmarks))
            annotated_frame = _annotate_frame(frame, landmarks)

    if extracted:
        vision = {
            feature: float(np.mean([item[feature] for item in extracted]))
            for feature in VISION_FEATURES
        }
    else:
        warnings.append("No face landmarks detected; neutral vision features used.")
        vision = default_face_features()

    emotion, embedding, deepface_warning = analyze_emotion_and_embedding(annotated_frame)
    if deepface_warning:
        warnings.append(deepface_warning)

    return FaceAnalysisResult(features=vision | emotion | embedding, annotated_frame=annotated_frame, warnings=warnings)
