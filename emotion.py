"""Facial emotion and embedding analysis using DeepFace with safe fallbacks."""

from __future__ import annotations

import logging

import numpy as np

from sorting_hat_ai.config import EMBEDDING_FEATURES, EMOTION_FEATURES

LOGGER = logging.getLogger(__name__)


def neutral_emotion_features() -> dict[str, float]:
    """Return a neutral emotion distribution when analysis is unavailable."""

    values = {feature: 0.0 for feature in EMOTION_FEATURES}
    values["emotion_neutral"] = 1.0
    return values


def zero_embedding_features() -> dict[str, float]:
    """Return zeroed compact embedding features when DeepFace cannot produce an embedding."""

    return {feature: 0.0 for feature in EMBEDDING_FEATURES}


def _compact_embedding(raw_embedding: list[float] | np.ndarray, size: int = 32) -> np.ndarray:
    """Compress a high-dimensional embedding into fixed-size mean chunks."""

    embedding = np.asarray(raw_embedding, dtype=np.float32).flatten()
    if embedding.size == 0:
        return np.zeros(size, dtype=np.float32)
    chunks = np.array_split(embedding, size)
    compact = np.array([float(chunk.mean()) for chunk in chunks], dtype=np.float32)
    norm = np.linalg.norm(compact)
    return compact / norm if norm > 0 else compact


def analyze_emotion_and_embedding(image_rgb: np.ndarray) -> tuple[dict[str, float], dict[str, float], str | None]:
    """Analyze emotion probabilities and facial embeddings from an RGB face image."""

    try:
        from deepface import DeepFace
    except Exception as exc:  # pragma: no cover - depends on optional native deps
        LOGGER.warning("DeepFace import failed: %s", exc)
        return neutral_emotion_features(), zero_embedding_features(), f"DeepFace unavailable: {exc}"

    emotion_features = neutral_emotion_features()
    embedding_features = zero_embedding_features()
    warnings: list[str] = []

    try:
        analysis = DeepFace.analyze(
            img_path=image_rgb,
            actions=["emotion"],
            enforce_detection=False,
            silent=True,
        )
        first = analysis[0] if isinstance(analysis, list) else analysis
        raw_emotions = first.get("emotion", {}) if isinstance(first, dict) else {}
        total = sum(float(value) for value in raw_emotions.values()) or 1.0
        for feature in EMOTION_FEATURES:
            key = feature.replace("emotion_", "")
            emotion_features[feature] = float(raw_emotions.get(key, 0.0)) / total
    except Exception as exc:  # pragma: no cover - DeepFace runtime variability
        warnings.append(f"Emotion analysis fallback used: {exc}")

    try:
        embeddings = DeepFace.represent(
            img_path=image_rgb,
            model_name="Facenet",
            enforce_detection=False,
        )
        first = embeddings[0] if isinstance(embeddings, list) and embeddings else embeddings
        raw = first.get("embedding", []) if isinstance(first, dict) else []
        compact = _compact_embedding(raw, len(EMBEDDING_FEATURES))
        embedding_features = {
            feature: float(compact[index])
            for index, feature in enumerate(EMBEDDING_FEATURES)
        }
    except Exception as exc:  # pragma: no cover - DeepFace runtime variability
        warnings.append(f"Embedding fallback used: {exc}")

    return emotion_features, embedding_features, "; ".join(warnings) or None
