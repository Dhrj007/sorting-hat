"""Model loading, prediction, and neural feature attribution."""

from __future__ import annotations

from dataclasses import dataclass

import joblib
import numpy as np
import torch

from model.train import SortingHatNet, train_models
from sorting_hat_ai.config import (
    FEATURE_GROUPS,
    FEATURE_NAMES,
    HOUSES,
    NN_MODEL_PATH,
    SKLEARN_MODEL_PATH,
    SYNTHETIC_DATA_PATH,
)


@dataclass
class PredictionResult:
    """Prediction details for the Streamlit UI."""

    house: str
    confidence: float
    probabilities: dict[str, float]
    attribution: dict[str, float]
    model_name: str


def ensure_models_exist() -> None:
    """Train bundled models if no trained model artifacts are present."""

    if not SKLEARN_MODEL_PATH.exists() or not NN_MODEL_PATH.exists():
        train_models(SYNTHETIC_DATA_PATH)


def _load_neural_model() -> tuple[SortingHatNet, dict]:
    """Load the PyTorch neural classifier checkpoint."""

    checkpoint = torch.load(NN_MODEL_PATH, map_location="cpu", weights_only=False)
    model = SortingHatNet(checkpoint["input_dim"], len(checkpoint["classes"]))
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, checkpoint


def _scale_vector(vector: np.ndarray, checkpoint: dict) -> np.ndarray:
    """Apply the stored StandardScaler statistics to a single feature vector."""

    mean = np.asarray(checkpoint["scaler_mean"], dtype=np.float32)
    scale = np.asarray(checkpoint["scaler_scale"], dtype=np.float32)
    return ((vector.astype(np.float32) - mean) / np.where(scale == 0, 1.0, scale)).astype(np.float32)


def _gradcam_style_attribution(model: SortingHatNet, scaled_vector: np.ndarray, class_index: int) -> dict[str, float]:
    """Compute gradient-weighted feature importance for a tabular neural model."""

    x = torch.tensor(scaled_vector.reshape(1, -1), dtype=torch.float32, requires_grad=True)
    logits = model(x)
    score = logits[0, class_index]
    model.zero_grad()
    score.backward()
    raw = torch.relu(x.grad[0] * x.detach()[0]).numpy()

    feature_importance = {
        feature: float(raw[index])
        for index, feature in enumerate(FEATURE_NAMES)
    }
    group_scores: dict[str, float] = {}
    for group, names in FEATURE_GROUPS.items():
        group_scores[group] = float(sum(feature_importance.get(name, 0.0) for name in names))
    total = sum(group_scores.values()) or 1.0
    return {group: value / total for group, value in group_scores.items()}


def predict_house(vector: np.ndarray, prefer_neural: bool = True) -> PredictionResult:
    """Predict a Hogwarts house and return probabilities plus explanation scores."""

    ensure_models_exist()

    if prefer_neural and NN_MODEL_PATH.exists():
        model, checkpoint = _load_neural_model()
        scaled = _scale_vector(vector, checkpoint)
        with torch.no_grad():
            probabilities_array = torch.softmax(model(torch.tensor(scaled.reshape(1, -1))), dim=1)[0].numpy()
        class_index = int(np.argmax(probabilities_array))
        classes = checkpoint["classes"]
        attribution = _gradcam_style_attribution(model, scaled, class_index)
        probabilities = {classes[index]: float(probabilities_array[index]) for index in range(len(classes))}
        return PredictionResult(
            house=classes[class_index],
            confidence=float(probabilities_array[class_index]),
            probabilities=probabilities,
            attribution=attribution,
            model_name="PyTorch neural network",
        )

    artifact = joblib.load(SKLEARN_MODEL_PATH)
    pipeline = artifact["pipeline"]
    label_encoder = artifact["label_encoder"]
    probabilities_array = pipeline.predict_proba(vector.reshape(1, -1))[0]
    class_index = int(np.argmax(probabilities_array))
    probabilities = {
        label_encoder.inverse_transform([index])[0]: float(probabilities_array[index])
        for index in range(len(probabilities_array))
    }
    uniform_attribution = {group: 1.0 / len(FEATURE_GROUPS) for group in FEATURE_GROUPS}
    return PredictionResult(
        house=label_encoder.inverse_transform([class_index])[0],
        confidence=float(probabilities_array[class_index]),
        probabilities=probabilities,
        attribution=uniform_attribution,
        model_name="Random Forest",
    )


def house_description(house: str) -> str:
    """Return a short magical result description."""

    return {
        "Gryffindor": "Bravery burns bright in your choices, voice, and expression.",
        "Slytherin": "Ambition and strategic focus shape your magical signature.",
        "Ravenclaw": "Curiosity and analytical energy rise above the noise.",
        "Hufflepuff": "Loyalty, warmth, and steady presence anchor your result.",
    }.get(house, "The Hat has spoken.")
