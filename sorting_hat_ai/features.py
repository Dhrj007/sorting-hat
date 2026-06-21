"""Feature-vector assembly and schema validation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from sorting_hat_ai.config import FEATURE_NAMES, FEATURE_SCHEMA_PATH


def build_feature_vector(*feature_dicts: dict[str, float]) -> np.ndarray:
    """Merge feature dictionaries into a model-ready vector in schema order."""

    merged: dict[str, float] = {}
    for feature_dict in feature_dicts:
        merged.update(feature_dict)
    return np.array([float(merged.get(name, 0.0)) for name in FEATURE_NAMES], dtype=np.float32)


def feature_dict_from_vector(vector: np.ndarray) -> dict[str, float]:
    """Convert an ordered vector back to a named feature dictionary."""

    return {name: float(vector[index]) for index, name in enumerate(FEATURE_NAMES)}


def save_feature_schema(path: Path = FEATURE_SCHEMA_PATH) -> None:
    """Persist feature ordering so future real datasets can match the trained model."""

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"features": FEATURE_NAMES}, indent=2), encoding="utf-8")


def load_feature_schema(path: Path = FEATURE_SCHEMA_PATH) -> list[str]:
    """Load feature ordering from disk, falling back to the code-defined schema."""

    if not path.exists():
        return list(FEATURE_NAMES)
    return json.loads(path.read_text(encoding="utf-8"))["features"]
