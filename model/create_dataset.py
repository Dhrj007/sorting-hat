"""Create a synthetic Sorting Hat dataset that can be replaced with real observations later."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from sorting_hat_ai.config import DATASET_DIR, FEATURE_NAMES, HOUSES
from sorting_hat_ai.features import save_feature_schema


HOUSE_PROFILES = {
    "Gryffindor": {"courage": 0.9, "curiosity": 0.45, "ambition": 0.45, "loyalty": 0.65, "emotion_happy": 0.35},
    "Slytherin": {"courage": 0.45, "curiosity": 0.55, "ambition": 0.9, "loyalty": 0.35, "emotion_neutral": 0.45},
    "Ravenclaw": {"courage": 0.45, "curiosity": 0.9, "ambition": 0.55, "loyalty": 0.45, "emotion_surprise": 0.2},
    "Hufflepuff": {"courage": 0.55, "curiosity": 0.45, "ambition": 0.35, "loyalty": 0.9, "emotion_happy": 0.45},
}


def _sample_row(house: str, rng: np.random.Generator) -> dict[str, float | str]:
    """Sample one plausible multimodal feature row for a given house."""

    profile = HOUSE_PROFILES[house]
    row: dict[str, float | str] = {}
    for feature in FEATURE_NAMES:
        if feature in profile:
            row[feature] = float(np.clip(rng.normal(profile[feature], 0.12), 0.0, 1.0))
        elif feature.startswith("emotion_"):
            row[feature] = float(np.clip(rng.normal(0.08, 0.06), 0.0, 1.0))
        elif feature.startswith("face_embedding_"):
            house_bias = (HOUSES.index(house) - 1.5) * 0.04
            row[feature] = float(rng.normal(house_bias, 0.25))
        elif feature.startswith("voice_mfcc_"):
            row[feature] = float(rng.normal((HOUSES.index(house) + 1) * 2.0, 8.0))
        elif feature == "smile_intensity":
            base = 0.62 if house in {"Gryffindor", "Hufflepuff"} else 0.45
            row[feature] = float(np.clip(rng.normal(base, 0.18), 0.0, 1.0))
        elif feature.startswith("eye_openness"):
            row[feature] = float(np.clip(rng.normal(0.58 if house == "Ravenclaw" else 0.5, 0.14), 0.0, 1.0))
        elif feature == "eye_center_offset":
            row[feature] = float(np.clip(rng.normal(0.0, 0.08), -0.5, 0.5))
        elif feature == "face_aspect_ratio":
            row[feature] = float(np.clip(rng.normal(1.25, 0.2), 0.5, 2.5))
        elif feature == "landmark_confidence":
            row[feature] = float(np.clip(rng.normal(0.9, 0.08), 0.0, 1.0))
        elif feature == "voice_pitch_mean":
            row[feature] = float(np.clip(rng.normal(180 + 10 * HOUSES.index(house), 35), 70, 450))
        elif feature == "voice_pitch_std":
            row[feature] = float(np.clip(rng.normal(45, 20), 0, 180))
        elif feature == "voice_energy_mean":
            row[feature] = float(np.clip(rng.normal(0.05 if house != "Gryffindor" else 0.08, 0.025), 0.0, 0.5))
        elif feature == "voice_energy_std":
            row[feature] = float(np.clip(rng.normal(0.02, 0.015), 0.0, 0.2))
        elif feature == "voice_speaking_speed":
            base = {"Gryffindor": 2.9, "Slytherin": 2.5, "Ravenclaw": 3.0, "Hufflepuff": 2.3}[house]
            row[feature] = float(np.clip(rng.normal(base, 0.5), 0.5, 6.0))
        elif feature == "voice_tone_variation":
            row[feature] = float(np.clip(rng.normal(1400 if house in {"Gryffindor", "Ravenclaw"} else 1000, 350), 0, 4000))
        else:
            row[feature] = float(rng.random())

    emotion_total = sum(float(row[f]) for f in FEATURE_NAMES if f.startswith("emotion_")) or 1.0
    for feature in FEATURE_NAMES:
        if feature.startswith("emotion_"):
            row[feature] = float(row[feature]) / emotion_total
    row["house"] = house
    return row


def create_dataset(rows_per_house: int = 350, seed: int = 42, output: Path | None = None) -> Path:
    """Generate and save a balanced synthetic dataset."""

    rng = np.random.default_rng(seed)
    output = output or DATASET_DIR / "sorting_hat_synthetic.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    rows = [_sample_row(house, rng) for house in HOUSES for _ in range(rows_per_house)]
    df = pd.DataFrame(rows).sample(frac=1.0, random_state=seed)
    df.to_csv(output, index=False)
    save_feature_schema()
    return output


def main() -> None:
    """Command-line entrypoint for dataset generation."""

    parser = argparse.ArgumentParser()
    parser.add_argument("--rows-per-house", type=int, default=350)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    path = create_dataset(args.rows_per_house, args.seed, args.output)
    print(f"Synthetic dataset written to {path}")


if __name__ == "__main__":
    main()
