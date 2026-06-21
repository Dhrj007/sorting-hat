"""Central configuration for feature names, labels, and model paths."""

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
DATASET_DIR = ROOT_DIR / "dataset"
MODEL_DIR = ROOT_DIR / "model"
DATA_DIR = ROOT_DIR / "data"
ASSETS_DIR = ROOT_DIR / "assets"

SYNTHETIC_DATA_PATH = DATASET_DIR / "sorting_hat_synthetic.csv"
RESULTS_DB_PATH = DATA_DIR / "sorting_hat_results.sqlite3"
SKLEARN_MODEL_PATH = MODEL_DIR / "classifier.pkl"
NN_MODEL_PATH = MODEL_DIR / "sorting_hat_nn.pt"
FEATURE_SCHEMA_PATH = MODEL_DIR / "feature_schema.json"

HOUSES = ["Gryffindor", "Slytherin", "Ravenclaw", "Hufflepuff"]

PERSONALITY_FEATURES = ["courage", "curiosity", "ambition", "loyalty"]

VISION_FEATURES = [
    "smile_intensity",
    "eye_openness_left",
    "eye_openness_right",
    "eye_center_offset",
    "face_aspect_ratio",
    "landmark_confidence",
]

EMOTION_FEATURES = [
    "emotion_angry",
    "emotion_disgust",
    "emotion_fear",
    "emotion_happy",
    "emotion_sad",
    "emotion_surprise",
    "emotion_neutral",
]

EMBEDDING_FEATURES = [f"face_embedding_{i:03d}" for i in range(32)]

VOICE_FEATURES = [
    "voice_pitch_mean",
    "voice_pitch_std",
    "voice_energy_mean",
    "voice_energy_std",
    "voice_speaking_speed",
    "voice_tone_variation",
] + [f"voice_mfcc_{i:02d}" for i in range(13)]

FEATURE_NAMES = (
    PERSONALITY_FEATURES
    + VISION_FEATURES
    + EMOTION_FEATURES
    + EMBEDDING_FEATURES
    + VOICE_FEATURES
)

FEATURE_GROUPS = {
    "Personality": PERSONALITY_FEATURES,
    "Vision": VISION_FEATURES,
    "Emotion": EMOTION_FEATURES,
    "Facial Embedding": EMBEDDING_FEATURES,
    "Voice": VOICE_FEATURES,
}

HOUSE_COLORS = {
    "Gryffindor": "#8f1d21",
    "Slytherin": "#1f6f4a",
    "Ravenclaw": "#1f4e8c",
    "Hufflepuff": "#b58900",
}
