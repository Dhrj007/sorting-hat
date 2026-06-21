"""Train classical and neural Sorting Hat classifiers."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from model.create_dataset import create_dataset
from sorting_hat_ai.config import FEATURE_NAMES, HOUSES, MODEL_DIR, NN_MODEL_PATH, SKLEARN_MODEL_PATH
from sorting_hat_ai.features import save_feature_schema


class SortingHatNet(nn.Module):
    """Small neural network for multimodal tabular classification."""

    def __init__(self, input_dim: int, output_dim: int):
        super().__init__()
        self.hidden = nn.Sequential(
            nn.Linear(input_dim, 96),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(96, 48),
            nn.ReLU(),
        )
        self.classifier = nn.Linear(48, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run a forward pass."""

        activations = self.hidden(x)
        return self.classifier(activations)


def _train_neural_network(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    epochs: int = 70,
) -> tuple[SortingHatNet, StandardScaler, dict[str, float]]:
    """Fit a neural classifier and return accuracy metrics."""

    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train).astype(np.float32)
    x_test_scaled = scaler.transform(x_test).astype(np.float32)

    model = SortingHatNet(x_train.shape[1], len(HOUSES))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    loss_fn = nn.CrossEntropyLoss()
    loader = DataLoader(
        TensorDataset(torch.tensor(x_train_scaled), torch.tensor(y_train, dtype=torch.long)),
        batch_size=64,
        shuffle=True,
    )

    model.train()
    for _ in range(epochs):
        for batch_x, batch_y in loader:
            optimizer.zero_grad()
            loss = loss_fn(model(batch_x), batch_y)
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        predictions = model(torch.tensor(x_test_scaled)).argmax(dim=1).numpy()
    metrics = {"nn_accuracy": float((predictions == y_test).mean())}
    return model, scaler, metrics


def train_models(dataset_path: Path, output_dir: Path = MODEL_DIR) -> dict[str, object]:
    """Train and persist Random Forest and neural-network models."""

    if not dataset_path.exists():
        dataset_path = create_dataset(output=dataset_path)

    df = pd.read_csv(dataset_path)
    missing = [feature for feature in FEATURE_NAMES if feature not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing required features: {missing[:8]}")
    if "house" not in df.columns:
        raise ValueError("Dataset must contain a 'house' target column.")

    x = df[FEATURE_NAMES].to_numpy(dtype=np.float32)
    label_encoder = LabelEncoder().fit(HOUSES)
    y = label_encoder.transform(df["house"])
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=7, stratify=y)

    classical = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("classifier", RandomForestClassifier(n_estimators=300, random_state=7, class_weight="balanced")),
        ]
    )
    classical.fit(x_train, y_train)
    classical_predictions = classical.predict(x_test)
    classical_report = classification_report(y_test, classical_predictions, target_names=label_encoder.classes_, output_dict=True)

    nn_model, nn_scaler, nn_metrics = _train_neural_network(x_train, y_train, x_test, y_test)

    output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {"pipeline": classical, "label_encoder": label_encoder, "feature_names": FEATURE_NAMES},
        SKLEARN_MODEL_PATH,
    )
    torch.save(
        {
            "state_dict": nn_model.state_dict(),
            "input_dim": len(FEATURE_NAMES),
            "classes": list(label_encoder.classes_),
            "scaler_mean": nn_scaler.mean_.tolist(),
            "scaler_scale": nn_scaler.scale_.tolist(),
            "feature_names": FEATURE_NAMES,
        },
        NN_MODEL_PATH,
    )
    save_feature_schema()

    metrics = {
        "random_forest_accuracy": classical_report["accuracy"],
        **nn_metrics,
        "classes": list(label_encoder.classes_),
        "dataset_rows": len(df),
    }
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def main() -> None:
    """Command-line entrypoint for model training."""

    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=Path("dataset/sorting_hat_synthetic.csv"))
    args = parser.parse_args()
    metrics = train_models(args.dataset)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
