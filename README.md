# Sorting Hat AI

Sorting Hat AI is a complete Python 3.10+ multimodal demo inspired by the Hogwarts Sorting Hat. It combines face landmarks, DeepFace emotion and embedding features, voice analysis, and personality answers to predict one of four houses: Gryffindor, Slytherin, Ravenclaw, or Hufflepuff.

The project is designed to run with synthetic data immediately, while keeping a stable feature schema so you can replace the dataset with real observations later.

## Folder Structure

```text
Sorting-Hat-AI/
├── app.py
├── camera.py
├── emotion.py
├── face_analysis.py
├── personality.py
├── voice_analysis.py
├── sorting_hat_ai/
│   ├── config.py
│   ├── database.py
│   ├── features.py
│   ├── predictor.py
│   └── sound.py
├── model/
│   ├── create_dataset.py
│   └── train.py
├── dataset/
├── data/
├── assets/
├── requirements.txt
└── README.md
```

## Features

- Streamlit GUI with Hogwarts-inspired styling.
- OpenCV webcam capture or image upload.
- MediaPipe Face Mesh landmarks for eye movement, face shape, and smile intensity.
- DeepFace emotion probabilities and compact facial embeddings.
- SpeechRecognition transcription when available.
- Librosa voice features: MFCCs, pitch, energy, speaking speed, and tone variation.
- Personality questionnaire mapped to courage, curiosity, ambition, and loyalty.
- Synthetic dataset generator.
- Random Forest baseline classifier.
- PyTorch neural network classifier.
- Grad-CAM-style grouped attribution for the neural model.
- SQLite result history and leaderboard.
- Generated WAV reveal chime.

## Installation

```bash
python3.10 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

On macOS, microphone and webcam prompts must be allowed by the operating system. If webcam or microphone access is unavailable, the app still runs with image upload, audio upload, and neutral fallbacks.

## Create The Dataset

```bash
python -m model.create_dataset --rows-per-house 350
```

This writes:

```text
dataset/sorting_hat_synthetic.csv
model/feature_schema.json
```

The synthetic dataset has one row per user sample and one `house` target column. To replace it with a real dataset, create a CSV with the same feature columns listed in `model/feature_schema.json` plus `house`.

## Train The Models

```bash
python -m model.train --dataset dataset/sorting_hat_synthetic.csv
```

This writes:

```text
model/classifier.pkl
model/sorting_hat_nn.pt
model/metrics.json
```

The Streamlit app will auto-train from the synthetic dataset if these model files do not exist, but running training first gives a faster first launch.

## Run The App

```bash
streamlit run app.py
```

Recommended local workflow:

1. Upload a clear face image or use local webcam capture.
2. Answer the personality questions.
3. Upload a 10 second voice clip or use local microphone recording.
4. Click `Let the Sorting Hat decide`.
5. View the predicted house, confidence, probabilities, Grad-CAM-style attribution, and leaderboard.

## Streamlit Cloud Deployment

1. Push this folder to GitHub.
2. In Streamlit Cloud, create a new app pointing to `app.py`.
3. Use Python 3.10+.
4. Keep `requirements.txt` in the repository root.
5. Prefer upload modes on Streamlit Cloud because direct server-side webcam and microphone hardware access is usually unavailable.

DeepFace, TensorFlow, MediaPipe, and PyTorch are large dependencies. If Streamlit Cloud resource limits are tight, use a larger runtime or simplify requirements for a hosted demo.

## Real Dataset Upgrade Path

For production data collection, store each completed session as:

- The ordered feature vector from `sorting_hat_ai.config.FEATURE_NAMES`.
- The assigned or human-confirmed `house`.
- Optional metadata such as capture quality, consent version, and timestamp.

Then retrain with:

```bash
python -m model.train --dataset dataset/your_real_dataset.csv
```

The model code validates required feature columns and fails clearly if the schema does not match.

## Privacy Note

Face, voice, and personality data are sensitive. Get explicit consent before collecting real user data, avoid storing raw images/audio unless necessary, and protect the SQLite database or any exported training CSV.
