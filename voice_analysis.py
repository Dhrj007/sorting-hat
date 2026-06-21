"""Voice recording, transcription, and acoustic feature extraction."""

from __future__ import annotations

import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from sorting_hat_ai.config import VOICE_FEATURES


@dataclass
class VoiceAnalysisResult:
    """Voice-analysis output and non-fatal warnings."""

    features: dict[str, float]
    transcript: str
    warnings: list[str]


def default_voice_features() -> dict[str, float]:
    """Return neutral voice values when no audio is available."""

    values = {feature: 0.0 for feature in VOICE_FEATURES}
    values["voice_pitch_mean"] = 180.0
    values["voice_energy_mean"] = 0.04
    values["voice_speaking_speed"] = 2.4
    return values


def record_audio(seconds: int = 10, sample_rate: int = 16000) -> tuple[np.ndarray | None, int, str | None]:
    """Record microphone audio locally with sounddevice."""

    try:
        import sounddevice as sd
    except Exception as exc:  # pragma: no cover - optional local device
        return None, sample_rate, f"sounddevice unavailable: {exc}"

    try:
        audio = sd.rec(int(seconds * sample_rate), samplerate=sample_rate, channels=1, dtype="float32")
        sd.wait()
        return audio.flatten(), sample_rate, None
    except Exception as exc:  # pragma: no cover - hardware dependent
        return None, sample_rate, f"Could not record microphone audio: {exc}"


def load_audio_file(path_or_file) -> tuple[np.ndarray, int]:
    """Load audio from a local path or Streamlit upload."""

    try:
        import librosa
    except Exception as exc:
        raise RuntimeError(f"Librosa is unavailable. Install requirements.txt first: {exc}") from exc

    if hasattr(path_or_file, "getvalue"):
        suffix = Path(path_or_file.name).suffix or ".wav"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(path_or_file.getvalue())
            tmp_path = tmp.name
        return librosa.load(tmp_path, sr=16000, mono=True)
    return librosa.load(path_or_file, sr=16000, mono=True)


def _estimate_speaking_speed(audio: np.ndarray, sample_rate: int, transcript: str) -> float:
    """Estimate words per second from transcript or syllable-like energy peaks."""

    import librosa

    duration = max(len(audio) / sample_rate, 1e-6)
    words = [word for word in transcript.split() if word.strip()]
    if words:
        return float(len(words) / duration)
    rms = librosa.feature.rms(y=audio)[0]
    threshold = float(np.mean(rms) + 0.5 * np.std(rms))
    peaks = np.count_nonzero((rms[1:-1] > rms[:-2]) & (rms[1:-1] > rms[2:]) & (rms[1:-1] > threshold))
    return float(peaks / duration)


def transcribe_audio(audio: np.ndarray, sample_rate: int) -> tuple[str, str | None]:
    """Transcribe speech using SpeechRecognition's Google recognizer when internet is available."""

    try:
        import speech_recognition as sr
    except Exception as exc:
        return "", f"SpeechRecognition unavailable: {exc}"

    recognizer = sr.Recognizer()
    try:
        import soundfile as sf

        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
            sf.write(tmp.name, audio, sample_rate)
            with sr.AudioFile(tmp.name) as source:
                data = recognizer.record(source)
        return recognizer.recognize_google(data), None
    except sr.UnknownValueError:
        return "", "Speech was recorded, but no words were recognized."
    except Exception as exc:
        return "", f"Speech transcription skipped: {exc}"


def analyze_voice(audio: np.ndarray | None, sample_rate: int = 16000) -> VoiceAnalysisResult:
    """Extract MFCCs, pitch, energy, tone variation, and speaking speed from audio."""

    warnings: list[str] = []
    if audio is None or len(audio) == 0:
        return VoiceAnalysisResult(default_voice_features(), "", ["No audio supplied; neutral voice features used."])

    audio = np.asarray(audio, dtype=np.float32).flatten()
    if np.max(np.abs(audio)) > 0:
        audio = audio / np.max(np.abs(audio))

    transcript, transcript_warning = transcribe_audio(audio, sample_rate)
    if transcript_warning:
        warnings.append(transcript_warning)

    try:
        import librosa

        mfcc = librosa.feature.mfcc(y=audio, sr=sample_rate, n_mfcc=13)
        pitches, magnitudes = librosa.piptrack(y=audio, sr=sample_rate)
        pitch_values = pitches[magnitudes > np.percentile(magnitudes, 75)]
        pitch_values = pitch_values[(pitch_values > 50) & (pitch_values < 600)]
        rms = librosa.feature.rms(y=audio)[0]

        features = {
            "voice_pitch_mean": float(np.mean(pitch_values)) if pitch_values.size else 180.0,
            "voice_pitch_std": float(np.std(pitch_values)) if pitch_values.size else 0.0,
            "voice_energy_mean": float(np.mean(rms)),
            "voice_energy_std": float(np.std(rms)),
            "voice_speaking_speed": _estimate_speaking_speed(audio, sample_rate, transcript),
            "voice_tone_variation": float(np.std(librosa.feature.spectral_centroid(y=audio, sr=sample_rate))),
        }
        for index, value in enumerate(np.mean(mfcc, axis=1)):
            features[f"voice_mfcc_{index:02d}"] = float(value)
        return VoiceAnalysisResult(features, transcript, warnings)
    except Exception as exc:
        return VoiceAnalysisResult(default_voice_features(), transcript, warnings + [f"Voice analysis fallback used: {exc}"])
