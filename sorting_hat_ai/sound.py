"""Generate a small magical chime sound effect without external assets."""

from __future__ import annotations

import math
import wave
from pathlib import Path

from sorting_hat_ai.config import ASSETS_DIR


def ensure_sound_effect(path: Path | None = None) -> Path:
    """Create and return a short WAV chime for the result reveal."""

    path = path or ASSETS_DIR / "sorting_chime.wav"
    if path.exists():
        return path

    path.parent.mkdir(parents=True, exist_ok=True)
    sample_rate = 22050
    duration = 1.15
    notes = [523.25, 659.25, 783.99, 1046.5]
    frames = bytearray()

    for index in range(int(sample_rate * duration)):
        t = index / sample_rate
        envelope = min(t * 8.0, 1.0) * max(0.0, 1.0 - t / duration)
        value = sum(math.sin(2 * math.pi * note * t) for note in notes) / len(notes)
        sample = int(32767 * 0.35 * envelope * value)
        frames += sample.to_bytes(2, byteorder="little", signed=True)

    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(frames)
    return path
