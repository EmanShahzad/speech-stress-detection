from __future__ import annotations
import logging
from pathlib import Path
import librosa
import numpy as np
import soundfile as sf
from .config import SAMPLE_RATE

logger = logging.getLogger(__name__)

class AudioPreprocessor:
    def __init__(self, sample_rate: int = SAMPLE_RATE):
        self.sample_rate = sample_rate

    def load_audio(self, filepath: str | Path) -> tuple[np.ndarray, int]:
        try:
            y, sr = librosa.load(str(filepath), sr=self.sample_rate, mono=True)
            return y.astype(np.float32), sr
        except Exception as exc:
            raise RuntimeError(f"Could not load audio {filepath}: {exc}") from exc

    def reduce_noise(self, y: np.ndarray, noise_seconds: float = 0.5) -> np.ndarray:
        if y.size == 0:
            return y
        n = min(len(y), int(noise_seconds * self.sample_rate))
        noise_profile = y[:n]
        threshold = np.mean(np.abs(noise_profile)) + np.std(np.abs(noise_profile))
        cleaned = np.where(np.abs(y) < threshold * 0.35, y * 0.55, y)
        return cleaned.astype(np.float32)

    def remove_silence(self, y: np.ndarray, top_db: int = 25) -> np.ndarray:
        intervals = librosa.effects.split(y, top_db=top_db)
        if len(intervals) == 0:
            return y
        return np.concatenate([y[start:end] for start, end in intervals]).astype(np.float32)

    def normalize_volume(self, y: np.ndarray) -> np.ndarray:
        peak = np.max(np.abs(y)) if y.size else 0
        return (y / peak * 0.95).astype(np.float32) if peak > 0 else y

    def trim_audio(self, y: np.ndarray, top_db: int = 30) -> np.ndarray:
        trimmed, _ = librosa.effects.trim(y, top_db=top_db)
        return trimmed.astype(np.float32)

    def process(self, filepath: str | Path) -> tuple[np.ndarray, int]:
        y, sr = self.load_audio(filepath)
        y = self.reduce_noise(y)
        y = self.remove_silence(y)
        y = self.normalize_volume(y)
        y = self.trim_audio(y)
        return y, sr

    def save_processed(self, filepath: str | Path, output_path: str | Path) -> Path:
        y, sr = self.process(filepath)
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(output_path), y, sr)
        return output_path
