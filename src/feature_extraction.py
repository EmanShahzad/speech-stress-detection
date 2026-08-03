from __future__ import annotations
import logging
from pathlib import Path
import librosa
import numpy as np
import pandas as pd
from .config import FEATURES_CSV, SAMPLE_RATE
from .preprocessing import AudioPreprocessor

logger = logging.getLogger(__name__)

class FeatureExtractor:
    def __init__(self, sample_rate: int = SAMPLE_RATE):
        self.sample_rate = sample_rate
        self.preprocessor = AudioPreprocessor(sample_rate)

    def extract_from_array(self, y: np.ndarray, sr: int) -> dict[str, float]:
        if y.size < sr * 0.1:
            raise ValueError("Audio is too short after preprocessing.")
        features: dict[str, float] = {}
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
        for i in range(13):
            features[f"mfcc_{i+1}_mean"] = float(np.mean(mfcc[i]))
            features[f"mfcc_{i+1}_std"] = float(np.std(mfcc[i]))
        pitches, magnitudes = librosa.piptrack(y=y, sr=sr)
        pitch_values = pitches[magnitudes > np.median(magnitudes)]
        pitch_values = pitch_values[pitch_values > 0]
        features["pitch_mean"] = float(np.mean(pitch_values)) if pitch_values.size else 0.0
        features["pitch_max"] = float(np.max(pitch_values)) if pitch_values.size else 0.0
        features["pitch_min"] = float(np.min(pitch_values)) if pitch_values.size else 0.0
        rms = librosa.feature.rms(y=y)[0]
        features["mean_energy"] = float(np.mean(y ** 2))
        features["rms_energy_mean"] = float(np.mean(rms))
        features["rms_energy_std"] = float(np.std(rms))
        centroid = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
        bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr)[0]
        rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)[0]
        zcr = librosa.feature.zero_crossing_rate(y)[0]
        features["spectral_centroid_mean"] = float(np.mean(centroid))
        features["spectral_centroid_std"] = float(np.std(centroid))
        features["spectral_bandwidth_mean"] = float(np.mean(bandwidth))
        features["spectral_bandwidth_std"] = float(np.std(bandwidth))
        features["spectral_rolloff_mean"] = float(np.mean(rolloff))
        features["spectral_rolloff_std"] = float(np.std(rolloff))
        features["zcr_mean"] = float(np.mean(zcr))
        features["zcr_std"] = float(np.std(zcr))
        onsets = librosa.onset.onset_detect(y=y, sr=sr)
        duration = librosa.get_duration(y=y, sr=sr)
        features["speaking_rate_estimate"] = float(len(onsets) / duration) if duration > 0 else 0.0
        features["duration"] = float(duration)
        return features

    def extract_from_file(self, filepath: str | Path) -> dict[str, float]:
        y, sr = self.preprocessor.process(filepath)
        return self.extract_from_array(y, sr)

    def build_features_csv(self, metadata_csv: str | Path, output_csv: str | Path = FEATURES_CSV) -> pd.DataFrame:
        metadata = pd.read_csv(metadata_csv)
        rows = []
        for _, row in metadata.iterrows():
            try:
                feats = self.extract_from_file(row["filepath"])
                feats.update(row.to_dict())
                rows.append(feats)
            except Exception as exc:
                logger.warning("Skipping %s: %s", row.get("filepath"), exc)
        if not rows:
            raise RuntimeError("No features extracted. Check audio files and metadata.csv.")
        df = pd.DataFrame(rows)
        df.to_csv(output_csv, index=False)
        logger.info("Saved features: %s rows to %s", len(df), output_csv)
        return df
