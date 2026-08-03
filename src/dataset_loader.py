from __future__ import annotations
import logging
import re
from pathlib import Path
import pandas as pd
from .config import DATASET_DIR, METADATA_CSV, STRESSED_EMOTIONS, NON_STRESSED_EMOTIONS, IGNORE_EMOTIONS

logger = logging.getLogger(__name__)

RAVDESS_EMOTIONS = {
    "01": "neutral", "02": "calm", "03": "happy", "04": "sad",
    "05": "angry", "06": "fearful", "07": "disgust", "08": "surprised"
}
TESS_EMOTIONS = {
    "neutral": "neutral", "happy": "happy", "angry": "angry",
    "fear": "fearful", "fearful": "fearful", "disgust": "disgust",
    "sad": "sad", "pleasant_surprise": "surprised", "ps": "surprised"
}
SAVEE_EMOTIONS = {"n":"neutral", "h":"happy", "a":"angry", "f":"fearful", "d":"disgust", "sa":"sad", "su":"surprised"}

class DatasetLoader:
    def __init__(self, dataset_dir: str | Path = DATASET_DIR):
        self.dataset_dir = Path(dataset_dir)

    @staticmethod
    def stress_label(emotion: str) -> str | None:
        emotion = emotion.lower().strip()
        if emotion in STRESSED_EMOTIONS:
            return "Stressed"
        if emotion in NON_STRESSED_EMOTIONS:
            return "Non-Stressed"
        if emotion in IGNORE_EMOTIONS:
            return None
        return None

    def parse_ravdess(self, filepath: Path) -> dict | None:
        parts = filepath.stem.split("-")
        if len(parts) < 7:
            return None
        emotion = RAVDESS_EMOTIONS.get(parts[2])
        speaker = f"RAVDESS_Actor_{parts[-1]}"
        return self._row(filepath, speaker, emotion)

    def parse_tess(self, filepath: Path) -> dict | None:
        name = filepath.stem.lower()
        emotion = None
        for key, value in TESS_EMOTIONS.items():
            if key in name:
                emotion = value
                break
        speaker = "TESS_OAF" if "oaf" in str(filepath).lower() else "TESS_YAF" if "yaf" in str(filepath).lower() else "TESS_unknown"
        return self._row(filepath, speaker, emotion)

    def parse_savee(self, filepath: Path) -> dict | None:
        stem = filepath.stem.lower()
        match = re.search(r"(sa|su|[nhafd])\d+", stem)
        code = match.group(1) if match else stem[:1]
        emotion = SAVEE_EMOTIONS.get(code)
        speaker = f"SAVEE_{stem.split('_')[0]}" if "_" in stem else "SAVEE_unknown"
        return self._row(filepath, speaker, emotion)

    def _row(self, filepath: Path, speaker: str, emotion: str | None) -> dict | None:
        if not emotion:
            return None
        label = self.stress_label(emotion)
        if not label:
            return None
        return {"filepath": str(filepath.resolve()), "speaker": speaker, "emotion": emotion, "stress_label": label}

    def create_metadata(self, output_csv: str | Path = METADATA_CSV) -> pd.DataFrame:
        rows = []
        for wav in self.dataset_dir.rglob("*.wav"):
            lower_path = str(wav).lower()
            if "ravdess" in lower_path or "actor_" in lower_path:
                row = self.parse_ravdess(wav)
            elif "tess" in lower_path or "oaf" in lower_path or "yaf" in lower_path:
                row = self.parse_tess(wav)
            elif "savee" in lower_path:
                row = self.parse_savee(wav)
            else:
                row = self.parse_ravdess(wav) or self.parse_tess(wav) or self.parse_savee(wav)
            if row:
                rows.append(row)
        if not rows:
            raise FileNotFoundError("No valid WAV files found. Put RAVDESS, TESS, or SAVEE folders inside dataset/.")
        df = pd.DataFrame(rows).drop_duplicates("filepath")
        output_csv = Path(output_csv)
        df.to_csv(output_csv, index=False)
        logger.info("Saved metadata: %s rows to %s", len(df), output_csv)
        return df
