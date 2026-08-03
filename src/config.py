from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = PROJECT_ROOT / "dataset"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
METADATA_CSV = PROJECT_ROOT / "metadata.csv"
FEATURES_CSV = PROJECT_ROOT / "features.csv"
SAMPLE_RATE = 22050
RANDOM_STATE = 42

STRESSED_EMOTIONS = {"angry", "fearful", "fear", "disgust", "disgusted"}
NON_STRESSED_EMOTIONS = {"calm", "neutral", "happy", "happiness"}
IGNORE_EMOTIONS = {"sad", "surprise", "surprised", "pleasant_surprise", "boredom"}
