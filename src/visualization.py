from __future__ import annotations
from pathlib import Path
import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay
from .config import REPORTS_DIR, SAMPLE_RATE

REPORTS_DIR.mkdir(exist_ok=True)

def save_waveform(y: np.ndarray, sr: int = SAMPLE_RATE, path: str | Path = REPORTS_DIR / "waveform.png") -> Path:
    path = Path(path)
    plt.figure(figsize=(10, 4))
    librosa.display.waveshow(y, sr=sr)
    plt.title("Audio Waveform")
    plt.tight_layout(); plt.savefig(path); plt.close(); return path

def save_spectrogram(y: np.ndarray, sr: int = SAMPLE_RATE, path: str | Path = REPORTS_DIR / "spectrogram.png") -> Path:
    path = Path(path)
    D = librosa.amplitude_to_db(np.abs(librosa.stft(y)), ref=np.max)
    plt.figure(figsize=(10, 4))
    librosa.display.specshow(D, sr=sr, x_axis="time", y_axis="log")
    plt.colorbar(format="%+2.0f dB"); plt.title("Spectrogram")
    plt.tight_layout(); plt.savefig(path); plt.close(); return path

def save_mfcc_heatmap(y: np.ndarray, sr: int = SAMPLE_RATE, path: str | Path = REPORTS_DIR / "mfcc_heatmap.png") -> Path:
    path = Path(path)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    plt.figure(figsize=(10, 4))
    librosa.display.specshow(mfcc, sr=sr, x_axis="time")
    plt.colorbar(); plt.title("MFCC Heatmap")
    plt.tight_layout(); plt.savefig(path); plt.close(); return path

def save_feature_distributions(df: pd.DataFrame, label_col: str = "stress_label", out_dir: str | Path = REPORTS_DIR) -> None:
    out_dir = Path(out_dir); out_dir.mkdir(exist_ok=True)
    numeric_cols = df.select_dtypes(include="number").columns[:12]
    for col in numeric_cols:
        plt.figure(figsize=(7, 4))
        sns.histplot(data=df, x=col, hue=label_col, kde=True)
        plt.title(f"Distribution of {col}")
        plt.tight_layout(); plt.savefig(out_dir / f"dist_{col}.png"); plt.close()

def save_confusion_matrix(y_true, y_pred, path: str | Path = REPORTS_DIR / "confusion_matrix.png") -> Path:
    path = Path(path)
    ConfusionMatrixDisplay.from_predictions(y_true, y_pred, display_labels=["Non-Stressed", "Stressed"], cmap="Blues")
    plt.title("Confusion Matrix"); plt.tight_layout(); plt.savefig(path); plt.close(); return path

def save_roc_curve(y_true, y_prob, path: str | Path = REPORTS_DIR / "roc_curve.png") -> Path:
    path = Path(path)
    RocCurveDisplay.from_predictions(y_true, y_prob)
    plt.title("ROC Curve"); plt.tight_layout(); plt.savefig(path); plt.close(); return path

def save_feature_importance(feature_names, importances, path: str | Path = REPORTS_DIR / "feature_importance.png") -> pd.DataFrame:
    path = Path(path)
    ranking = pd.DataFrame({"feature": feature_names, "importance": importances}).sort_values("importance", ascending=False)
    ranking.to_csv(REPORTS_DIR / "feature_importance.csv", index=False)
    plt.figure(figsize=(9, 8))
    sns.barplot(data=ranking.head(20), y="feature", x="importance")
    plt.title("Top Random Forest Feature Importances")
    plt.tight_layout(); plt.savefig(path); plt.close()
    return ranking
