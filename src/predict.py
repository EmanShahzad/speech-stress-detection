from __future__ import annotations
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
from .config import MODELS_DIR
from .feature_extraction import FeatureExtractor

class StressPredictor:
    def __init__(self, model_type: str = "ml"):
        self.model_type = model_type.lower()
        self.extractor = FeatureExtractor()
        if self.model_type == "ann":
            self.model = tf.keras.models.load_model(MODELS_DIR / "stress_ann_model.h5")
            self.scaler = joblib.load(MODELS_DIR / "ann_scaler.joblib")
            self.feature_names = joblib.load(MODELS_DIR / "ann_feature_names.joblib")
        else:
            self.model = joblib.load(MODELS_DIR / "best_ml_model.joblib")
            self.feature_names = joblib.load(MODELS_DIR / "feature_names.joblib")

    def predict(self, wav_path: str | Path) -> dict:
        features = self.extractor.extract_from_file(wav_path)
        X = pd.DataFrame([features]).reindex(columns=self.feature_names, fill_value=0)
        if self.model_type == "ann":
            X_scaled = self.scaler.transform(X)
            prob = float(self.model.predict(X_scaled, verbose=0).ravel()[0])
        else:
            prob = float(self.model.predict_proba(X)[0][1])
        label = "Stressed" if prob >= 0.5 else "Non-Stressed"
        confidence = prob if label == "Stressed" else 1 - prob
        return {"prediction": label, "confidence": round(confidence * 100, 2), "stress_probability": round(prob * 100, 2), "features": features}

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("wav_file")
    parser.add_argument("--model", choices=["ml", "ann"], default="ml")
    args = parser.parse_args()
    result = StressPredictor(args.model).predict(args.wav_file)
    print(f"Prediction: {result['prediction']}")
    print(f"Confidence: {result['confidence']}%")
