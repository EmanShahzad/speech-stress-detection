from __future__ import annotations
from pathlib import Path
import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, classification_report
from .config import FEATURES_CSV, MODELS_DIR, REPORTS_DIR
from .train_ml import DROP_COLS
from .visualization import save_confusion_matrix, save_roc_curve

def evaluate_saved_model(features_csv: str | Path = FEATURES_CSV) -> pd.DataFrame:
    REPORTS_DIR.mkdir(exist_ok=True)
    model = joblib.load(MODELS_DIR / "best_ml_model.joblib")
    feature_names = joblib.load(MODELS_DIR / "feature_names.joblib")
    df = pd.read_csv(features_csv)
    y = df["stress_label"].map({"Non-Stressed": 0, "Stressed": 1}).astype(int)
    X = df.drop(columns=[c for c in DROP_COLS if c in df.columns]).select_dtypes(include="number").reindex(columns=feature_names, fill_value=0)
    y_pred = model.predict(X); y_prob = model.predict_proba(X)[:, 1]
    metrics = pd.DataFrame([{"accuracy": accuracy_score(y, y_pred), "precision": precision_score(y, y_pred, zero_division=0), "recall": recall_score(y, y_pred, zero_division=0), "f1": f1_score(y, y_pred, zero_division=0), "roc_auc": roc_auc_score(y, y_prob)}])
    metrics.to_csv(REPORTS_DIR / "performance_summary.csv", index=False)
    save_confusion_matrix(y, y_pred, REPORTS_DIR / "eval_confusion_matrix.png")
    save_roc_curve(y, y_prob, REPORTS_DIR / "eval_roc_curve.png")
    with open(REPORTS_DIR / "eval_classification_report.txt", "w", encoding="utf-8") as f:
        f.write(classification_report(y, y_pred, target_names=["Non-Stressed", "Stressed"], zero_division=0))
    return metrics

if __name__ == "__main__":
    print(evaluate_saved_model())
