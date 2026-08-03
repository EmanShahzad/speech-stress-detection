from __future__ import annotations
import logging
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, classification_report
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
try:
    from xgboost import XGBClassifier
except Exception:
    XGBClassifier = None
from .config import FEATURES_CSV, MODELS_DIR, REPORTS_DIR, RANDOM_STATE
from .visualization import save_confusion_matrix, save_roc_curve, save_feature_importance

logger = logging.getLogger(__name__)

DROP_COLS = {"filepath", "speaker", "emotion", "stress_label"}

def prepare_data(features_csv: str | Path = FEATURES_CSV):
    df = pd.read_csv(features_csv)
    y = df["stress_label"].map({"Non-Stressed": 0, "Stressed": 1}).astype(int)
    X = df.drop(columns=[c for c in DROP_COLS if c in df.columns]).select_dtypes(include="number").fillna(0)
    return X, y, df

def build_models() -> dict[str, Pipeline]:
    models = {
        "Logistic Regression": Pipeline([("scaler", StandardScaler()), ("model", LogisticRegression(max_iter=2000, random_state=RANDOM_STATE))]),
        "Random Forest": Pipeline([("scaler", StandardScaler()), ("model", RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE, class_weight="balanced"))]),
        "SVM": Pipeline([("scaler", StandardScaler()), ("model", SVC(kernel="rbf", probability=True, random_state=RANDOM_STATE, class_weight="balanced"))]),
    }
    if XGBClassifier is not None:
        models["XGBoost"] = Pipeline([("scaler", StandardScaler()), ("model", XGBClassifier(n_estimators=250, learning_rate=0.05, max_depth=4, eval_metric="logloss", random_state=RANDOM_STATE))])
    return models

def evaluate_model(model, X_test, y_test) -> dict:
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    return {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1": f1_score(y_test, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_test, y_prob),
        "classification_report": classification_report(y_test, y_pred, target_names=["Non-Stressed", "Stressed"], zero_division=0)
    }

def train_ml(features_csv: str | Path = FEATURES_CSV):
    MODELS_DIR.mkdir(exist_ok=True); REPORTS_DIR.mkdir(exist_ok=True)
    X, y, _ = prepare_data(features_csv)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)
    results, best_name, best_model, best_score = [], None, None, -1
    for name, model in build_models().items():
        cv = cross_val_score(model, X_train, y_train, cv=5, scoring="f1").mean()
        model.fit(X_train, y_train)
        metrics = evaluate_model(model, X_test, y_test)
        row = {"model": name, "cv_f1": cv, **{k:v for k,v in metrics.items() if k != "classification_report"}}
        results.append(row)
        if metrics["f1"] > best_score:
            best_name, best_model, best_score = name, model, metrics["f1"]
    results_df = pd.DataFrame(results).sort_values("f1", ascending=False)
    results_df.to_csv(REPORTS_DIR / "accuracy_table.csv", index=False)
    joblib.dump(best_model, MODELS_DIR / "best_ml_model.joblib")
    joblib.dump(list(X.columns), MODELS_DIR / "feature_names.joblib")
    y_pred = best_model.predict(X_test); y_prob = best_model.predict_proba(X_test)[:, 1]
    save_confusion_matrix(y_test, y_pred); save_roc_curve(y_test, y_prob)
    with open(REPORTS_DIR / "classification_report.txt", "w", encoding="utf-8") as f:
        f.write(f"Best model: {best_name}\n\n")
        f.write(classification_report(y_test, y_pred, target_names=["Non-Stressed", "Stressed"], zero_division=0))
    if best_name == "Random Forest":
        rf = best_model.named_steps["model"]
        save_feature_importance(X.columns, rf.feature_importances_)
    return best_name, results_df

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    print(train_ml())
