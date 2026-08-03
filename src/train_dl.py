from __future__ import annotations
from pathlib import Path
import joblib
import pandas as pd
import tensorflow as tf
from keras import Sequential
from keras.layers import Dense, Dropout, Input
from keras.callbacks import EarlyStopping, ModelCheckpoint
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from .config import FEATURES_CSV, MODELS_DIR, REPORTS_DIR, RANDOM_STATE
from .train_ml import DROP_COLS
from .visualization import save_confusion_matrix, save_roc_curve

def build_ann(input_dim: int) -> tf.keras.Model:
    model = Sequential([
        Input(shape=(input_dim,)),
        Dense(128, activation="relu"), Dropout(0.3),
        Dense(64, activation="relu"), Dropout(0.3),
        Dense(32, activation="relu"),
        Dense(1, activation="sigmoid")
    ])
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy", tf.keras.metrics.AUC(name="auc")])
    return model

def train_dl(features_csv: str | Path = FEATURES_CSV, epochs: int = 50):
    MODELS_DIR.mkdir(exist_ok=True); REPORTS_DIR.mkdir(exist_ok=True)
    df = pd.read_csv(features_csv)
    y = df["stress_label"].map({"Non-Stressed": 0, "Stressed": 1}).astype(int)
    X = df.drop(columns=[c for c in DROP_COLS if c in df.columns]).select_dtypes(include="number").fillna(0)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train); X_test_s = scaler.transform(X_test)
    joblib.dump(scaler, MODELS_DIR / "ann_scaler.joblib")
    joblib.dump(list(X.columns), MODELS_DIR / "ann_feature_names.joblib")
    model = build_ann(X_train_s.shape[1])
    checkpoint = ModelCheckpoint(str(MODELS_DIR / "stress_ann_model.h5"), save_best_only=True, monitor="val_auc", mode="max")
    early = EarlyStopping(monitor="val_auc", patience=10, mode="max", restore_best_weights=True)
    history = model.fit(X_train_s, y_train, validation_split=0.2, epochs=epochs, batch_size=32, callbacks=[checkpoint, early], verbose=1)
    y_prob = model.predict(X_test_s).ravel(); y_pred = (y_prob >= 0.5).astype(int)
    metrics = pd.DataFrame([{
        "model":"TensorFlow ANN", "accuracy":accuracy_score(y_test,y_pred), "precision":precision_score(y_test,y_pred,zero_division=0),
        "recall":recall_score(y_test,y_pred,zero_division=0), "f1":f1_score(y_test,y_pred,zero_division=0), "roc_auc":roc_auc_score(y_test,y_prob)
    }])
    metrics.to_csv(REPORTS_DIR / "ann_metrics.csv", index=False)
    save_confusion_matrix(y_test, y_pred, REPORTS_DIR / "ann_confusion_matrix.png")
    save_roc_curve(y_test, y_prob, REPORTS_DIR / "ann_roc_curve.png")
    model.save(MODELS_DIR / "stress_ann_model.h5")
    pd.DataFrame(history.history).to_csv(REPORTS_DIR / "ann_training_history.csv", index=False)
    return metrics

if __name__ == "__main__":
    print(train_dl())
