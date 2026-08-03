# Speech-Based Stress Detection Using Natural Language Processing

A production-ready Python project that classifies `.wav` speech recordings as **Stressed** or **Non-Stressed** using acoustic speech features, machine learning, TensorFlow ANN, visual analytics, and a Streamlit UI.

## Features
- Dataset loaders for RAVDESS, TESS and SAVEE
- Unified `metadata.csv` with `filepath`, `speaker`, `emotion`, `stress_label`
- Audio preprocessing: noise reduction, silence removal, normalization, 22050 Hz resampling and trimming
- Feature extraction: MFCCs, pitch, energy, RMS, spectral centroid/bandwidth/rolloff, ZCR and speaking-rate estimate
- ML models: Logistic Regression, Random Forest, SVM and optional XGBoost
- Deep learning: TensorFlow ANN with Adam and Binary Crossentropy
- Evaluation: accuracy, precision, recall, F1, ROC-AUC, classification reports, confusion matrix and ROC curves
- Feature importance report for Random Forest
- Streamlit web interface for upload, playback, visualization and prediction

## Installation
```bash
python -m venv .venv
.venv\Scripts\activate   # Windows
# source .venv/bin/activate  # macOS/Linux
pip install -r requirements.txt
```

## Dataset Setup
Create this folder layout:
```text
dataset/
  RAVDESS/
  TESS/
  SAVEE/
```
The loader maps emotions into stress labels:

**Stressed:** angry, fearful, disgust  
**Non-Stressed:** calm, neutral, happy

Sad and surprised samples are ignored by default because they are less certain for binary stress classification.

## Run Full Pipeline
```bash
python main.py all
```
Or run step by step:
```bash
python main.py metadata
python main.py features
python main.py train_ml
python main.py train_dl
python main.py evaluate
```

## Predict a New WAV File
```bash
python -m src.predict path/to/audio.wav --model ml
python -m src.predict path/to/audio.wav --model ann
```
Example:
```text
Prediction: Stressed
Confidence: 91.3%
```

## Run Streamlit App
```bash
streamlit run app.py
```

## Output Files
- `metadata.csv`
- `features.csv`
- `models/best_ml_model.joblib`
- `models/stress_ann_model.h5`
- `reports/accuracy_table.csv`
- `reports/performance_summary.csv`
- `reports/confusion_matrix.png`
- `reports/roc_curve.png`
- `reports/feature_importance.png`

## Screenshots
Add screenshots of the Streamlit Home, Evaluation Results and Stress Detection pages here after running the app.

## Results
Results depend on dataset quality, speaker balance and train/test split. The recommended final reporting metrics are accuracy, precision, recall, F1-score and ROC-AUC.

## Notes
This is an academic/prototype stress-detection system. It should not be used as a medical diagnosis tool.
