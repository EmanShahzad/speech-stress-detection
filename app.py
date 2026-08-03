from __future__ import annotations
import tempfile
from pathlib import Path
import librosa
import pandas as pd
import streamlit as st
from src.config import METADATA_CSV, FEATURES_CSV, REPORTS_DIR, SAMPLE_RATE
from src.feature_extraction import FeatureExtractor
from src.predict import StressPredictor
from src.preprocessing import AudioPreprocessor
from src.visualization import save_waveform, save_spectrogram, save_mfcc_heatmap

st.set_page_config(page_title="Speech Stress Detection", page_icon="🎙️", layout="wide")
st.title("Speech-Based Stress Detection Using NLP")
page = st.sidebar.radio("Pages", ["Home", "Dataset Statistics", "Model Training", "Evaluation Results", "Stress Detection"])

if page == "Home":
    st.markdown("""
    This application detects whether a speech recording sounds **Stressed** or **Non-Stressed** using acoustic NLP/speech features.
    Upload `.wav` audio, extract MFCC, pitch, energy, spectral and speaking-rate features, then classify stress level.
    """)
    st.info("Place RAVDESS, TESS and SAVEE folders inside dataset/, then run: python main.py all")

elif page == "Dataset Statistics":
    if METADATA_CSV.exists():
        df = pd.read_csv(METADATA_CSV)
        st.dataframe(df.head(100), use_container_width=True)
        c1, c2, c3 = st.columns(3)
        c1.metric("Samples", len(df)); c2.metric("Speakers", df["speaker"].nunique()); c3.metric("Emotions", df["emotion"].nunique())
        st.bar_chart(df["stress_label"].value_counts())
        st.bar_chart(df["emotion"].value_counts())
    else:
        st.warning("metadata.csv not found. Run: python main.py metadata")

elif page == "Model Training":
    st.subheader("Training Commands")
    st.code("python main.py metadata\npython main.py features\npython main.py train_ml\npython main.py train_dl\npython main.py evaluate", language="bash")
    if FEATURES_CSV.exists():
        st.success("features.csv found.")
        st.dataframe(pd.read_csv(FEATURES_CSV).head(), use_container_width=True)
    else:
        st.warning("features.csv not found yet.")

elif page == "Evaluation Results":
    for file in ["accuracy_table.csv", "performance_summary.csv", "ann_metrics.csv"]:
        path = REPORTS_DIR / file
        if path.exists():
            st.subheader(file.replace("_", " ").replace(".csv", "").title())
            st.dataframe(pd.read_csv(path), use_container_width=True)
    for img in ["confusion_matrix.png", "roc_curve.png", "feature_importance.png", "ann_confusion_matrix.png", "ann_roc_curve.png"]:
        path = REPORTS_DIR / img
        if path.exists():
            st.image(str(path), caption=img)

elif page == "Stress Detection":
    uploaded = st.file_uploader("Upload a WAV speech recording", type=["wav"])
    model_type = st.selectbox("Model", ["ml", "ann"])
    if uploaded:
        st.audio(uploaded, format="audio/wav")
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
            tmp.write(uploaded.read()); wav_path = Path(tmp.name)
        try:
            pre = AudioPreprocessor(SAMPLE_RATE)
            y, sr = pre.process(wav_path)
            c1, c2, c3 = st.columns(3)
            c1.metric("Duration", f"{librosa.get_duration(y=y, sr=sr):.2f}s")
            c2.metric("Sample Rate", sr); c3.metric("Samples", len(y))
            st.image(str(save_waveform(y, sr, REPORTS_DIR / "uploaded_waveform.png")))
            st.image(str(save_spectrogram(y, sr, REPORTS_DIR / "uploaded_spectrogram.png")))
            st.image(str(save_mfcc_heatmap(y, sr, REPORTS_DIR / "uploaded_mfcc.png")))
            features = FeatureExtractor().extract_from_array(y, sr)
            st.subheader("Extracted Features")
            st.dataframe(pd.DataFrame([features]).T.rename(columns={0: "value"}), use_container_width=True)
            result = StressPredictor(model_type).predict(wav_path)
            st.subheader("Prediction")
            st.metric(result["prediction"], f"{result['confidence']}% confidence")
            st.progress(int(result["confidence"]))
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")
