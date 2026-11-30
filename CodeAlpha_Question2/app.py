"""Interactive Streamlit web application for Speech Emotion Recognition."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from audio_features import extract_speech_features, load_wav  # noqa: E402
from predict import DEFAULT_MODEL_PATH, SAMPLES_DIR, load_checkpoint, predict_audio  # noqa: E402

BASE_DIR = Path(__file__).resolve().parent
METADATA_PATH = BASE_DIR / "data" / "emodb_metadata.csv"
COMPARISON_PATH = BASE_DIR / "reports" / "model_comparison.csv"
SUMMARY_PATH = BASE_DIR / "reports" / "evaluation_summary.json"
FIGURES_DIR = BASE_DIR / "reports" / "figures"

EMOTION_EMOJI = {
    "angry": "😠",
    "boredom": "😑",
    "disgust": "🤢",
    "fearful": "😨",
    "happy": "😄",
    "sad": "😢",
    "neutral": "😐",
}

st.set_page_config(
    page_title="Speech Emotion Recognition — CodeAlpha Task 2",
    page_icon="🎙️",
    layout="wide",
)


@st.cache_resource
def cached_checkpoint():
    return load_checkpoint(DEFAULT_MODEL_PATH)


@st.cache_data
def cached_summary():
    if SUMMARY_PATH.exists():
        with open(SUMMARY_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


@st.cache_data
def cached_comparison():
    if COMPARISON_PATH.exists():
        return pd.read_csv(COMPARISON_PATH)
    return pd.DataFrame()


@st.cache_data
def cached_metadata():
    if METADATA_PATH.exists():
        return pd.read_csv(METADATA_PATH)
    return pd.DataFrame()


def render_signal_plots(wav_path: Path) -> None:
    """Plot waveform, Log-Mel spectrogram, and MFCC heatmap for an audio clip."""
    audio, sr = load_wav(wav_path)
    feats = extract_speech_features(audio, sr=sr)
    t_axis = np.linspace(0, len(audio) / sr, len(audio))

    fig, axes = plt.subplots(1, 3, figsize=(15, 3.6))
    axes[0].plot(t_axis, audio, color="#2c3e50", lw=0.8)
    axes[0].set_title("Normalized Waveform")
    axes[0].set_xlabel("Time (s)")
    axes[0].set_ylabel("Amplitude")

    im1 = axes[1].imshow(feats["log_mel"], aspect="auto", origin="lower", cmap="magma")
    axes[1].set_title("Log-Mel Spectrogram (64 bands)")
    axes[1].set_xlabel("Frame")
    axes[1].set_ylabel("Mel Band")
    fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

    im2 = axes[2].imshow(feats["mfcc"][:20], aspect="auto", origin="lower", cmap="coolwarm")
    axes[2].set_title("First 20 MFCC Coefficients")
    axes[2].set_xlabel("Frame")
    axes[2].set_ylabel("MFCC Index")
    fig.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)

    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def main() -> None:
    st.title("🎙️ Speech Emotion Recognition — CodeAlpha ML Task 2")
    st.caption(
        "Recognizes human emotions from speech audio using MFCCs, Delta/Delta-Delta MFCCs, "
        "acoustic prosody features, and PyTorch deep learning (1D CNN, BiLSTM + Attention, CNN-BiLSTM Hybrid)."
    )

    if not DEFAULT_MODEL_PATH.exists():
        st.error(
            "Model checkpoint not found. Run `python src/download_data.py` and `python src/train_evaluate.py` first."
        )
        return

    bundle = cached_checkpoint()
    summary = cached_summary()

    tab_live, tab_models, tab_eda = st.tabs(
        ["🎧 Live Speech Emotion Predictor", "🧠 Deep Learning Model Comparison", "📊 Dataset & Audio Features"]
    )

    with tab_live:
        st.subheader("Analyze a Speech Recording (.wav)")
        col_left, col_right = st.columns([1, 1])

        sample_files = sorted(SAMPLES_DIR.glob("*.wav")) if SAMPLES_DIR.exists() else []
        selected_wav: Path | None = None
        temp_file_path: Path | None = None

        with col_left:
            uploaded = st.file_uploader("Upload a `.wav` speech clip", type=["wav"])
            if uploaded is not None:
                with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
                    tmp.write(uploaded.read())
                    temp_file_path = Path(tmp.name)
                selected_wav = temp_file_path
            elif sample_files:
                sample_names = [f.name for f in sample_files]
                chosen = st.selectbox("Or choose an included EMO-DB sample clip:", sample_names)
                selected_wav = SAMPLES_DIR / chosen

        if selected_wav is not None and selected_wav.exists():
            with col_left:
                st.audio(str(selected_wav), format="audio/wav")

            result = predict_audio(selected_wav, model_bundle=bundle)
            pred_emotion = result["predicted_emotion"]
            emoji = EMOTION_EMOJI.get(pred_emotion, "🎙️")

            with col_right:
                m1, m2, m3 = st.columns(3)
                m1.metric("Predicted Emotion", f"{emoji} {pred_emotion.title()}")
                m2.metric("Confidence", f"{result['confidence']:.1%}")
                m3.metric("Model", result["model_used"])

                prob_df = pd.DataFrame(
                    {
                        "Emotion": list(result["probabilities"].keys()),
                        "Probability": list(result["probabilities"].values()),
                    }
                ).set_index("Emotion")
                st.bar_chart(prob_df)

            st.subheader("Extracted Acoustic & MFCC Representation")
            render_signal_plots(selected_wav)

            if temp_file_path is not None and temp_file_path.exists():
                temp_file_path.unlink(missing_ok=True)
        else:
            st.info("Upload a `.wav` file or select a sample clip to run emotion prediction.")

    with tab_models:
        st.subheader("Deep Learning Architecture Comparison (Held-Out Test Set)")
        if summary:
            st.info(f"Winning Architecture: **{summary.get('best_model')}**")

        comp_df = cached_comparison()
        if not comp_df.empty:
            st.dataframe(comp_df, use_container_width=True)

        c1, c2 = st.columns(2)
        with c1:
            if (FIGURES_DIR / "03_training_curves.png").exists():
                st.image(str(FIGURES_DIR / "03_training_curves.png"), caption="Training & Validation Curves")
        with c2:
            if (FIGURES_DIR / "05_roc_curves.png").exists():
                st.image(str(FIGURES_DIR / "05_roc_curves.png"), caption="One-vs-Rest ROC Curves")

        if (FIGURES_DIR / "04_confusion_matrices.png").exists():
            st.image(str(FIGURES_DIR / "04_confusion_matrices.png"), caption="Test Confusion Matrices")

    with tab_eda:
        st.subheader("Berlin EMO-DB Dataset Overview")
        meta = cached_metadata()
        if not meta.empty:
            c1, c2, c3 = st.columns(3)
            c1.metric("Total Utterances", len(meta))
            c2.metric("Speakers", meta["speaker_id"].nunique())
            c3.metric("Emotion Classes", meta["emotion"].nunique())
            st.dataframe(meta.drop(columns=["file_path"], errors="ignore").head(20), use_container_width=True)
        if (FIGURES_DIR / "01_eda_emotion_distribution.png").exists():
            st.image(str(FIGURES_DIR / "01_eda_emotion_distribution.png"), caption="Emotion Distribution")
        if (FIGURES_DIR / "02_audio_signal_examples.png").exists():
            st.image(str(FIGURES_DIR / "02_audio_signal_examples.png"), caption="Waveform, Log-Mel & MFCC Comparison")


if __name__ == "__main__":
    main()
