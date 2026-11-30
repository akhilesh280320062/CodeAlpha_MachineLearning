"""Interactive Streamlit web application for Handwritten Character & Word Recognition."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image

SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from predict import (  # noqa: E402
    DEFAULT_CHAR_MODEL_PATH,
    DEFAULT_CRNN_MODEL_PATH,
    SAMPLES_DIR,
    load_char_checkpoint,
    load_crnn_checkpoint,
    predict_character,
    predict_word,
)

BASE_DIR = Path(__file__).resolve().parent
CHAR_COMP_PATH = BASE_DIR / "reports" / "char_model_comparison.csv"
SUMMARY_PATH = BASE_DIR / "reports" / "evaluation_summary.json"
FIGURES_DIR = BASE_DIR / "reports" / "figures"

st.set_page_config(
    page_title="Handwritten Character Recognition — CodeAlpha Task 3",
    page_icon="✍️",
    layout="wide",
)


@st.cache_resource
def cached_char_model():
    return load_char_checkpoint(DEFAULT_CHAR_MODEL_PATH)


@st.cache_resource
def cached_crnn_model():
    return load_crnn_checkpoint(DEFAULT_CRNN_MODEL_PATH)


@st.cache_data
def cached_summary():
    if SUMMARY_PATH.exists():
        with open(SUMMARY_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


@st.cache_data
def cached_comparison():
    if CHAR_COMP_PATH.exists():
        return pd.read_csv(CHAR_COMP_PATH)
    return pd.DataFrame()


def main() -> None:
    st.title("✍️ Handwritten Character & Word Recognition — CodeAlpha ML Task 3")
    st.caption(
        "Recognizes handwritten digits & alphabets (EMNIST Balanced, 47 classes) with Convolutional Neural Networks "
        "and extends to full words/phrases via a CRNN (CNN + BiLSTM + CTC) sequence recognizer."
    )

    if not DEFAULT_CHAR_MODEL_PATH.exists() or not DEFAULT_CRNN_MODEL_PATH.exists():
        st.error("Trained checkpoints not found. Run `python src/train_evaluate.py` first.")
        return

    char_bundle = cached_char_model()
    crnn_bundle = cached_crnn_model()
    summary = cached_summary()

    tab_char, tab_word, tab_eval = st.tabs(
        ["🔤 Single Character OCR (CNN)", "📝 Word & Sentence OCR (CRNN + CTC)", "📊 Model Evaluation & EMNIST"]
    )

    with tab_char:
        st.subheader("Single Handwritten Character Prediction (0–9, A–Z, a–z)")
        c1, c2 = st.columns([1, 1.3])
        char_samples = sorted((SAMPLES_DIR / "chars").glob("*.png")) if (SAMPLES_DIR / "chars").exists() else []

        selected_img: Image.Image | None = None
        with c1:
            uploaded = st.file_uploader("Upload a character image (.png / .jpg)", type=["png", "jpg", "jpeg"], key="char_up")
            if uploaded is not None:
                selected_img = Image.open(uploaded)
            elif char_samples:
                chosen = st.selectbox("Or select an EMNIST test character sample:", [p.name for p in char_samples])
                selected_img = Image.open(SAMPLES_DIR / "chars" / chosen)

            if selected_img is not None:
                st.image(selected_img, caption="Input Image", width=180)

        if selected_img is not None:
            res = predict_character(selected_img, char_bundle=char_bundle)
            with c2:
                m1, m2, m3 = st.columns(3)
                m1.metric("Predicted Character", f"'{res['predicted_character']}'")
                m2.metric("Confidence", f"{res['confidence']:.1%}")
                m3.metric("Model", res["model_used"])

                st.image(res["preprocessed_image"], caption="Preprocessed 28×28 Center-of-Mass Normalized Tensor", width=150)
                st.write("**Top-3 Predictions:**")
                st.dataframe(pd.DataFrame(res["top_3"]), use_container_width=True)

    with tab_word:
        st.subheader("Full Word & Phrase Recognition (CRNN Sequence Modeling + Connected-Component Segmentation)")
        w1, w2 = st.columns([1, 1.3])
        word_samples = sorted((SAMPLES_DIR / "words").glob("*.png")) if (SAMPLES_DIR / "words").exists() else []

        word_img: Image.Image | None = None
        with w1:
            uploaded_w = st.file_uploader("Upload a handwritten word/phrase image (.png / .jpg)", type=["png", "jpg", "jpeg"], key="word_up")
            if uploaded_w is not None:
                word_img = Image.open(uploaded_w)
            elif word_samples:
                chosen_w = st.selectbox("Or select a handwritten word/phrase sample:", [p.name for p in word_samples])
                word_img = Image.open(SAMPLES_DIR / "words" / chosen_w)

            if word_img is not None:
                st.image(word_img, caption="Input Word/Phrase Image", use_container_width=True)

        if word_img is not None:
            res_w = predict_word(word_img, crnn_bundle=crnn_bundle, char_bundle=char_bundle)
            with w2:
                m1, m2, m3 = st.columns(3)
                m1.metric("CRNN + CTC Prediction", res_w["crnn_prediction"] or "(empty)")
                m2.metric("Segmented CNN Prediction", res_w["segmented_cnn_prediction"] or "(none)")
                m3.metric("Detected Components", res_w["num_segmented_components"])

                st.image(res_w["preprocessed_strip"], caption="CRNN Normalized Strip (32×256)", use_container_width=True)
                if res_w["segmented_crops"]:
                    st.write("**Connected-Component Segmented Characters (28×28 each):**")
                    cols = st.columns(min(len(res_w["segmented_crops"]), 10))
                    for col, crop in zip(cols, res_w["segmented_crops"][:10]):
                        col.image(crop, width=56)

    with tab_eval:
        st.subheader("CNN & CRNN Evaluation Metrics (Official EMNIST Balanced Test Set, n = 18,800)")
        if summary:
            crnn_info = summary.get("crnn_word_recognition", {})
            st.info(
                f"Best Character Model: **{summary.get('best_char_model')}** | "
                f"CRNN Word/Phrase Char Accuracy: **{crnn_info.get('test_char_accuracy', 0):.2%}** "
                f"(Exact Sequence Acc: **{crnn_info.get('test_sequence_accuracy', 0):.2%}**)"
            )

        comp_df = cached_comparison()
        if not comp_df.empty:
            st.dataframe(comp_df, use_container_width=True)

        c1, c2 = st.columns(2)
        with c1:
            if (FIGURES_DIR / "01_emnist_samples.png").exists():
                st.image(str(FIGURES_DIR / "01_emnist_samples.png"), caption="EMNIST Balanced 47 Classes")
            if (FIGURES_DIR / "03_char_confusion_matrix.png").exists():
                st.image(str(FIGURES_DIR / "03_char_confusion_matrix.png"), caption="47-Class Confusion Matrix & Top Ambiguities")
        with c2:
            if (FIGURES_DIR / "02_cnn_training_curves.png").exists():
                st.image(str(FIGURES_DIR / "02_cnn_training_curves.png"), caption="CNN Training & Validation Curves")
            if (FIGURES_DIR / "04_crnn_training_and_predictions.png").exists():
                st.image(str(FIGURES_DIR / "04_crnn_training_and_predictions.png"), caption="CRNN Sequence Recognition Results")


if __name__ == "__main__":
    main()
