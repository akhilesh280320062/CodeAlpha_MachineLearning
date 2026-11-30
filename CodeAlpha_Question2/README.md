# CodeAlpha Machine Learning — Task 2: Emotion Recognition from Speech

An end-to-end deep learning and speech signal processing pipeline that classifies human emotions (**angry, boredom, disgust, fearful, happy, sad, neutral**) directly from raw `.wav` speech audio.

---

## Project Objectives (Task 2)

- **Objective:** Recognize human emotions from speech audio.
- **Signal Processing & Feature Extraction (`src/audio_features.py`):**
  - Resampling to `22,050 Hz`, silence trimming (`top_db=28`), peak normalization, and `3.0s` framing (`130` frames).
  - **40 MFCCs** (Mel-Frequency Cepstral Coefficients) + **40 Delta (1st derivative)** + **40 Delta-Delta (2nd derivative)** + **4 acoustic prosody features** (RMS Energy, Zero-Crossing Rate, Spectral Centroid, Spectral Rolloff) = **`124` features × `130` time frames**.
  - Training-only waveform augmentation (`2x` augmented copies via time-shift, subtle noise, and speed/pitch perturbation) + **SpecAugment** masking during training.
- **Deep Learning Architectures Compared (`src/models.py`):**
  - `CNN (1D Temporal)` — multi-scale temporal convolutions with BatchNorm, GELU, and dual Global Avg + Max pooling.
  - `BiLSTM + Attention` — 2-layer Bidirectional LSTM with learnable Temporal Attention Pooling.
  - `CNN-BiLSTM Hybrid` — convolutional spectral frontend feeding a 2-layer BiLSTM with Temporal Attention Pooling.

---

## Dataset

- **Source:** Berlin Database of Emotional Speech (**EMO-DB**), fetched automatically by `src/download_data.py`.
- **Size:** `535` studio speech recordings across `10` speakers (`7` emotion classes).
- **Split (Stratified 70 / 15 / 15):**
  - Train: `374` original utterances (`1,122` tensors after 2× training-only waveform augmentation)
  - Validation: `80` untouched utterances
  - Test: `81` untouched utterances
  - Feature standardization (`mean`, `std`) is computed strictly on the training split.

---

## Model Results (Held-Out Test Set, `n = 81`)

| Model | Best Val Accuracy | Test Accuracy | Macro F1 | Weighted Precision | Weighted Recall | Weighted F1 | Macro ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| **CNN (1D Temporal)** | **0.8125** | **0.8642** | **0.8554** | **0.8877** | **0.8642** | **0.8565** | **0.9653** |
| CNN-BiLSTM Hybrid | 0.7750 | 0.7778 | 0.7836 | 0.7877 | 0.7778 | 0.7783 | 0.9375 |
| BiLSTM + Attention | 0.8000 | 0.7531 | 0.7627 | 0.7583 | 0.7531 | 0.7489 | 0.9527 |

- **Winning Model:** **CNN (1D Temporal)** saved at `models/best_emotion_model.pt` (`86.42%` test accuracy, `0.9653` macro ROC-AUC).

---

## Project Structure

```text
CodeAlpha_Question2/
├── app.py                              # Interactive Streamlit audio demo & dashboard
├── requirements.txt
├── README.md
├── data/
│   └── emodb_metadata.csv              # Parsed EMO-DB index (535 utterances)
├── samples/                            # 7 representative .wav clips (1 per emotion)
├── models/
│   └── best_emotion_model.pt           # Best PyTorch checkpoint + normalization stats
├── reports/
│   ├── evaluation_summary.json
│   ├── model_comparison.csv
│   └── figures/
│       ├── 01_eda_emotion_distribution.png
│       ├── 02_audio_signal_examples.png
│       ├── 03_training_curves.png
│       ├── 04_confusion_matrices.png
│       └── 05_roc_curves.png
├── src/
│   ├── download_data.py                # Downloads & indexes EMO-DB
│   ├── audio_features.py               # MFCC, Delta, Delta-Delta & prosody extraction
│   ├── models.py                       # 1D CNN, BiLSTM + Attention, CNN-BiLSTM
│   ├── train_evaluate.py               # Training, evaluation & plotting pipeline
│   └── predict.py                      # CLI & Python inference utility
└── tests/
    └── test_pipeline.py                # Unit tests
```

---

## How to Run

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
2. **Download dataset & train all models:**
   ```bash
   python src/download_data.py
   python src/train_evaluate.py
   ```
3. **Predict on included sample clips or a custom `.wav` file:**
   ```bash
   python src/predict.py
   python src/predict.py --wav samples/angry_03a01Wa.wav
   ```
4. **Launch the interactive Streamlit web app:**
   ```bash
   streamlit run app.py
   ```
5. **Run automated tests:**
   ```bash
   python -m unittest discover -s tests -v
   ```
