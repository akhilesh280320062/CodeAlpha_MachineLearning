# CodeAlpha Machine Learning — Task 3: Handwritten Character & Word Recognition

An end-to-end image processing and deep learning pipeline for **handwritten character recognition** (47-class EMNIST Balanced: digits `0–9`, uppercase `A–Z`, and distinct lowercase `a–t`) and **sequence modeling extension** to full words and multi-word phrases using **CRNN (CNN + BiLSTM + CTC)**.

---

## Project Objectives (Task 3)

- **Dataset:** **EMNIST Balanced** (`112,800` training / `18,800` official test images, `47` character classes, orientation-corrected to upright reading order) fetched via `src/download_data.py`.
- **Image Processing (`src/image_processing.py`):**
  - Auto-polarity inversion (supports both dark-on-white paper scans and white-on-black EMNIST digits), Otsu binarization, tight foreground cropping, `20×20` aspect-preserving resize inside `28×28`, and center-of-mass alignment.
  - Connected-component character segmentation (`segment_word_characters`) and normalized strip preparation (`32×256`) for full words/phrases.
- **Deep Learning Models (`src/models.py`):**
  - `BaselineCNN` — 2-layer CNN benchmark.
  - `CharResCNN` — 3-stage Residual CNN with BatchNorm, GELU, spatial dropout, and Global Avg+Max pooling.
  - `HandwrittenCRNN` — Convolutional Recurrent Neural Network (CNN backbone + 2-layer BiLSTM + CTC Loss) extendable to full words and multi-word phrases without manual character segmentation.

---

## Observed Training Progress

- **`Baseline CNN` (evaluated on all `18,800` EMNIST Balanced test images):**
  - Validation Accuracy (Epoch 9/10): `86.72%`
  - **Test Top-1 Accuracy:** `86.52%` | **Test Top-3 Accuracy:** `98.30%` | **Macro F1:** `0.8637`
- **`Residual CNN (CharResCNN)` (trained through Epoch 9/10 before early stop):**
  - Reached **`89.83%` Validation Accuracy** at Epoch 9/10.
- Run `python src/train_evaluate.py` to complete the full `BaselineCNN`, `CharResCNN`, and `HandwrittenCRNN` training run and generate `models/best_char_cnn.pt`, `models/best_word_crnn.pt`, and evaluation figures.

---

## Project Structure

```text
CodeAlpha_Question3/
├── app.py                              # Interactive Streamlit OCR app (Single Char + Word CRNN)
├── requirements.txt
├── README.md
├── samples/chars/                      # 12 upright EMNIST test character PNGs
├── reports/figures/
│   └── 01_emnist_samples.png           # Upright 47-class EMNIST sample grid
├── src/
│   ├── download_data.py                # Downloads & caches EMNIST Balanced upright
│   ├── image_processing.py             # Otsu thresholding, CoM alignment, segmentation, word strips
│   ├── models.py                       # BaselineCNN, CharResCNN, HandwrittenCRNN
│   ├── train_evaluate.py               # Full CNN + CRNN training & evaluation pipeline
│   └── predict.py                      # Single-character & word/phrase inference CLI
└── tests/
    └── test_pipeline.py                # Unit tests for preprocessing, model shapes & inference
```

---

## How to Run

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
2. **Download EMNIST Balanced & train CNN + CRNN models:**
   ```bash
   python src/download_data.py
   python src/train_evaluate.py
   ```
3. **Run inference CLI:**
   ```bash
   python src/predict.py --mode demo
   python src/predict.py --mode char --image samples/chars/upper_A.png
   python src/predict.py --mode word --image path/to/word.png
   ```
4. **Launch the interactive Streamlit web app:**
   ```bash
   streamlit run app.py
   ```
5. **Run unit tests:**
   ```bash
   python -m unittest discover -s tests -v
   ```
