# CodeAlpha Machine Learning Internship

Complete implementations for the **CodeAlpha Machine Learning** internship tasks, featuring end-to-end data pipelines, domain/signal/image feature engineering, model comparison, evaluation artifacts, unit tests, and interactive Streamlit demos.

---

## Completed Tasks

| Folder | Task | Approach & Models | Key Results |
|---|---|---|---|
| [CodeAlpha_Question1](./CodeAlpha_Question1) | **Task 1: Credit Scoring Model** | Domain financial-history feature engineering (`CreditFeatureEngineer`) + `GridSearchCV` across Logistic Regression, Decision Tree, Random Forest, XGBoost on German Credit (`1,000` records) | **Random Forest**: `0.7901` Test ROC-AUC, `0.8949` PR-AUC, `76.0%` Accuracy, `0.8322` F1 |
| [CodeAlpha_Question2](./CodeAlpha_Question2) | **Task 2: Emotion Recognition from Speech** | 40 MFCCs + Delta + Delta-Delta + acoustic prosody (`124×131` tensors), training augmentation & SpecAugment + PyTorch `1D CNN`, `BiLSTM + Attention`, `CNN-BiLSTM` on EMO-DB (`535` utterances, 7 emotions) | **CNN (1D Temporal)**: `86.42%` Test Accuracy, `0.8554` Macro F1, `0.9653` Macro ROC-AUC |
| [CodeAlpha_Question3](./CodeAlpha_Question3) | **Task 3: Handwritten Character Recognition** | Otsu thresholding, CoM alignment, connected-component segmentation + `BaselineCNN`, `CharResCNN`, and `HandwrittenCRNN` (CNN + BiLSTM + CTC) for EMNIST Balanced (`47` classes) & full words/phrases | **Baseline CNN**: `86.52%` Test Top-1 (`98.30%` Top-3) on `18,800` test chars; **CharResCNN**: `89.83%` Val Acc (run `train_evaluate.py` to export checkpoints) |

---

## Quick Start

Navigate into any task folder and run its Streamlit demo or tests:

```bash
cd CodeAlpha_Question1   # or CodeAlpha_Question2 / CodeAlpha_Question3
pip install -r requirements.txt
python -m unittest discover -s tests -v
streamlit run app.py
```
