# CodeAlpha Machine Learning — Task 1: Credit Scoring Model

An end-to-end machine learning solution that predicts an individual's **creditworthiness** (`good` vs. `bad` credit risk) from financial history, loan terms, and engineered debt-burden indicators.

---

## Project Objectives (Task 1)

- **Objective:** Predict an individual's creditworthiness using past financial data.
- **Classification Algorithms Compared:**
  - Logistic Regression
  - Decision Tree Classifier
  - Random Forest Classifier
  - XGBoost Classifier
- **Key Features Implemented:**
  - Domain-driven **feature engineering** from financial history (`CreditFeatureEngineer` inside a leak-free `scikit-learn` `Pipeline`).
  - Stratified 5-fold cross-validation hyperparameter tuning (`GridSearchCV` optimizing ROC-AUC).
  - Full evaluation using **Accuracy, Precision, Recall, F1-Score, ROC-AUC, PR-AUC**, confusion matrices, feature importances, and leak-free out-of-fold threshold analysis.
  - CLI inference script (`src/predict.py`) and interactive **Streamlit** dashboard (`app.py`).

---

## Dataset

- **Source:** Statlog German Credit Dataset (`credit-g` v1 via OpenML, cached locally at `data/german_credit.csv`).
- **Size:** `1,000` records × `20` input features + `1` target column (`class`).
- **Class Distribution:** `700` Creditworthy (`good`, mapped to `1`) and `300` High Risk (`bad`, mapped to `0`).
- **Split:** Stratified `80/20` train/test split (`800` train / `200` test, `random_state=42`).

---

## Feature Engineering (`src/features.py`)

`CreditFeatureEngineer` enriches raw financial attributes inside the pipeline (no data leakage):

| Engineered Feature | Formula / Logic | Financial Intuition |
|---|---|---|
| `monthly_payment_estimate` | `credit_amount / duration` | Estimated monthly repayment obligation |
| `log_credit_amount` | `log1p(credit_amount)` | Compresses right-skewed loan amounts |
| `credit_per_existing_loan` | `credit_amount / (existing_credits + 1)` | Loan exposure normalized by existing accounts |
| `credit_per_dependent` | `credit_amount / num_dependents` | Debt load relative to household dependents |
| `installment_duration_product` | `installment_commitment * duration` | Cumulative repayment burden over the loan term |
| `checking_liquidity_score` | Ordinal score from `checking_status` | Captures account liquidity / overdraft risk |
| `savings_tier_score` | Ordinal score from `savings_status` | Measures liquid cash buffer |
| `employment_stability_score` | Ordinal score from `employment` | Measures job tenure stability |
| `asset_backing_score` | Ordinal score from `property_magnitude` | Captures collateral strength |
| `financial_stability_index` | Sum of the 4 stability/liquidity scores (0–12) | Composite borrower financial health score |
| `has_external_debt` | `1` if `other_payment_plans != 'none'` | Flags concurrent bank/store payment plans |
| `is_homeowner` | `1` if `housing == 'own'` | Housing stability indicator |
| `high_debt_burden_flag` | `1` if `installment_commitment >= 4` and `duration >= 24` | Flags high monthly strain over long terms |
| `age_bracket` | Binned `<25`, `25-34`, `35-49`, `50+` | Captures non-linear borrower life-stage risk |

---

## Model Results (20% Held-Out Test Set, `n = 200`)

All models were tuned via 5-fold Stratified Cross-Validation (`scoring='roc_auc'`). Default decision threshold `0.50`:

| Model | 5-Fold CV ROC-AUC | Test ROC-AUC | Test PR-AUC | Accuracy | Precision (`good`) | Recall (`good`) | F1-Score (`good`) | High-Risk Recall (`bad`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Random Forest** | **0.8044** | **0.7901** | **0.8949** | **0.7600** | **0.8151** | 0.8500 | 0.8322 | **0.5500** |
| Logistic Regression | 0.7950 | 0.7769 | 0.8774 | 0.7500 | 0.8041 | 0.8500 | 0.8264 | 0.5167 |
| XGBoost | 0.8035 | 0.7676 | 0.8767 | 0.7400 | 0.7933 | 0.8500 | 0.8207 | 0.4833 |
| Decision Tree | 0.7663 | 0.7410 | 0.8389 | 0.7500 | 0.7647 | **0.9286** | **0.8387** | 0.3333 |

- **Selected Best Model:** **Random Forest** (`n_estimators=150`, `min_samples_leaf=2`, `max_depth=None`, `class_weight='balanced'`), achieving the highest Test ROC-AUC (`0.7901`), Test PR-AUC (`0.8949`), Accuracy (`0.7600`), and High-Risk Recall (`0.5500`).
- **Top Predictive Features:** `financial_stability_index`, `monthly_payment_estimate`, `checking_liquidity_score`, `credit_per_dependent`, `credit_per_existing_loan`, and `installment_duration_product` — demonstrating that the engineered financial features ranked above raw features.
- **Threshold Trade-off Note:** Using 5-fold out-of-fold probabilities on the training set, maximizing `F1 (good)` lowers the threshold to `0.42` (Test `F1 = 0.8431`, `Recall = 0.9214`), which reduces High-Risk (`bad`) recall to `0.3833`. In lending, false approvals are costlier than false rejections, so `0.50` (or a higher threshold such as `0.55–0.60`) provides stronger default risk protection.

---

## Project Structure

```text
CodeAlpha_Question1/
├── app.py                              # Interactive Streamlit web dashboard
├── requirements.txt                    # Python dependencies
├── README.md                           # Project documentation
├── data/
│   └── german_credit.csv               # Cached Statlog German Credit dataset (1,000 rows)
├── models/
│   └── best_credit_scoring_model.joblib # Serialized best Random Forest pipeline
├── reports/
│   ├── evaluation_summary.json         # Full metrics, classification reports, & top features
│   ├── model_comparison.csv            # Model benchmark table
│   └── figures/
│       ├── 01_eda_overview.png
│       ├── 02_roc_curves.png
│       ├── 03_pr_curves.png
│       ├── 04_confusion_matrices.png
│       ├── 05_feature_importance.png
│       └── 06_threshold_analysis.png
├── src/
│   ├── download_data.py                # Dataset downloader
│   ├── features.py                     # CreditFeatureEngineer transformer
│   ├── train_evaluate.py               # Training, tuning, evaluation & plotting pipeline
│   └── predict.py                      # Single-applicant & batch CSV scoring CLI
└── tests/
    └── test_pipeline.py                # Automated unit tests
```

---

## How to Run

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
2. **Train & evaluate all models (regenerates model & charts):**
   ```bash
   python src/train_evaluate.py
   ```
3. **Run sample predictions or batch-score a CSV:**
   ```bash
   python src/predict.py
   python src/predict.py --input path/to/applicants.csv --output predictions.csv --threshold 0.50
   ```
4. **Launch the interactive Streamlit web app:**
   ```bash
   streamlit run app.py
   ```
5. **Run unit tests:**
   ```bash
   python -m unittest discover -s tests -v
   ```
