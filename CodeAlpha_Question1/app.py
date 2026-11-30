"""Interactive Streamlit web application for the CodeAlpha Credit Scoring Model."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from features import CreditFeatureEngineer  # noqa: E402
from predict import (  # noqa: E402
    DEFAULT_MODEL_PATH,
    DEFAULT_SUMMARY_PATH,
    SAMPLE_APPLICANTS,
    get_default_threshold,
    load_model,
    predict_applicant,
)

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "german_credit.csv"
COMPARISON_PATH = BASE_DIR / "reports" / "model_comparison.csv"
FIGURES_DIR = BASE_DIR / "reports" / "figures"

st.set_page_config(
    page_title="Credit Scoring Model — CodeAlpha Task 1",
    page_icon="💳",
    layout="wide",
)


@st.cache_resource
def cached_model():
    return load_model(DEFAULT_MODEL_PATH)


@st.cache_data
def cached_summary():
    if DEFAULT_SUMMARY_PATH.exists():
        with open(DEFAULT_SUMMARY_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


@st.cache_data
def cached_comparison():
    if COMPARISON_PATH.exists():
        return pd.read_csv(COMPARISON_PATH)
    return pd.DataFrame()


@st.cache_data
def cached_dataset():
    if DATA_PATH.exists():
        return pd.read_csv(DATA_PATH)
    return pd.DataFrame()


def main() -> None:
    st.title("💳 Credit Scoring Model — CodeAlpha ML Task 1")
    st.caption(
        "Predicts individual creditworthiness using financial history, engineered debt ratios, "
        "and tuned classification pipelines (Logistic Regression, Decision Tree, Random Forest, XGBoost)."
    )

    if not DEFAULT_MODEL_PATH.exists():
        st.error(
            "Trained model not found. Run `python src/train_evaluate.py` first to train models and generate reports."
        )
        return

    model = cached_model()
    summary = cached_summary()
    default_threshold = get_default_threshold()

    tab_predict, tab_models, tab_eda = st.tabs(
        ["🔍 Live Credit Assessment", "📊 Model Evaluation & Comparison", "📈 Dataset & EDA"]
    )

    with tab_predict:
        st.subheader("Applicant Financial Profile")

        preset_col1, preset_col2, preset_col3 = st.columns([1, 1, 2])
        if "preset" not in st.session_state:
            st.session_state["preset"] = SAMPLE_APPLICANTS["low_risk_profile"]

        with preset_col1:
            if st.button("Load Low-Risk Preset", use_container_width=True):
                st.session_state["preset"] = SAMPLE_APPLICANTS["low_risk_profile"]
        with preset_col2:
            if st.button("Load High-Risk Preset", use_container_width=True):
                st.session_state["preset"] = SAMPLE_APPLICANTS["high_risk_profile"]
        with preset_col3:
            threshold = st.slider(
                "Decision Threshold (P(Creditworthy) >= threshold)",
                min_value=0.20,
                max_value=0.85,
                value=float(default_threshold),
                step=0.01,
            )

        preset = st.session_state["preset"]

        with st.form("applicant_form"):
            c1, c2, c3 = st.columns(3)

            with c1:
                checking_options = ["<0", "0<=X<200", ">=200", "no checking"]
                checking_status = st.selectbox(
                    "Checking Account Status",
                    checking_options,
                    index=checking_options.index(preset["checking_status"]),
                )
                credit_history_options = [
                    "critical/other existing credit",
                    "existing paid",
                    "delayed previously",
                    "no credits/all paid",
                    "all paid",
                ]
                credit_history = st.selectbox(
                    "Credit History",
                    credit_history_options,
                    index=credit_history_options.index(preset["credit_history"]),
                )
                savings_options = ["<100", "100<=X<500", "500<=X<1000", ">=1000", "no known savings"]
                savings_status = st.selectbox(
                    "Savings Status",
                    savings_options,
                    index=savings_options.index(preset["savings_status"]),
                )
                employment_options = ["unemployed", "<1", "1<=X<4", "4<=X<7", ">=7"]
                employment = st.selectbox(
                    "Employment Duration (Years)",
                    employment_options,
                    index=employment_options.index(preset["employment"]),
                )
                purpose_options = [
                    "radio/tv",
                    "education",
                    "furniture/equipment",
                    "new car",
                    "used car",
                    "business",
                    "domestic appliance",
                    "repairs",
                    "other",
                    "retraining",
                ]
                purpose = st.selectbox(
                    "Loan Purpose",
                    purpose_options,
                    index=purpose_options.index(preset["purpose"]),
                )
                other_plans_options = ["none", "bank", "stores"]
                other_payment_plans = st.selectbox(
                    "Other Payment Plans",
                    other_plans_options,
                    index=other_plans_options.index(preset["other_payment_plans"]),
                )

            with c2:
                credit_amount = st.number_input(
                    "Credit Amount (DM)", min_value=250, max_value=25000, value=int(preset["credit_amount"]), step=100
                )
                duration = st.slider(
                    "Loan Duration (Months)", min_value=4, max_value=72, value=int(preset["duration"])
                )
                installment_commitment = st.slider(
                    "Installment Rate (% of disposable income tier 1-4)",
                    min_value=1,
                    max_value=4,
                    value=int(preset["installment_commitment"]),
                )
                existing_credits = st.number_input(
                    "Existing Credits at Bank", min_value=1, max_value=6, value=int(preset["existing_credits"])
                )
                residence_since = st.slider(
                    "Years at Current Residence (1-4)", min_value=1, max_value=4, value=int(preset["residence_since"])
                )
                age = st.number_input("Age (Years)", min_value=18, max_value=85, value=int(preset["age"]))
                num_dependents = st.number_input(
                    "Number of Dependents", min_value=1, max_value=4, value=int(preset["num_dependents"])
                )

            with c3:
                housing_options = ["own", "rent", "for free"]
                housing = st.selectbox("Housing", housing_options, index=housing_options.index(preset["housing"]))
                property_options = ["real estate", "life insurance", "car", "no known property"]
                property_magnitude = st.selectbox(
                    "Property / Collateral",
                    property_options,
                    index=property_options.index(preset["property_magnitude"]),
                )
                job_options = [
                    "skilled",
                    "unskilled resident",
                    "high qualif/self emp/mgmt",
                    "unemp/unskilled non res",
                ]
                job = st.selectbox("Job Category", job_options, index=job_options.index(preset["job"]))
                personal_options = ["male single", "female div/dep/mar", "male div/sep", "male mar/wid"]
                personal_status = st.selectbox(
                    "Personal Status",
                    personal_options,
                    index=personal_options.index(preset["personal_status"]),
                )
                parties_options = ["none", "guarantor", "co applicant"]
                other_parties = st.selectbox(
                    "Other Debtors / Guarantors",
                    parties_options,
                    index=parties_options.index(preset["other_parties"]),
                )
                tel_options = ["yes", "none"]
                own_telephone = st.selectbox(
                    "Registered Telephone", tel_options, index=tel_options.index(preset["own_telephone"])
                )
                fw_options = ["yes", "no"]
                foreign_worker = st.selectbox(
                    "Foreign Worker", fw_options, index=fw_options.index(preset["foreign_worker"])
                )

            submitted = st.form_submit_button("Evaluate Creditworthiness", type="primary", use_container_width=True)

        applicant_payload = {
            "checking_status": checking_status,
            "duration": duration,
            "credit_history": credit_history,
            "purpose": purpose,
            "credit_amount": credit_amount,
            "savings_status": savings_status,
            "employment": employment,
            "installment_commitment": installment_commitment,
            "personal_status": personal_status,
            "other_parties": other_parties,
            "residence_since": residence_since,
            "property_magnitude": property_magnitude,
            "age": age,
            "other_payment_plans": other_payment_plans,
            "housing": housing,
            "existing_credits": existing_credits,
            "job": job,
            "num_dependents": num_dependents,
            "own_telephone": own_telephone,
            "foreign_worker": foreign_worker,
        }

        if submitted or True:
            result = predict_applicant(applicant_payload, model=model, threshold=threshold)
            engineered = CreditFeatureEngineer().transform(pd.DataFrame([applicant_payload])).iloc[0]

            st.divider()
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Prediction", result["prediction"])
            m2.metric("Creditworthy Probability", f"{result['creditworthiness_probability']:.1%}")
            m3.metric("Default Risk Probability", f"{result['default_risk_probability']:.1%}")
            m4.metric("Risk Tier", result["risk_tier"])

            with st.expander("View Engineered Financial-History Features for This Applicant"):
                eng_cols = {
                    "Monthly Payment Estimate": round(float(engineered["monthly_payment_estimate"]), 2),
                    "Financial Stability Index (0-12)": int(engineered["financial_stability_index"]),
                    "Credit per Existing Loan": round(float(engineered["credit_per_existing_loan"]), 2),
                    "Credit per Dependent": round(float(engineered["credit_per_dependent"]), 2),
                    "Installment x Duration Load": int(engineered["installment_duration_product"]),
                    "Has External Debt": bool(engineered["has_external_debt"]),
                    "High Debt Burden Flag": bool(engineered["high_debt_burden_flag"]),
                    "Age Bracket": engineered["age_bracket"],
                }
                st.json(eng_cols)

    with tab_models:
        st.subheader("Model Performance Comparison (5-Fold Tuned Models on 20% Test Set)")
        if summary:
            st.info(
                f"Winning Model: **{summary.get('best_model')}** | "
                f"CV-Tuned Threshold: **{default_threshold:.3f}**"
            )
        comp_df = cached_comparison()
        if not comp_df.empty:
            st.dataframe(comp_df.drop(columns=["Best_Params"], errors="ignore"), use_container_width=True)

        fig_col1, fig_col2 = st.columns(2)
        with fig_col1:
            if (FIGURES_DIR / "02_roc_curves.png").exists():
                st.image(str(FIGURES_DIR / "02_roc_curves.png"), caption="ROC Curves")
            if (FIGURES_DIR / "04_confusion_matrices.png").exists():
                st.image(str(FIGURES_DIR / "04_confusion_matrices.png"), caption="Confusion Matrices")
        with fig_col2:
            if (FIGURES_DIR / "03_pr_curves.png").exists():
                st.image(str(FIGURES_DIR / "03_pr_curves.png"), caption="Precision-Recall Curves")
            if (FIGURES_DIR / "05_feature_importance.png").exists():
                st.image(str(FIGURES_DIR / "05_feature_importance.png"), caption="Top 15 Features")

        if (FIGURES_DIR / "06_threshold_analysis.png").exists():
            st.image(str(FIGURES_DIR / "06_threshold_analysis.png"), caption="Threshold Sensitivity (5-Fold OOF CV)")

    with tab_eda:
        st.subheader("Statlog German Credit Dataset Overview")
        df = cached_dataset()
        if not df.empty:
            c1, c2, c3 = st.columns(3)
            c1.metric("Total Records", len(df))
            c2.metric("Features", df.shape[1] - 1)
            c3.metric("Creditworthy Share", f"{(df['class'] == 'good').mean():.1%}")
            st.dataframe(df.head(20), use_container_width=True)
        if (FIGURES_DIR / "01_eda_overview.png").exists():
            st.image(str(FIGURES_DIR / "01_eda_overview.png"), caption="Exploratory Data Analysis")


if __name__ == "__main__":
    main()
