"""Domain-driven feature engineering for the Credit Scoring Model."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

RAW_NUMERIC_FEATURES = [
    "duration",
    "credit_amount",
    "installment_commitment",
    "residence_since",
    "age",
    "existing_credits",
    "num_dependents",
]

RAW_CATEGORICAL_FEATURES = [
    "checking_status",
    "credit_history",
    "purpose",
    "savings_status",
    "employment",
    "personal_status",
    "other_parties",
    "property_magnitude",
    "other_payment_plans",
    "housing",
    "job",
    "own_telephone",
    "foreign_worker",
]

ENGINEERED_NUMERIC_FEATURES = [
    "monthly_payment_estimate",
    "log_credit_amount",
    "credit_per_existing_loan",
    "credit_per_dependent",
    "installment_duration_product",
    "checking_liquidity_score",
    "savings_tier_score",
    "employment_stability_score",
    "asset_backing_score",
    "financial_stability_index",
    "has_external_debt",
    "is_homeowner",
    "high_debt_burden_flag",
]

ENGINEERED_CATEGORICAL_FEATURES = [
    "age_bracket",
]

ALL_NUMERIC_FEATURES = RAW_NUMERIC_FEATURES + ENGINEERED_NUMERIC_FEATURES
ALL_CATEGORICAL_FEATURES = RAW_CATEGORICAL_FEATURES + ENGINEERED_CATEGORICAL_FEATURES

CHECKING_SCORE_MAP = {
    "<0": 0,
    "0<=X<200": 1,
    ">=200": 2,
    "no checking": 3,
}

SAVINGS_SCORE_MAP = {
    "<100": 0,
    "100<=X<500": 1,
    "500<=X<1000": 2,
    "no known savings": 2,
    ">=1000": 3,
}

EMPLOYMENT_SCORE_MAP = {
    "unemployed": 0,
    "<1": 1,
    "1<=X<4": 2,
    "4<=X<7": 3,
    ">=7": 4,
}

PROPERTY_SCORE_MAP = {
    "no known property": 0,
    "life insurance": 1,
    "car": 1,
    "real estate": 2,
}


class CreditFeatureEngineer(BaseEstimator, TransformerMixin):
    """Create financial ratios, debt burden indicators, and stability scores."""

    def fit(self, X: pd.DataFrame, y=None):
        """Stateless transformer; returns self."""
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Return a copy of X enriched with engineered financial-history features."""
        df = X.copy()

        duration = pd.to_numeric(df["duration"], errors="coerce").fillna(12).clip(lower=1)
        credit_amount = pd.to_numeric(df["credit_amount"], errors="coerce").fillna(0).clip(lower=0)
        installment = pd.to_numeric(df["installment_commitment"], errors="coerce").fillna(1).clip(lower=1)
        existing_credits = pd.to_numeric(df["existing_credits"], errors="coerce").fillna(1).clip(lower=0)
        num_dependents = pd.to_numeric(df["num_dependents"], errors="coerce").fillna(1).clip(lower=1)
        age = pd.to_numeric(df["age"], errors="coerce").fillna(30).clip(lower=18)

        # Debt & repayment burden features
        df["monthly_payment_estimate"] = credit_amount / duration
        df["log_credit_amount"] = np.log1p(credit_amount)
        df["credit_per_existing_loan"] = credit_amount / (existing_credits + 1.0)
        df["credit_per_dependent"] = credit_amount / num_dependents
        df["installment_duration_product"] = installment * duration

        # Financial liquidity, savings, employment & asset scores
        df["checking_liquidity_score"] = (
            df["checking_status"].astype(str).map(CHECKING_SCORE_MAP).fillna(1)
        )
        df["savings_tier_score"] = (
            df["savings_status"].astype(str).map(SAVINGS_SCORE_MAP).fillna(1)
        )
        df["employment_stability_score"] = (
            df["employment"].astype(str).map(EMPLOYMENT_SCORE_MAP).fillna(2)
        )
        df["asset_backing_score"] = (
            df["property_magnitude"].astype(str).map(PROPERTY_SCORE_MAP).fillna(1)
        )
        df["financial_stability_index"] = (
            df["checking_liquidity_score"]
            + df["savings_tier_score"]
            + df["employment_stability_score"]
            + df["asset_backing_score"]
        )

        # Risk & obligation indicators
        df["has_external_debt"] = (df["other_payment_plans"].astype(str) != "none").astype(int)
        df["is_homeowner"] = (df["housing"].astype(str) == "own").astype(int)
        df["high_debt_burden_flag"] = ((installment >= 4) & (duration >= 24)).astype(int)

        # Life-stage age brackets
        df["age_bracket"] = pd.cut(
            age,
            bins=[0, 24, 34, 49, 150],
            labels=["<25", "25-34", "35-49", "50+"],
        ).astype(str)

        return df
