"""Automated tests for feature engineering, model artifacts, and inference."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = BASE_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from features import ALL_CATEGORICAL_FEATURES, ALL_NUMERIC_FEATURES, CreditFeatureEngineer  # noqa: E402
from predict import (  # noqa: E402
    DEFAULT_MODEL_PATH,
    SAMPLE_APPLICANTS,
    load_model,
    predict_applicant,
    predict_batch,
)


class TestCreditScoringPipeline(unittest.TestCase):
    """Verify feature transformations and trained model inference."""

    def test_feature_engineer_creates_expected_columns_without_nulls(self):
        sample_df = pd.DataFrame(
            [SAMPLE_APPLICANTS["low_risk_profile"], SAMPLE_APPLICANTS["high_risk_profile"]]
        )
        original_cols = list(sample_df.columns)

        engineer = CreditFeatureEngineer()
        transformed = engineer.transform(sample_df)

        # Does not mutate input dataframe
        self.assertEqual(list(sample_df.columns), original_cols)

        for col in ALL_NUMERIC_FEATURES + ALL_CATEGORICAL_FEATURES:
            self.assertIn(col, transformed.columns)
            self.assertFalse(transformed[col].isna().any(), f"Unexpected NaNs in {col}")

        self.assertAlmostEqual(transformed.loc[0, "monthly_payment_estimate"], 1500 / 12)
        self.assertEqual(transformed.loc[1, "high_debt_burden_flag"], 1)
        self.assertEqual(transformed.loc[0, "high_debt_burden_flag"], 0)

    def test_trained_model_artifact_exists_and_scores_profiles(self):
        self.assertTrue(DEFAULT_MODEL_PATH.exists(), "Trained model joblib should exist")
        model = load_model(DEFAULT_MODEL_PATH)

        low_risk = predict_applicant(SAMPLE_APPLICANTS["low_risk_profile"], model=model)
        high_risk = predict_applicant(SAMPLE_APPLICANTS["high_risk_profile"], model=model)

        self.assertGreaterEqual(low_risk["creditworthiness_probability"], 0.0)
        self.assertLessEqual(low_risk["creditworthiness_probability"], 1.0)
        self.assertGreater(
            low_risk["creditworthiness_probability"],
            high_risk["creditworthiness_probability"],
            "Low-risk profile should score higher than high-risk profile",
        )

    def test_batch_prediction_returns_expected_columns(self):
        df = pd.DataFrame(
            [SAMPLE_APPLICANTS["low_risk_profile"], SAMPLE_APPLICANTS["high_risk_profile"]]
        )
        scored = predict_batch(df)
        self.assertEqual(len(scored), 2)
        for col in [
            "creditworthiness_probability",
            "default_risk_probability",
            "predicted_label",
            "risk_tier",
        ]:
            self.assertIn(col, scored.columns)


if __name__ == "__main__":
    unittest.main()
