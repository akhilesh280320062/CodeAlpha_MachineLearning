"""Inference utility for scoring new credit applicants."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from features import RAW_CATEGORICAL_FEATURES, RAW_NUMERIC_FEATURES

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = BASE_DIR / "models" / "best_credit_scoring_model.joblib"
DEFAULT_SUMMARY_PATH = BASE_DIR / "reports" / "evaluation_summary.json"
REQUIRED_COLUMNS = RAW_NUMERIC_FEATURES + RAW_CATEGORICAL_FEATURES

SAMPLE_APPLICANTS: dict[str, dict[str, Any]] = {
    "low_risk_profile": {
        "checking_status": "no checking",
        "duration": 12,
        "credit_history": "critical/other existing credit",
        "purpose": "radio/tv",
        "credit_amount": 1500,
        "savings_status": ">=1000",
        "employment": ">=7",
        "installment_commitment": 2,
        "personal_status": "male single",
        "other_parties": "none",
        "residence_since": 4,
        "property_magnitude": "real estate",
        "age": 42,
        "other_payment_plans": "none",
        "housing": "own",
        "existing_credits": 1,
        "job": "skilled",
        "num_dependents": 1,
        "own_telephone": "yes",
        "foreign_worker": "yes",
    },
    "high_risk_profile": {
        "checking_status": "<0",
        "duration": 48,
        "credit_history": "no credits/all paid",
        "purpose": "new car",
        "credit_amount": 9500,
        "savings_status": "<100",
        "employment": "<1",
        "installment_commitment": 4,
        "personal_status": "male single",
        "other_parties": "none",
        "residence_since": 1,
        "property_magnitude": "no known property",
        "age": 23,
        "other_payment_plans": "bank",
        "housing": "rent",
        "existing_credits": 2,
        "job": "unskilled resident",
        "num_dependents": 2,
        "own_telephone": "none",
        "foreign_worker": "yes",
    },
}


def load_model(model_path: Path = DEFAULT_MODEL_PATH):
    """Load the serialized scikit-learn credit scoring pipeline."""
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model artifact not found at {model_path}. Run 'python src/train_evaluate.py' first."
        )
    return joblib.load(model_path)


def get_default_threshold(summary_path: Path = DEFAULT_SUMMARY_PATH) -> float:
    """Return the CV-tuned probability threshold if available, else 0.50."""
    if summary_path.exists():
        with open(summary_path, "r", encoding="utf-8") as f:
            summary = json.load(f)
        return float(summary.get("optimal_cv_threshold", {}).get("threshold", 0.50))
    return 0.50


def classify_risk_tier(prob_creditworthy: float, threshold: float = 0.50) -> str:
    """Map creditworthy probability to an underwriting risk tier."""
    if prob_creditworthy >= 0.75:
        return "Low Risk (Strong Approval)"
    if prob_creditworthy >= threshold:
        return "Moderate Risk (Approve)"
    if prob_creditworthy >= 0.35:
        return "Elevated Risk (Manual Review)"
    return "High Risk (Decline Recommended)"


def predict_applicant(
    applicant: dict[str, Any],
    model=None,
    threshold: float | None = None,
) -> dict[str, Any]:
    """Score a single credit applicant dictionary and return decision details."""
    if model is None:
        model = load_model()
    if threshold is None:
        threshold = get_default_threshold()

    missing = [col for col in REQUIRED_COLUMNS if col not in applicant]
    if missing:
        raise ValueError(f"Missing required applicant fields: {missing}")

    row_df = pd.DataFrame([applicant])[REQUIRED_COLUMNS]
    prob_creditworthy = float(model.predict_proba(row_df)[0, 1])
    decision = "Creditworthy (Approve)" if prob_creditworthy >= threshold else "High Risk (Reject / Review)"

    return {
        "creditworthiness_probability": round(prob_creditworthy, 4),
        "default_risk_probability": round(1.0 - prob_creditworthy, 4),
        "decision_threshold": round(threshold, 3),
        "prediction": decision,
        "risk_tier": classify_risk_tier(prob_creditworthy, threshold),
    }


def predict_batch(df: pd.DataFrame, model=None, threshold: float | None = None) -> pd.DataFrame:
    """Score a DataFrame of applicants and append prediction columns."""
    if model is None:
        model = load_model()
    if threshold is None:
        threshold = get_default_threshold()

    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Input CSV is missing required columns: {missing}")

    probs = model.predict_proba(df[REQUIRED_COLUMNS])[:, 1]
    out = df.copy()
    out["creditworthiness_probability"] = probs.round(4)
    out["default_risk_probability"] = (1.0 - probs).round(4)
    out["predicted_label"] = ["good" if p >= threshold else "bad" for p in probs]
    out["risk_tier"] = [classify_risk_tier(float(p), threshold) for p in probs]
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Score credit applicants using the trained model.")
    parser.add_argument("--input", type=Path, help="Optional path to input CSV of applicants.")
    parser.add_argument("--output", type=Path, help="Optional output CSV path for batch predictions.")
    parser.add_argument("--threshold", type=float, default=None, help="Custom approval probability threshold.")
    args = parser.parse_args()

    model = load_model()
    threshold = args.threshold if args.threshold is not None else get_default_threshold()

    if args.input:
        df = pd.read_csv(args.input)
        scored = predict_batch(df, model=model, threshold=threshold)
        if args.output:
            scored.to_csv(args.output, index=False)
            print(f"Saved {len(scored)} predictions to {args.output}")
        else:
            print(scored[["creditworthiness_probability", "predicted_label", "risk_tier"]].head(10).to_string(index=False))
    else:
        for label, profile in SAMPLE_APPLICANTS.items():
            result = predict_applicant(profile, model=model, threshold=threshold)
            print(f"\n[{label}]")
            print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
