"""End-to-end training, hyperparameter tuning, evaluation, and visualization pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from download_data import OUTPUT_PATH as DEFAULT_DATA_PATH, download_german_credit
from features import ALL_CATEGORICAL_FEATURES, ALL_NUMERIC_FEATURES, CreditFeatureEngineer


BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

sns.set_theme(style="whitegrid", context="notebook")


def load_dataset(data_path: Path = DEFAULT_DATA_PATH) -> pd.DataFrame:
    """Load local German Credit CSV, downloading it first if absent."""
    if not data_path.exists():
        return download_german_credit(data_path)
    return pd.read_csv(data_path)


def build_preprocessor() -> ColumnTransformer:
    """Create column-wise preprocessing for engineered numeric and categorical features."""
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, ALL_NUMERIC_FEATURES),
            ("cat", categorical_transformer, ALL_CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def build_pipeline(classifier: Any) -> Pipeline:
    """Wrap feature engineering, preprocessing, and classifier into one leak-free Pipeline."""
    return Pipeline(
        steps=[
            ("feature_engineering", CreditFeatureEngineer()),
            ("preprocessor", build_preprocessor()),
            ("classifier", classifier),
        ]
    )


def get_model_configs() -> dict[str, tuple[Any, dict[str, list[Any]]]]:
    """Return candidate classifiers and hyperparameter grids."""
    return {
        "Logistic Regression": (
            LogisticRegression(max_iter=2000, random_state=42),
            {
                "classifier__C": [0.01, 0.1, 1.0, 10.0],
                "classifier__class_weight": [None, "balanced"],
            },
        ),
        "Decision Tree": (
            DecisionTreeClassifier(random_state=42),
            {
                "classifier__max_depth": [3, 5, 7, 10],
                "classifier__min_samples_leaf": [5, 10, 20],
                "classifier__class_weight": [None, "balanced"],
            },
        ),
        "Random Forest": (
            RandomForestClassifier(random_state=42, n_jobs=-1),
            {
                "classifier__n_estimators": [150, 250],
                "classifier__max_depth": [6, 10, None],
                "classifier__min_samples_leaf": [2, 5],
                "classifier__class_weight": [None, "balanced"],
            },
        ),
        "XGBoost": (
            XGBClassifier(
                random_state=42,
                eval_metric="logloss",
                n_jobs=-1,
            ),
            {
                "classifier__n_estimators": [100, 200],
                "classifier__max_depth": [3, 5],
                "classifier__learning_rate": [0.05, 0.1],
                "classifier__subsample": [0.8, 1.0],
            },
        ),
    }


def generate_eda_plots(df: pd.DataFrame, figures_dir: Path) -> None:
    """Create exploratory data analysis plots."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))

    # 1. Target balance
    counts = df["class"].value_counts()
    palette = {"good": "#2ecc71", "bad": "#e74c3c"}
    sns.barplot(
        x=counts.index,
        y=counts.values,
        hue=counts.index,
        palette=palette,
        legend=False,
        ax=axes[0, 0],
    )
    axes[0, 0].set_title("Creditworthiness Target Distribution")
    axes[0, 0].set_xlabel("Credit Class")
    axes[0, 0].set_ylabel("Applicant Count")
    for idx, val in enumerate(counts.values):
        axes[0, 0].text(idx, val + 12, f"{val} ({val / len(df):.0%})", ha="center", fontweight="bold")

    # 2. Credit amount by class
    sns.boxplot(data=df, x="class", y="credit_amount", hue="class", palette=palette, legend=False, ax=axes[0, 1])
    axes[0, 1].set_title("Credit Amount by Creditworthiness")
    axes[0, 1].set_xlabel("Credit Class")
    axes[0, 1].set_ylabel("Credit Amount (DM)")

    # 3. Loan duration by class
    sns.kdeplot(data=df, x="duration", hue="class", palette=palette, fill=True, common_norm=False, ax=axes[1, 0])
    axes[1, 0].set_title("Loan Duration Distribution by Class")
    axes[1, 0].set_xlabel("Duration (Months)")
    axes[1, 0].set_ylabel("Density")

    # 4. Creditworthiness rate by checking status
    checking_rates = (
        df.assign(is_good=(df["class"] == "good").astype(int))
        .groupby("checking_status", as_index=False)["is_good"]
        .mean()
        .sort_values("is_good")
    )
    sns.barplot(data=checking_rates, x="checking_status", y="is_good", color="#3498db", ax=axes[1, 1])
    axes[1, 1].set_title("Creditworthy Rate by Checking Account Status")
    axes[1, 1].set_xlabel("Checking Status")
    axes[1, 1].set_ylabel("Share Creditworthy ('good')")
    axes[1, 1].set_ylim(0, 1.05)
    for idx, row in checking_rates.reset_index(drop=True).iterrows():
        axes[1, 1].text(idx, row["is_good"] + 0.02, f"{row['is_good']:.1%}", ha="center", fontsize=9)

    fig.suptitle("German Credit Dataset — Exploratory Data Analysis", fontsize=14, fontweight="bold", y=0.98)
    plt.tight_layout()
    fig.savefig(figures_dir / "01_eda_overview.png", dpi=150)
    plt.close(fig)


def plot_roc_and_pr_curves(
    eval_artifacts: dict[str, dict[str, Any]],
    y_test: pd.Series,
    figures_dir: Path,
) -> None:
    """Save ROC curve and Precision-Recall curve comparisons."""
    # ROC Curves
    fig, ax = plt.subplots(figsize=(8, 6))
    for name, data in eval_artifacts.items():
        fpr, tpr, _ = roc_curve(y_test, data["y_proba"])
        ax.plot(fpr, tpr, lw=2, label=f"{name} (AUC = {data['roc_auc']:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1.2, label="Random Baseline (AUC = 0.500)")
    ax.set_title("ROC Curves — Creditworthiness Prediction (Test Set)", fontweight="bold")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(loc="lower right")
    plt.tight_layout()
    fig.savefig(figures_dir / "02_roc_curves.png", dpi=150)
    plt.close(fig)

    # Precision-Recall Curves
    fig, ax = plt.subplots(figsize=(8, 6))
    baseline = y_test.mean()
    for name, data in eval_artifacts.items():
        precision, recall, _ = precision_recall_curve(y_test, data["y_proba"])
        ax.plot(recall, precision, lw=2, label=f"{name} (AP = {data['pr_auc']:.3f})")
    ax.axhline(baseline, color="k", linestyle="--", lw=1.2, label=f"Baseline Positive Rate ({baseline:.2f})")
    ax.set_title("Precision-Recall Curves (Test Set)", fontweight="bold")
    ax.set_xlabel("Recall (Creditworthy)")
    ax.set_ylabel("Precision (Creditworthy)")
    ax.legend(loc="lower left")
    plt.tight_layout()
    fig.savefig(figures_dir / "03_pr_curves.png", dpi=150)
    plt.close(fig)


def plot_confusion_matrices(
    eval_artifacts: dict[str, dict[str, Any]],
    y_test: pd.Series,
    figures_dir: Path,
) -> None:
    """Plot 2x2 grid of test-set confusion matrices."""
    fig, axes = plt.subplots(2, 2, figsize=(11, 9))
    for ax, (name, data) in zip(axes.ravel(), eval_artifacts.items()):
        cm = confusion_matrix(y_test, data["y_pred"])
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            xticklabels=["High Risk (0)", "Creditworthy (1)"],
            yticklabels=["High Risk (0)", "Creditworthy (1)"],
            ax=ax,
        )
        ax.set_title(f"{name}\nAcc: {data['accuracy']:.3f} | F1: {data['f1']:.3f}")
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("True Label")
    fig.suptitle("Confusion Matrices Across Classification Models (Test Set)", fontsize=14, fontweight="bold")
    plt.tight_layout()
    fig.savefig(figures_dir / "04_confusion_matrices.png", dpi=150)
    plt.close(fig)


def plot_feature_importance(best_name: str, best_pipeline: Pipeline, figures_dir: Path) -> list[dict[str, Any]]:
    """Extract and plot top 15 feature importances or coefficients for the winning model."""
    preprocessor: ColumnTransformer = best_pipeline.named_steps["preprocessor"]
    classifier = best_pipeline.named_steps["classifier"]
    feature_names = preprocessor.get_feature_names_out()

    if hasattr(classifier, "feature_importances_"):
        importances = classifier.feature_importances_
        metric_label = "Feature Importance"
    elif hasattr(classifier, "coef_"):
        importances = np.abs(classifier.coef_[0])
        metric_label = "|Standardized Coefficient|"
    else:
        return []

    imp_df = (
        pd.DataFrame({"feature": feature_names, "importance": importances})
        .sort_values("importance", ascending=False)
        .head(15)
    )
    imp_df["clean_name"] = (
        imp_df["feature"]
        .str.replace("^num__", "", regex=True)
        .str.replace("^cat__", "", regex=True)
    )

    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(data=imp_df, y="clean_name", x="importance", color="#2980b9", ax=ax)
    ax.set_title(f"Top 15 Most Influential Features — {best_name}", fontweight="bold")
    ax.set_xlabel(metric_label)
    ax.set_ylabel("Feature")
    plt.tight_layout()
    fig.savefig(figures_dir / "05_feature_importance.png", dpi=150)
    plt.close(fig)

    return imp_df[["clean_name", "importance"]].to_dict(orient="records")


def plot_threshold_analysis(
    best_name: str,
    oof_proba: np.ndarray,
    y_train: pd.Series,
    figures_dir: Path,
) -> float:
    """Analyze Precision/Recall/F1 across thresholds using leak-free OOF CV probabilities."""
    thresholds = np.linspace(0.20, 0.85, 66)
    precisions, recalls, f1_scores, risk_recalls = [], [], [], []
    for thr in thresholds:
        preds = (oof_proba >= thr).astype(int)
        precisions.append(precision_score(y_train, preds, zero_division=0))
        recalls.append(recall_score(y_train, preds, zero_division=0))
        f1_scores.append(f1_score(y_train, preds, zero_division=0))
        # Recall on High-Risk (class 0): catching bad credit applicants
        risk_recalls.append(recall_score(1 - y_train, 1 - preds, zero_division=0))

    best_idx = int(np.argmax(f1_scores))
    optimal_thr = float(thresholds[best_idx])

    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.plot(thresholds, precisions, label="Precision (Creditworthy=1)", lw=2)
    ax.plot(thresholds, recalls, label="Recall (Creditworthy=1)", lw=2)
    ax.plot(thresholds, f1_scores, label="F1-Score (Creditworthy=1)", lw=2.5)
    ax.plot(thresholds, risk_recalls, label="High-Risk Detection Rate (Recall for class 0)", lw=2, linestyle="--")
    ax.axvline(optimal_thr, color="#e74c3c", linestyle=":", lw=1.8, label=f"Best F1 Threshold = {optimal_thr:.2f}")
    ax.set_title(f"Decision Threshold Trade-off (5-Fold OOF CV) — {best_name}", fontweight="bold")
    ax.set_xlabel("Approval Probability Threshold P(Creditworthy)")
    ax.set_ylabel("Score")
    ax.legend(loc="best")
    plt.tight_layout()
    fig.savefig(figures_dir / "06_threshold_analysis.png", dpi=150)
    plt.close(fig)

    return optimal_thr


def train_and_evaluate(data_path: Path = DEFAULT_DATA_PATH) -> dict[str, Any]:
    """Run full EDA, model training, cross-validation, test evaluation, and artifact saving."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    df = load_dataset(data_path)
    generate_eda_plots(df, FIGURES_DIR)

    X = df.drop(columns=["class"])
    y = (df["class"] == "good").astype(int)  # 1 = Creditworthy (good), 0 = High Risk (bad)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    configs = get_model_configs()

    comparison_rows: list[dict[str, Any]] = []
    eval_artifacts: dict[str, dict[str, Any]] = {}
    best_overall_name = ""
    best_overall_auc = -1.0
    best_overall_pipeline: Pipeline | None = None

    for name, (estimator, param_grid) in configs.items():
        print(f"\n--- Tuning {name} ---", flush=True)
        pipeline = build_pipeline(estimator)
        grid = GridSearchCV(
            estimator=pipeline,
            param_grid=param_grid,
            scoring="roc_auc",
            cv=cv,
            n_jobs=1,
            refit=True,
        )
        grid.fit(X_train, y_train)
        best_model: Pipeline = grid.best_estimator_

        y_proba = best_model.predict_proba(X_test)[:, 1]
        y_pred = (y_proba >= 0.50).astype(int)

        acc = float(accuracy_score(y_test, y_pred))
        prec = float(precision_score(y_test, y_pred))
        rec = float(recall_score(y_test, y_pred))
        f1 = float(f1_score(y_test, y_pred))
        roc_auc = float(roc_auc_score(y_test, y_proba))
        pr_auc = float(average_precision_score(y_test, y_proba))
        bad_recall = float(recall_score(1 - y_test, 1 - y_pred))
        cls_report = classification_report(
            y_test, y_pred, target_names=["High Risk (bad)", "Creditworthy (good)"], output_dict=True
        )

        print(f"Best Params: {grid.best_params_}")
        print(
            f"CV ROC-AUC: {grid.best_score_:.4f} | Test ROC-AUC: {roc_auc:.4f} | "
            f"Acc: {acc:.4f} | Prec: {prec:.4f} | Rec: {rec:.4f} | F1: {f1:.4f}"
        )

        comparison_rows.append(
            {
                "Model": name,
                "CV_ROC_AUC": round(float(grid.best_score_), 4),
                "Test_ROC_AUC": round(roc_auc, 4),
                "Test_PR_AUC": round(pr_auc, 4),
                "Accuracy": round(acc, 4),
                "Precision_Good": round(prec, 4),
                "Recall_Good": round(rec, 4),
                "F1_Good": round(f1, 4),
                "High_Risk_Recall_Bad": round(bad_recall, 4),
                "Best_Params": json.dumps(grid.best_params_),
            }
        )
        eval_artifacts[name] = {
            "pipeline": best_model,
            "y_proba": y_proba,
            "y_pred": y_pred,
            "accuracy": acc,
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "roc_auc": roc_auc,
            "pr_auc": pr_auc,
            "classification_report": cls_report,
            "best_params": grid.best_params_,
            "cv_roc_auc": float(grid.best_score_),
        }

        if roc_auc > best_overall_auc:
            best_overall_auc = roc_auc
            best_overall_name = name
            best_overall_pipeline = best_model

    assert best_overall_pipeline is not None

    # Save plots
    plot_roc_and_pr_curves(eval_artifacts, y_test, FIGURES_DIR)
    plot_confusion_matrices(eval_artifacts, y_test, FIGURES_DIR)
    top_features = plot_feature_importance(best_overall_name, best_overall_pipeline, FIGURES_DIR)

    # Out-of-fold threshold tuning on training data only (no test leakage)
    oof_proba = cross_val_predict(
        best_overall_pipeline, X_train, y_train, cv=cv, method="predict_proba", n_jobs=1
    )[:, 1]
    optimal_threshold = plot_threshold_analysis(best_overall_name, oof_proba, y_train, FIGURES_DIR)

    best_test_proba = eval_artifacts[best_overall_name]["y_proba"]
    tuned_test_pred = (best_test_proba >= optimal_threshold).astype(int)
    tuned_metrics = {
        "threshold": round(optimal_threshold, 3),
        "accuracy": round(float(accuracy_score(y_test, tuned_test_pred)), 4),
        "precision_good": round(float(precision_score(y_test, tuned_test_pred)), 4),
        "recall_good": round(float(recall_score(y_test, tuned_test_pred)), 4),
        "f1_good": round(float(f1_score(y_test, tuned_test_pred)), 4),
        "high_risk_recall_bad": round(float(recall_score(1 - y_test, 1 - tuned_test_pred)), 4),
    }

    # Save model & reports
    model_path = MODELS_DIR / "best_credit_scoring_model.joblib"
    joblib.dump(best_overall_pipeline, model_path)

    comparison_df = pd.DataFrame(comparison_rows).sort_values("Test_ROC_AUC", ascending=False)
    comparison_df.to_csv(REPORTS_DIR / "model_comparison.csv", index=False)

    summary = {
        "dataset": {
            "name": "Statlog German Credit Dataset (OpenML credit-g)",
            "total_rows": int(len(df)),
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "positive_class": "good (Creditworthy = 1)",
            "negative_class": "bad (High Risk = 0)",
            "class_balance_good_pct": round(float(y.mean() * 100), 2),
        },
        "best_model": best_overall_name,
        "best_model_path": str(model_path),
        "optimal_cv_threshold": tuned_metrics,
        "models": {
            name: {
                "cv_roc_auc": round(data["cv_roc_auc"], 4),
                "test_roc_auc": round(data["roc_auc"], 4),
                "test_pr_auc": round(data["pr_auc"], 4),
                "accuracy": round(data["accuracy"], 4),
                "precision": round(data["precision"], 4),
                "recall": round(data["recall"], 4),
                "f1_score": round(data["f1"], 4),
                "classification_report": data["classification_report"],
                "best_params": data["best_params"],
            }
            for name, data in eval_artifacts.items()
        },
        "top_15_features": top_features,
    }

    with open(REPORTS_DIR / "evaluation_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n=== Final Model Comparison (Test Set) ===")
    print(comparison_df.drop(columns=["Best_Params"]).to_string(index=False))
    print(f"\nBest Model: {best_overall_name} (Test ROC-AUC: {best_overall_auc:.4f})")
    print(f"Saved model to: {model_path}")
    return summary


if __name__ == "__main__":
    train_and_evaluate()
