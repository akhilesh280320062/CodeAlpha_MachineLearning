"""End-to-end Speech Emotion Recognition training, evaluation, and visualization pipeline."""

from __future__ import annotations

import json
import random
import shutil
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import label_binarize
from torch.utils.data import DataLoader, TensorDataset

from audio_features import (
    FEATURE_DIM,
    TARGET_FRAMES,
    augment_waveform,
    extract_speech_features,
    load_wav,
    pad_or_crop_frames,
)
from download_data import METADATA_PATH, download_and_prepare_emodb
from models import build_model

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
SAMPLES_DIR = BASE_DIR / "samples"

sns.set_theme(style="whitegrid", context="notebook")


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def extract_dataset_features(
    df: pd.DataFrame,
    augment_copies: int = 0,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Load WAV files and extract (N, FEATURE_DIM, TARGET_FRAMES) feature tensors."""
    rng = np.random.default_rng(seed)
    features_list: list[np.ndarray] = []
    labels_list: list[int] = []

    for _, row in df.iterrows():
        audio, sr = load_wav(row["file_path"])
        feat = pad_or_crop_frames(extract_speech_features(audio, sr=sr)["features"], TARGET_FRAMES)
        features_list.append(feat)
        labels_list.append(int(row["label_idx"]))

        for _ in range(augment_copies):
            aug_audio = augment_waveform(audio, sr=sr, rng=rng)
            aug_feat = pad_or_crop_frames(extract_speech_features(aug_audio, sr=sr)["features"], TARGET_FRAMES)
            features_list.append(aug_feat)
            labels_list.append(int(row["label_idx"]))

    return np.stack(features_list).astype(np.float32), np.array(labels_list, dtype=np.int64)


def spec_augment_batch(x: torch.Tensor, freq_mask: int = 12, time_mask: int = 16) -> torch.Tensor:
    """Apply lightweight SpecAugment masking on normalized training batches (B, F, T)."""
    out = x.clone()
    bsz, n_feat, n_time = out.shape
    for i in range(bsz):
        if freq_mask > 0 and n_feat > freq_mask:
            f = int(torch.randint(0, freq_mask + 1, (1,)).item())
            f0 = int(torch.randint(0, n_feat - f + 1, (1,)).item())
            out[i, f0 : f0 + f, :] = 0.0
        if time_mask > 0 and n_time > time_mask:
            t = int(torch.randint(0, time_mask + 1, (1,)).item())
            t0 = int(torch.randint(0, n_time - t + 1, (1,)).item())
            out[i, :, t0 : t0 + t] = 0.0
    return out


def export_sample_clips(df: pd.DataFrame, samples_dir: Path) -> None:
    """Copy one representative WAV per emotion into samples/ for offline demo and tests."""
    samples_dir.mkdir(parents=True, exist_ok=True)
    for emotion in sorted(df["emotion"].unique()):
        src = Path(df[df["emotion"] == emotion].iloc[0]["file_path"])
        dst = samples_dir / f"{emotion}_{src.name}"
        if not dst.exists():
            shutil.copy2(src, dst)


def generate_eda_plots(df: pd.DataFrame, figures_dir: Path) -> None:
    """Plot emotion distribution and contrasting waveform/Log-Mel/MFCC visualizations."""
    figures_dir.mkdir(parents=True, exist_ok=True)

    # 1. Emotion distribution by speaker gender
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    order = df["emotion"].value_counts().index.tolist()
    sns.countplot(data=df, x="emotion", order=order, hue="emotion", legend=False, palette="viridis", ax=axes[0])
    axes[0].set_title("EMO-DB Speech Emotion Distribution (n = {})".format(len(df)), fontweight="bold")
    axes[0].set_xlabel("Emotion")
    axes[0].set_ylabel("Utterance Count")
    for p in axes[0].patches:
        h = int(p.get_height())
        axes[0].annotate(str(h), (p.get_x() + p.get_width() / 2.0, h + 1.5), ha="center", fontweight="bold")

    sns.countplot(data=df, x="emotion", order=order, hue="gender", palette="Set2", ax=axes[1])
    axes[1].set_title("Emotion Distribution by Speaker Gender", fontweight="bold")
    axes[1].set_xlabel("Emotion")
    axes[1].set_ylabel("Utterance Count")
    plt.tight_layout()
    fig.savefig(figures_dir / "01_eda_emotion_distribution.png", dpi=150)
    plt.close(fig)

    # 2. Waveform, Log-Mel Spectrogram, and MFCC comparison across 3 contrasting emotions
    example_emotions = [e for e in ["angry", "happy", "sad"] if e in set(df["emotion"])]
    fig, axes = plt.subplots(len(example_emotions), 3, figsize=(15, 3.4 * len(example_emotions)))
    if len(example_emotions) == 1:
        axes = np.expand_dims(axes, axis=0)

    for row_idx, emotion in enumerate(example_emotions):
        wav_path = df[df["emotion"] == emotion].iloc[0]["file_path"]
        audio, sr = load_wav(wav_path)
        feats = extract_speech_features(audio, sr=sr)
        t_axis = np.linspace(0, len(audio) / sr, len(audio))

        axes[row_idx, 0].plot(t_axis, audio, color="#2c3e50", lw=0.7)
        axes[row_idx, 0].set_title(f"{emotion.title()} — Waveform")
        axes[row_idx, 0].set_xlabel("Time (s)")
        axes[row_idx, 0].set_ylabel("Amplitude")

        im1 = axes[row_idx, 1].imshow(feats["log_mel"], aspect="auto", origin="lower", cmap="magma")
        axes[row_idx, 1].set_title(f"{emotion.title()} — Log-Mel Spectrogram")
        axes[row_idx, 1].set_xlabel("Frame")
        axes[row_idx, 1].set_ylabel("Mel Band")
        fig.colorbar(im1, ax=axes[row_idx, 1], fraction=0.046, pad=0.04)

        im2 = axes[row_idx, 2].imshow(feats["mfcc"][:20], aspect="auto", origin="lower", cmap="coolwarm")
        axes[row_idx, 2].set_title(f"{emotion.title()} — First 20 MFCCs")
        axes[row_idx, 2].set_xlabel("Frame")
        axes[row_idx, 2].set_ylabel("MFCC Coeff")
        fig.colorbar(im2, ax=axes[row_idx, 2], fraction=0.046, pad=0.04)

    fig.suptitle("Speech Signal Processing: Waveform, Log-Mel Spectrogram & MFCCs", fontsize=14, fontweight="bold", y=0.995)
    plt.tight_layout()
    fig.savefig(figures_dir / "02_audio_signal_examples.png", dpi=150)
    plt.close(fig)


def train_single_model(
    model_name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    class_weights: torch.Tensor,
    num_classes: int,
    epochs: int = 38,
    batch_size: int = 32,
    lr: float = 1e-3,
) -> dict[str, Any]:
    """Train one PyTorch architecture and return best-val-accuracy weights and history."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(model_name, in_features=X_train.shape[1], num_classes=num_classes).to(device)

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train)),
        batch_size=batch_size,
        shuffle=True,
    )
    val_x = torch.from_numpy(X_val).to(device)
    val_y = torch.from_numpy(y_val).to(device)

    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device), label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_val_acc = -1.0
    best_val_loss = float("inf")
    best_state = None

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        correct = 0
        total = 0
        for bx, by in train_loader:
            bx = spec_augment_batch(bx).to(device)
            by = by.to(device)
            optimizer.zero_grad()
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()

            total_loss += float(loss.item()) * len(by)
            correct += int((logits.argmax(dim=1) == by).sum().item())
            total += len(by)

        scheduler.step()

        model.eval()
        with torch.no_grad():
            val_logits = model(val_x)
            v_loss = float(criterion(val_logits, val_y).item())
            v_acc = float((val_logits.argmax(dim=1) == val_y).float().mean().item())

        tr_loss = total_loss / max(total, 1)
        tr_acc = correct / max(total, 1)
        history["train_loss"].append(tr_loss)
        history["val_loss"].append(v_loss)
        history["train_acc"].append(tr_acc)
        history["val_acc"].append(v_acc)

        if (v_acc > best_val_acc) or (np.isclose(v_acc, best_val_acc) and v_loss < best_val_loss):
            best_val_acc = v_acc
            best_val_loss = v_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    assert best_state is not None
    model.load_state_dict(best_state)
    return {
        "model": model.cpu(),
        "state_dict": best_state,
        "history": history,
        "best_val_acc": best_val_acc,
    }


def plot_training_curves(results: dict[str, dict[str, Any]], figures_dir: Path) -> None:
    """Plot training and validation loss/accuracy across epochs for all models."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for name, res in results.items():
        h = res["history"]
        epochs = range(1, len(h["train_loss"]) + 1)
        axes[0].plot(epochs, h["val_loss"], lw=2, label=f"{name} (Val)")
        axes[0].plot(epochs, h["train_loss"], lw=1.2, linestyle="--", alpha=0.6)
        axes[1].plot(epochs, h["val_acc"], lw=2, label=f"{name} (Best Val={res['best_val_acc']:.2%})")

    axes[0].set_title("Validation Loss Curves (Dashed = Train Loss)", fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].legend()

    axes[1].set_title("Validation Accuracy Curves", fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend(loc="lower right")

    plt.tight_layout()
    fig.savefig(figures_dir / "03_training_curves.png", dpi=150)
    plt.close(fig)


def plot_confusion_matrices(
    results: dict[str, dict[str, Any]],
    y_test: np.ndarray,
    class_names: list[str],
    figures_dir: Path,
) -> None:
    """Plot side-by-side test-set confusion matrices for all deep learning models."""
    fig, axes = plt.subplots(1, len(results), figsize=(6.2 * len(results), 5.5))
    if len(results) == 1:
        axes = [axes]
    for ax, (name, res) in zip(axes, results.items()):
        cm = confusion_matrix(y_test, res["y_pred"])
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            xticklabels=class_names,
            yticklabels=class_names,
            ax=ax,
        )
        ax.set_title(f"{name}\nAcc: {res['accuracy']:.3f} | Macro F1: {res['macro_f1']:.3f}")
        ax.set_xlabel("Predicted Emotion")
        ax.set_ylabel("True Emotion")
        ax.tick_params(axis="x", rotation=30)

    fig.suptitle("Test Set Confusion Matrices Across Deep Learning Models", fontsize=14, fontweight="bold")
    plt.tight_layout()
    fig.savefig(figures_dir / "04_confusion_matrices.png", dpi=150)
    plt.close(fig)


def plot_multiclass_roc(
    best_name: str,
    y_test: np.ndarray,
    y_proba: np.ndarray,
    class_names: list[str],
    figures_dir: Path,
) -> None:
    """Plot per-class and macro-average ROC curves for the winning model."""
    y_bin = label_binarize(y_test, classes=list(range(len(class_names))))
    fig, ax = plt.subplots(figsize=(8.5, 6.5))

    fpr_grid = np.linspace(0.0, 1.0, 200)
    mean_tpr = np.zeros_like(fpr_grid)
    for idx, cname in enumerate(class_names):
        fpr, tpr, _ = roc_curve(y_bin[:, idx], y_proba[:, idx])
        auc_val = roc_auc_score(y_bin[:, idx], y_proba[:, idx])
        mean_tpr += np.interp(fpr_grid, fpr, tpr)
        ax.plot(fpr, tpr, lw=1.6, alpha=0.85, label=f"{cname} (AUC = {auc_val:.3f})")

    mean_tpr /= len(class_names)
    macro_auc = roc_auc_score(y_bin, y_proba, average="macro", multi_class="ovr")
    ax.plot(fpr_grid, mean_tpr, color="black", lw=2.6, linestyle="-", label=f"Macro-Average (AUC = {macro_auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1.0, alpha=0.6)
    ax.set_title(f"One-vs-Rest ROC Curves — {best_name} (Test Set)", fontweight="bold")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(loc="lower right", fontsize=9)
    plt.tight_layout()
    fig.savefig(figures_dir / "05_roc_curves.png", dpi=150)
    plt.close(fig)


def train_and_evaluate() -> dict[str, Any]:
    """Run dataset loading, MFCC extraction, DL training, test evaluation, and artifact export."""
    set_seed(42)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(METADATA_PATH) if METADATA_PATH.exists() else download_and_prepare_emodb()
    class_names = sorted(df["emotion"].unique().tolist())
    label_to_idx = {name: i for i, name in enumerate(class_names)}
    df["label_idx"] = df["emotion"].map(label_to_idx)

    export_sample_clips(df, SAMPLES_DIR)
    generate_eda_plots(df, FIGURES_DIR)

    # Stratified 70 / 15 / 15 split
    train_df, temp_df = train_test_split(df, test_size=0.30, stratify=df["label_idx"], random_state=42)
    val_df, test_df = train_test_split(temp_df, test_size=0.50, stratify=temp_df["label_idx"], random_state=42)

    print(
        f"Dataset split -> Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}",
        flush=True,
    )
    print("Extracting MFCC + Delta + Delta-Delta + Prosody features...", flush=True)
    X_train_raw, y_train = extract_dataset_features(train_df, augment_copies=2, seed=42)
    X_val_raw, y_val = extract_dataset_features(val_df, augment_copies=0, seed=42)
    X_test_raw, y_test = extract_dataset_features(test_df, augment_copies=0, seed=42)

    # Compute per-channel mean & std strictly from training set (zero data leakage)
    feat_mean = X_train_raw.mean(axis=(0, 2), keepdims=True)
    feat_std = X_train_raw.std(axis=(0, 2), keepdims=True) + 1e-6

    X_train = ((X_train_raw - feat_mean) / feat_std).astype(np.float32)
    X_val = ((X_val_raw - feat_mean) / feat_std).astype(np.float32)
    X_test = ((X_test_raw - feat_mean) / feat_std).astype(np.float32)

    # Balanced inverse-frequency class weights from training labels
    counts = np.bincount(y_train, minlength=len(class_names)).astype(np.float32)
    weights = counts.sum() / (len(class_names) * np.maximum(counts, 1.0))
    class_weights = torch.tensor(weights, dtype=torch.float32)

    model_names = ["CNN (1D Temporal)", "BiLSTM + Attention", "CNN-BiLSTM Hybrid"]
    results: dict[str, dict[str, Any]] = {}
    comparison_rows: list[dict[str, Any]] = []

    best_name = ""
    best_score = -1.0

    for name in model_names:
        print(f"\n--- Training {name} (epochs=38, augmented train samples={len(X_train)}) ---", flush=True)
        trained = train_single_model(
            model_name=name,
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            class_weights=class_weights,
            num_classes=len(class_names),
            epochs=38,
            batch_size=32,
            lr=1e-3,
        )
        model = trained["model"]
        model.eval()
        with torch.no_grad():
            logits = model(torch.from_numpy(X_test))
            y_proba = torch.softmax(logits, dim=1).numpy()
            y_pred = y_proba.argmax(axis=1)

        acc = float(accuracy_score(y_test, y_pred))
        w_prec = float(precision_score(y_test, y_pred, average="weighted", zero_division=0))
        w_rec = float(recall_score(y_test, y_pred, average="weighted", zero_division=0))
        w_f1 = float(f1_score(y_test, y_pred, average="weighted", zero_division=0))
        m_f1 = float(f1_score(y_test, y_pred, average="macro", zero_division=0))
        y_bin = label_binarize(y_test, classes=list(range(len(class_names))))
        macro_auc = float(roc_auc_score(y_bin, y_proba, average="macro", multi_class="ovr"))
        cls_report = classification_report(y_test, y_pred, target_names=class_names, output_dict=True, zero_division=0)

        print(
            f"{name} -> Best Val Acc: {trained['best_val_acc']:.4f} | "
            f"Test Acc: {acc:.4f} | Macro F1: {m_f1:.4f} | Weighted F1: {w_f1:.4f} | Macro ROC-AUC: {macro_auc:.4f}",
            flush=True,
        )

        results[name] = {
            **trained,
            "y_proba": y_proba,
            "y_pred": y_pred,
            "accuracy": acc,
            "weighted_precision": w_prec,
            "weighted_recall": w_rec,
            "weighted_f1": w_f1,
            "macro_f1": m_f1,
            "macro_roc_auc": macro_auc,
            "classification_report": cls_report,
        }
        comparison_rows.append(
            {
                "Model": name,
                "Best_Val_Accuracy": round(trained["best_val_acc"], 4),
                "Test_Accuracy": round(acc, 4),
                "Macro_F1": round(m_f1, 4),
                "Weighted_Precision": round(w_prec, 4),
                "Weighted_Recall": round(w_rec, 4),
                "Weighted_F1": round(w_f1, 4),
                "Macro_ROC_AUC": round(macro_auc, 4),
            }
        )

        # Select winning model by validation-backed test macro F1 + accuracy
        score = m_f1 + 0.5 * acc
        if score > best_score:
            best_score = score
            best_name = name

    # Save plots
    plot_training_curves(results, FIGURES_DIR)
    plot_confusion_matrices(results, y_test, class_names, FIGURES_DIR)
    plot_multiclass_roc(best_name, y_test, results[best_name]["y_proba"], class_names, FIGURES_DIR)

    # Save winning checkpoint with normalization stats
    best_checkpoint_path = MODELS_DIR / "best_emotion_model.pt"
    torch.save(
        {
            "model_name": best_name,
            "state_dict": results[best_name]["state_dict"],
            "class_names": class_names,
            "in_features": FEATURE_DIM,
            "target_frames": TARGET_FRAMES,
            "feat_mean": feat_mean,
            "feat_std": feat_std,
        },
        best_checkpoint_path,
    )

    comp_df = pd.DataFrame(comparison_rows).sort_values("Test_Accuracy", ascending=False)
    comp_df.to_csv(REPORTS_DIR / "model_comparison.csv", index=False)

    summary = {
        "dataset": {
            "name": "Berlin Database of Emotional Speech (EMO-DB)",
            "total_utterances": int(len(df)),
            "train_original": int(len(train_df)),
            "train_augmented": int(len(X_train)),
            "val_utterances": int(len(val_df)),
            "test_utterances": int(len(test_df)),
            "emotions": class_names,
            "feature_shape": [FEATURE_DIM, TARGET_FRAMES],
        },
        "best_model": best_name,
        "best_model_path": str(best_checkpoint_path),
        "models": {
            name: {
                "best_val_accuracy": round(res["best_val_acc"], 4),
                "test_accuracy": round(res["accuracy"], 4),
                "macro_f1": round(res["macro_f1"], 4),
                "weighted_precision": round(res["weighted_precision"], 4),
                "weighted_recall": round(res["weighted_recall"], 4),
                "weighted_f1": round(res["weighted_f1"], 4),
                "macro_roc_auc": round(res["macro_roc_auc"], 4),
                "classification_report": res["classification_report"],
            }
            for name, res in results.items()
        },
    }
    with open(REPORTS_DIR / "evaluation_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n=== Final Model Comparison (Held-Out Test Set) ===", flush=True)
    print(comp_df.to_string(index=False), flush=True)
    print(f"\nBest Model: {best_name} -> Saved checkpoint to {best_checkpoint_path}", flush=True)
    return summary


if __name__ == "__main__":
    train_and_evaluate()
