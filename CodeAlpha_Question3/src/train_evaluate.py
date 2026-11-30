"""End-to-end training & evaluation for EMNIST Handwritten Character CNNs and Word/Sentence CRNN."""

from __future__ import annotations

import argparse
import json
import random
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
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

from download_data import download_and_prepare_emnist
from image_processing import synthesize_word_strip
from models import HandwrittenCRNN, build_char_model

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
SAMPLES_DIR = BASE_DIR / "samples"

sns.set_theme(style="whitegrid", context="notebook")

WORD_VOCAB = [
    "HELLO", "WORLD", "CODE", "ALPHA", "PYTHON", "MODEL", "TRAIN", "SCORE",
    "VISION", "IMAGE", "DIGIT", "LETTER", "TEXT", "NEURAL", "LAYER", "DEEP",
    "LEARN", "DATA", "TEST", "CLOUD", "SMART", "BRAIN", "ROBOT", "NUMBER",
    "APRIL", "MARCH", "HOUSE", "GREEN", "WATER", "LIGHT", "MUSIC", "PAPER",
    "2026", "100", "42", "987", "TASK 1", "TASK 2", "TASK 3", "AI 2026",
    "HELLO WORLD", "CODE ALPHA", "DEEP LEARN", "HAND WRITTEN", "OCR DEMO",
]


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def levenshtein_distance(a: str, b: str) -> int:
    """Compute character-level Levenshtein edit distance."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i]
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr.append(min(curr[-1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def random_affine_batch(x: torch.Tensor) -> torch.Tensor:
    """Fast vectorized slight rotation (+/- 10 deg) and translation (+/- 1.5 px) on (B, 1, 28, 28)."""
    bsz = x.size(0)
    angles = (torch.rand(bsz) * 20.0 - 10.0) * (np.pi / 180.0)
    scales = 0.94 + torch.rand(bsz) * 0.12
    tx = (torch.rand(bsz) * 2.0 - 1.0) * 0.08
    ty = (torch.rand(bsz) * 2.0 - 1.0) * 0.08

    cos_a = torch.cos(angles) / scales
    sin_a = torch.sin(angles) / scales
    theta = torch.zeros(bsz, 2, 3, dtype=x.dtype, device=x.device)
    theta[:, 0, 0] = cos_a
    theta[:, 0, 1] = -sin_a
    theta[:, 0, 2] = tx
    theta[:, 1, 0] = sin_a
    theta[:, 1, 1] = cos_a
    theta[:, 1, 2] = ty

    grid = F.affine_grid(theta, x.size(), align_corners=False)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)


def save_emnist_sample_grid(X: np.ndarray, y: np.ndarray, class_names: list[str], out_path: Path) -> None:
    """Save a visual grid of upright EMNIST Balanced characters to verify orientation & diversity."""
    fig, axes = plt.subplots(5, 10, figsize=(13, 6.8))
    rng = np.random.default_rng(42)
    for idx, ax in enumerate(axes.ravel()):
        if idx < len(class_names):
            candidates = np.where(y == idx)[0]
            pick = int(rng.choice(candidates))
            ax.imshow(X[pick], cmap="gray")
            ax.set_title(f"'{class_names[idx]}'", fontsize=10, fontweight="bold")
        ax.axis("off")
    fig.suptitle("EMNIST Balanced Dataset — All 47 Upright Character Classes (0-9, A-Z, a-z)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def export_sample_char_images(X_test: np.ndarray, y_test: np.ndarray, class_names: list[str]) -> None:
    """Export 12 representative test character PNGs for demo/tests."""
    char_dir = SAMPLES_DIR / "chars"
    char_dir.mkdir(parents=True, exist_ok=True)
    target_chars = ["0", "3", "7", "A", "B", "G", "H", "M", "R", "a", "e", "r"]
    for ch in target_chars:
        if ch not in class_names:
            continue
        cls_idx = class_names.index(ch)
        idx = int(np.where(y_test == cls_idx)[0][0])
        img = Image.fromarray(X_test[idx], mode="L")
        safe_name = f"upper_{ch}" if ch.isupper() else (f"lower_{ch}" if ch.islower() else f"digit_{ch}")
        img.save(char_dir / f"{safe_name}.png")


def train_character_models(ds: dict[str, np.ndarray]) -> dict[str, Any]:
    """Train & compare BaselineCNN vs CharResCNN on EMNIST Balanced (47 classes)."""
    X_train_full = ds["X_train"]
    y_train_full = ds["y_train"]
    X_test_full = ds["X_test"]
    y_test_full = ds["y_test"]
    class_names = ds["class_names"].tolist()
    num_classes = len(class_names)

    save_emnist_sample_grid(X_train_full, y_train_full, class_names, FIGURES_DIR / "01_emnist_samples.png")
    export_sample_char_images(X_test_full, y_test_full, class_names)

    # Stratified subset (28,200 train = 600/class, 4,700 val = 100/class) for crisp CPU training;
    # evaluated on the ENTIRE 18,800 official EMNIST test set.
    X_sub, _, y_sub, _ = train_test_split(
        X_train_full, y_train_full, train_size=32900, stratify=y_train_full, random_state=42
    )
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_sub, y_sub, test_size=4700, stratify=y_sub, random_state=42
    )

    tr_tensor = torch.from_numpy((X_tr.astype(np.float32) / 255.0)[:, None, :, :])
    val_tensor = torch.from_numpy((X_val.astype(np.float32) / 255.0)[:, None, :, :])
    test_tensor = torch.from_numpy((X_test_full.astype(np.float32) / 255.0)[:, None, :, :])

    y_tr_t = torch.from_numpy(y_tr.astype(np.int64))
    y_val_t = torch.from_numpy(y_val.astype(np.int64))

    model_configs = [
        ("Baseline CNN", 10, 256, 2.5e-3),
        ("Residual CNN (CharResCNN)", 10, 256, 3.0e-3),
    ]

    results: dict[str, dict[str, Any]] = {}
    comparison_rows: list[dict[str, Any]] = []
    best_name = ""
    best_acc = -1.0

    for name, epochs, batch_size, max_lr in model_configs:
        print(f"\n--- Training {name} (train={len(tr_tensor)}, val={len(val_tensor)}, epochs={epochs}) ---", flush=True)
        model = build_char_model(name, num_classes=num_classes)
        loader = DataLoader(TensorDataset(tr_tensor, y_tr_t), batch_size=batch_size, shuffle=True)
        criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
        optimizer = torch.optim.AdamW(model.parameters(), lr=max_lr / 10.0, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer, max_lr=max_lr, epochs=epochs, steps_per_epoch=len(loader)
        )

        history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
        best_val_acc = -1.0
        best_state = None

        for epoch in range(1, epochs + 1):
            model.train()
            tr_loss_sum, tr_correct, tr_total = 0.0, 0, 0
            for bx, by in loader:
                bx = random_affine_batch(bx)
                optimizer.zero_grad()
                logits = model(bx)
                loss = criterion(logits, by)
                loss.backward()
                optimizer.step()
                scheduler.step()

                tr_loss_sum += float(loss.item()) * len(by)
                tr_correct += int((logits.argmax(dim=1) == by).sum().item())
                tr_total += len(by)

            model.eval()
            with torch.no_grad():
                val_logits = model(val_tensor)
                v_loss = float(criterion(val_logits, y_val_t).item())
                v_acc = float((val_logits.argmax(dim=1) == y_val_t).float().mean().item())

            tr_loss = tr_loss_sum / max(tr_total, 1)
            tr_acc = tr_correct / max(tr_total, 1)
            history["train_loss"].append(tr_loss)
            history["val_loss"].append(v_loss)
            history["train_acc"].append(tr_acc)
            history["val_acc"].append(v_acc)
            print(f"  Epoch {epoch:02d}/{epochs} | Train Acc: {tr_acc:.4f} | Val Acc: {v_acc:.4f}", flush=True)

            if v_acc > best_val_acc:
                best_val_acc = v_acc
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        assert best_state is not None
        model.load_state_dict(best_state)
        model.eval()

        # Batched test evaluation on all 18,800 EMNIST test images
        all_preds, all_top3 = [], []
        with torch.no_grad():
            for i in range(0, len(test_tensor), 512):
                logits = model(test_tensor[i : i + 512])
                all_preds.append(logits.argmax(dim=1).numpy())
                top3 = logits.topk(3, dim=1).indices.numpy()
                all_top3.append(top3)

        y_pred = np.concatenate(all_preds)
        top3_preds = np.concatenate(all_top3)
        top1_acc = float(accuracy_score(y_test_full, y_pred))
        top3_acc = float(np.mean([y_test_full[i] in top3_preds[i] for i in range(len(y_test_full))]))
        macro_prec = float(precision_score(y_test_full, y_pred, average="macro", zero_division=0))
        macro_rec = float(recall_score(y_test_full, y_pred, average="macro", zero_division=0))
        macro_f1 = float(f1_score(y_test_full, y_pred, average="macro", zero_division=0))
        weighted_f1 = float(f1_score(y_test_full, y_pred, average="weighted", zero_division=0))

        print(
            f"{name} Test (n={len(y_test_full)}): Top-1 Acc={top1_acc:.4f} | Top-3 Acc={top3_acc:.4f} | Macro F1={macro_f1:.4f}",
            flush=True,
        )

        results[name] = {
            "state_dict": best_state,
            "history": history,
            "y_pred": y_pred,
            "best_val_acc": best_val_acc,
            "test_top1_acc": top1_acc,
            "test_top3_acc": top3_acc,
            "macro_precision": macro_prec,
            "macro_recall": macro_rec,
            "macro_f1": macro_f1,
            "weighted_f1": weighted_f1,
        }
        comparison_rows.append(
            {
                "Model": name,
                "Best_Val_Accuracy": round(best_val_acc, 4),
                "Test_Top1_Accuracy": round(top1_acc, 4),
                "Test_Top3_Accuracy": round(top3_acc, 4),
                "Macro_Precision": round(macro_prec, 4),
                "Macro_Recall": round(macro_rec, 4),
                "Macro_F1": round(macro_f1, 4),
                "Weighted_F1": round(weighted_f1, 4),
            }
        )

        if top1_acc > best_acc:
            best_acc = top1_acc
            best_name = name

    # Save training curves
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for name, res in results.items():
        ep = range(1, len(res["history"]["val_acc"]) + 1)
        axes[0].plot(ep, res["history"]["val_loss"], lw=2, label=f"{name} (Val)")
        axes[0].plot(ep, res["history"]["train_loss"], lw=1.2, linestyle="--", alpha=0.6)
        axes[1].plot(ep, res["history"]["val_acc"], lw=2, label=f"{name} (Test={res['test_top1_acc']:.2%})")
    axes[0].set_title("CNN Loss Curves (Dashed = Train)", fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].legend()
    axes[1].set_title("CNN Validation Accuracy", fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend(loc="lower right")
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "02_cnn_training_curves.png", dpi=150)
    plt.close(fig)

    # Save 47-class confusion matrix + top confused pairs for winning CNN
    best_preds = results[best_name]["y_pred"]
    cm = confusion_matrix(y_test_full, best_preds)
    cm_norm = cm.astype(np.float32) / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.8), gridspec_kw={"width_ratios": [1.6, 1]})
    sns.heatmap(
        cm_norm,
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        cbar=True,
        ax=axes[0],
    )
    axes[0].set_title(f"47-Class Normalized Confusion Matrix — {best_name}", fontweight="bold")
    axes[0].set_xlabel("Predicted")
    axes[0].set_ylabel("True")
    axes[0].tick_params(labelsize=7)

    # Extract top 10 off-diagonal confusion pairs (e.g., 0 vs O, 1 vs l, 5 vs S)
    off_diag = []
    for i in range(num_classes):
        for j in range(num_classes):
            if i != j and cm[i, j] > 0:
                off_diag.append((f"'{class_names[i]}' -> '{class_names[j]}'", int(cm[i, j])))
    off_diag.sort(key=lambda x: x[1], reverse=True)
    top_pairs = off_diag[:10]
    pair_df = pd.DataFrame(top_pairs, columns=["Confusion_Pair", "Count"])
    sns.barplot(data=pair_df, y="Confusion_Pair", x="Count", color="#e67e22", ax=axes[1])
    axes[1].set_title("Top 10 Ambiguous Character Confusions", fontweight="bold")
    axes[1].set_xlabel("Misclassified Count (out of 18,800)")
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "03_char_confusion_matrix.png", dpi=150)
    plt.close(fig)

    # Save best character CNN checkpoint
    ckpt_path = MODELS_DIR / "best_char_cnn.pt"
    torch.save(
        {
            "model_name": best_name,
            "state_dict": results[best_name]["state_dict"],
            "class_names": class_names,
            "num_classes": num_classes,
        },
        ckpt_path,
    )
    pd.DataFrame(comparison_rows).sort_values("Test_Top1_Accuracy", ascending=False).to_csv(
        REPORTS_DIR / "char_model_comparison.csv", index=False
    )

    return {
        "best_char_model": best_name,
        "best_char_model_path": str(ckpt_path),
        "char_models": {
            name: {k: round(float(v), 4) for k, v in res.items() if isinstance(v, (int, float))}
            for name, res in results.items()
        },
        "top_10_confused_pairs": [{"pair": p, "count": c} for p, c in top_pairs],
    }


def build_char_index(y: np.ndarray, class_names: list[str]) -> dict[str, np.ndarray]:
    """Map each EMNIST character to its image indices."""
    return {cname: np.where(y == idx)[0] for idx, cname in enumerate(class_names)}


def normalize_word_to_emnist(word: str, valid_chars: set[str]) -> str:
    """Map lowercase letters merged in EMNIST Balanced (e.g., c->C, o->O) to valid class chars."""
    out = []
    for ch in word:
        if ch == " " or ch in valid_chars:
            out.append(ch)
        elif ch.upper() in valid_chars:
            out.append(ch.upper())
    return "".join(out)


def generate_word_dataset(
    n_samples: int,
    images: np.ndarray,
    y: np.ndarray,
    class_names: list[str],
    seed: int,
) -> tuple[np.ndarray, list[str]]:
    """Synthesize realistic handwritten word & short phrase strips using EMNIST characters."""
    rng = np.random.default_rng(seed)
    char_index = build_char_index(y, class_names)
    valid_set = set(class_names)
    normalized_vocab = [normalize_word_to_emnist(w, valid_set) for w in WORD_VOCAB]

    strips, texts = [], []
    for i in range(n_samples):
        if i % 3 == 0:
            # Random 3-8 character alphanumeric sequence for generalization beyond fixed vocab
            length = int(rng.integers(3, 9))
            chars = list(rng.choice(class_names, size=length))
            if length >= 6 and rng.random() < 0.4:
                chars.insert(length // 2, " ")
            text = "".join(chars)
        else:
            text = str(rng.choice(normalized_vocab))
        strip, clean_text = synthesize_word_strip(text, char_index, images, rng=rng, target_height=32, fixed_width=256)
        strips.append(strip)
        texts.append(clean_text)

    return np.stack(strips)[:, None, :, :].astype(np.float32), texts


def ctc_greedy_decode(log_probs: torch.Tensor, ctc_vocab: list[str]) -> list[str]:
    """Greedy CTC decoding collapsing repeats and removing <blank> (index 0)."""
    preds = log_probs.argmax(dim=2).transpose(0, 1).cpu().numpy()  # (B, T)
    decoded = []
    for seq in preds:
        chars = []
        prev = -1
        for idx in seq:
            if idx != 0 and idx != prev:
                chars.append(ctc_vocab[idx])
            prev = int(idx)
        decoded.append("".join(chars).strip())
    return decoded


def train_crnn_word_model(ds: dict[str, np.ndarray]) -> dict[str, Any]:
    """Train & evaluate HandwrittenCRNN (CNN + BiLSTM + CTC) for word & phrase recognition."""
    class_names = ds["class_names"].tolist()
    # CTC vocab: 0 = <blank>, 1..47 = EMNIST characters, 48 = ' '
    ctc_vocab = ["<blank>"] + class_names + [" "]
    char_to_ctc = {ch: idx for idx, ch in enumerate(ctc_vocab)}

    print("\n--- Generating Synthetic Handwritten Word & Phrase Strips from EMNIST ---", flush=True)
    # Train/Val from X_train; Test strictly from X_test (zero character leakage)
    X_w_tr, txt_tr = generate_word_dataset(1800, ds["X_train"], ds["y_train"], class_names, seed=42)
    X_w_val, txt_val = generate_word_dataset(300, ds["X_train"], ds["y_train"], class_names, seed=101)
    X_w_test, txt_test = generate_word_dataset(360, ds["X_test"], ds["y_test"], class_names, seed=202)

    # Save 4 clean word/phrase sample PNGs for demo/tests
    word_sample_dir = SAMPLES_DIR / "words"
    word_sample_dir.mkdir(parents=True, exist_ok=True)
    test_char_idx = build_char_index(ds["y_test"], class_names)
    rng_samples = np.random.default_rng(777)
    for sample_label in ["CODE ALPHA", "HELLO WORLD", "AI 2026", "TASK 3"]:
        norm_label = normalize_word_to_emnist(sample_label, set(class_names))
        strip, _ = synthesize_word_strip(norm_label, test_char_idx, ds["X_test"], rng_samples, 32, 256)
        Image.fromarray((strip * 255).astype(np.uint8), mode="L").save(
            word_sample_dir / f"{sample_label.replace(' ', '_')}.png"
        )

    def encode_targets(texts: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        encoded = [torch.tensor([char_to_ctc[c] for c in t], dtype=torch.long) for t in texts]
        lengths = torch.tensor([len(e) for e in encoded], dtype=torch.long)
        return torch.cat(encoded), lengths

    model = HandwrittenCRNN(num_ctc_classes=len(ctc_vocab), hidden_size=96)
    ctc_loss_fn = nn.CTCLoss(blank=0, zero_infinity=True)
    batch_size = 64
    epochs = 14
    steps_per_epoch = int(np.ceil(len(X_w_tr) / batch_size))
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=2.5e-3, epochs=epochs, steps_per_epoch=steps_per_epoch
    )

    history = {"train_loss": [], "val_cer": [], "val_word_acc": []}
    best_cer = float("inf")
    best_state = None

    print(f"Training HandwrittenCRNN (train={len(X_w_tr)}, val={len(X_w_val)}, test={len(X_w_test)}, epochs={epochs})...", flush=True)
    for epoch in range(1, epochs + 1):
        model.train()
        perm = np.random.permutation(len(X_w_tr))
        tr_loss_sum = 0.0
        for start in range(0, len(X_w_tr), batch_size):
            batch_idx = perm[start : start + batch_size]
            bx = torch.from_numpy(X_w_tr[batch_idx])
            batch_texts = [txt_tr[i] for i in batch_idx]
            targets, target_lengths = encode_targets(batch_texts)

            optimizer.zero_grad()
            log_probs = model(bx)  # (T, B, C)
            input_lengths = torch.full((bx.size(0),), log_probs.size(0), dtype=torch.long)
            loss = ctc_loss_fn(log_probs, targets, input_lengths, target_lengths)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            scheduler.step()
            tr_loss_sum += float(loss.item()) * len(batch_idx)

        model.eval()
        with torch.no_grad():
            val_lp = model(torch.from_numpy(X_w_val))
            val_preds = ctc_greedy_decode(val_lp, ctc_vocab)

        total_edits = sum(levenshtein_distance(gt, pr) for gt, pr in zip(txt_val, val_preds))
        total_chars = max(sum(len(gt) for gt in txt_val), 1)
        val_cer = total_edits / total_chars
        val_word_acc = float(np.mean([gt == pr for gt, pr in zip(txt_val, val_preds)]))
        avg_loss = tr_loss_sum / len(X_w_tr)

        history["train_loss"].append(avg_loss)
        history["val_cer"].append(val_cer)
        history["val_word_acc"].append(val_word_acc)
        print(
            f"  CRNN Epoch {epoch:02d}/{epochs} | CTC Loss: {avg_loss:.4f} | Val CER: {val_cer:.4f} | Val Seq Acc: {val_word_acc:.4f}",
            flush=True,
        )

        if val_cer < best_cer:
            best_cer = val_cer
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        test_lp = model(torch.from_numpy(X_w_test))
        test_preds = ctc_greedy_decode(test_lp, ctc_vocab)

    test_edits = sum(levenshtein_distance(gt, pr) for gt, pr in zip(txt_test, test_preds))
    test_chars = max(sum(len(gt) for gt in txt_test), 1)
    test_cer = float(test_edits / test_chars)
    test_char_acc = 1.0 - test_cer
    test_seq_acc = float(np.mean([gt == pr for gt, pr in zip(txt_test, test_preds)]))

    print(
        f"CRNN Test (n={len(txt_test)}): Char Acc={test_char_acc:.4f} (CER={test_cer:.4f}) | Exact Word/Seq Acc={test_seq_acc:.4f}",
        flush=True,
    )

    # Plot CRNN learning curve + visual test predictions
    fig = plt.figure(figsize=(14, 7))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.35])
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])

    ep = range(1, epochs + 1)
    ax1.plot(ep, history["train_loss"], lw=2, color="#2980b9")
    ax1.set_title("CRNN Training CTC Loss", fontweight="bold")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("CTC Loss")

    ax2.plot(ep, [1.0 - c for c in history["val_cer"]], lw=2, label="Val Char Accuracy (1 - CER)", color="#27ae60")
    ax2.plot(ep, history["val_word_acc"], lw=2, label="Val Exact Sequence Accuracy", color="#8e44ad")
    ax2.set_title("CRNN Validation Sequence Recognition", fontweight="bold")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Score")
    ax2.legend(loc="lower right")

    sub_gs = gs[1, :].subgridspec(3, 2, hspace=0.55)
    for k in range(6):
        ax_img = fig.add_subplot(sub_gs[k // 2, k % 2])
        ax_img.imshow(X_w_test[k, 0], cmap="gray", aspect="auto")
        ok = txt_test[k] == test_preds[k]
        color = "#1e8449" if ok else "#c0392b"
        ax_img.set_title(f"True: '{txt_test[k]}' | CRNN Pred: '{test_preds[k]}'", color=color, fontsize=10, fontweight="bold")
        ax_img.axis("off")

    fig.suptitle("Sequence Extension: CRNN + CTC Word & Sentence Recognition", fontsize=14, fontweight="bold")
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "04_crnn_training_and_predictions.png", dpi=150)
    plt.close(fig)

    crnn_path = MODELS_DIR / "best_word_crnn.pt"
    torch.save(
        {
            "model_name": "HandwrittenCRNN",
            "state_dict": best_state,
            "ctc_vocab": ctc_vocab,
        },
        crnn_path,
    )

    return {
        "crnn_model_path": str(crnn_path),
        "test_strips": len(txt_test),
        "test_cer": round(test_cer, 4),
        "test_char_accuracy": round(test_char_acc, 4),
        "test_sequence_accuracy": round(test_seq_acc, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train EMNIST Character CNNs and Word CRNN.")
    parser.add_argument("--only", choices=["all", "char", "crnn"], default="all")
    args = parser.parse_args()

    set_seed(42)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)

    ds = download_and_prepare_emnist()
    summary: dict[str, Any] = {
        "dataset": {
            "name": "EMNIST Balanced (Digits + Uppercase + Lowercase Characters)",
            "total_train_available": int(len(ds["X_train"])),
            "total_test_evaluated": int(len(ds["X_test"])),
            "num_classes": int(len(ds["class_names"])),
            "classes": "".join(ds["class_names"].tolist()),
        }
    }

    if args.only in ("all", "char"):
        summary.update(train_character_models(ds))
    if args.only in ("all", "crnn"):
        summary["crnn_word_recognition"] = train_crnn_word_model(ds)

    summary_path = REPORTS_DIR / "evaluation_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved full evaluation summary -> {summary_path}", flush=True)


if __name__ == "__main__":
    main()
