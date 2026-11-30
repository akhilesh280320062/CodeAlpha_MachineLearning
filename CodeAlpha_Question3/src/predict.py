"""Inference utility for handwritten single-character CNN and word/sentence CRNN models."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from image_processing import (
    preprocess_character_image,
    preprocess_word_image,
    segment_word_characters,
)
from models import HandwrittenCRNN, build_char_model

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_CHAR_MODEL_PATH = BASE_DIR / "models" / "best_char_cnn.pt"
DEFAULT_CRNN_MODEL_PATH = BASE_DIR / "models" / "best_word_crnn.pt"
SAMPLES_DIR = BASE_DIR / "samples"


def load_char_checkpoint(model_path: Path = DEFAULT_CHAR_MODEL_PATH) -> tuple[torch.nn.Module, dict[str, Any]]:
    """Load the saved single-character CNN checkpoint."""
    if not model_path.exists():
        raise FileNotFoundError(
            f"Character CNN checkpoint not found at {model_path}. Run 'python src/train_evaluate.py' first."
        )
    ckpt = torch.load(model_path, map_location="cpu", weights_only=False)
    model = build_char_model(ckpt["model_name"], num_classes=int(ckpt["num_classes"]))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


def load_crnn_checkpoint(model_path: Path = DEFAULT_CRNN_MODEL_PATH) -> tuple[HandwrittenCRNN, dict[str, Any]]:
    """Load the saved CRNN word/sentence sequence recognition checkpoint."""
    if not model_path.exists():
        raise FileNotFoundError(
            f"Word CRNN checkpoint not found at {model_path}. Run 'python src/train_evaluate.py' first."
        )
    ckpt = torch.load(model_path, map_location="cpu", weights_only=False)
    model = HandwrittenCRNN(num_ctc_classes=len(ckpt["ctc_vocab"]))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


def predict_character(
    image: Image.Image | np.ndarray | str | Path,
    char_bundle=None,
) -> dict[str, Any]:
    """Preprocess an image to 28x28 and return top-3 predicted characters."""
    if char_bundle is None:
        model, ckpt = load_char_checkpoint()
    else:
        model, ckpt = char_bundle

    if isinstance(image, (str, Path)):
        img = Image.open(image)
    else:
        img = image

    norm_28 = preprocess_character_image(img, size=28)
    tensor = torch.from_numpy(norm_28[None, None, :, :].astype(np.float32))
    with torch.no_grad():
        probs = torch.softmax(model(tensor), dim=1).numpy()[0]

    class_names: list[str] = ckpt["class_names"]
    top_indices = np.argsort(probs)[::-1][:3]
    top3 = [
        {"character": class_names[int(i)], "confidence": round(float(probs[int(i)]), 4)}
        for i in top_indices
    ]
    return {
        "predicted_character": top3[0]["character"],
        "confidence": top3[0]["confidence"],
        "top_3": top3,
        "model_used": ckpt["model_name"],
        "preprocessed_image": norm_28,
    }


def predict_word(
    image: Image.Image | np.ndarray | str | Path,
    crnn_bundle=None,
    char_bundle=None,
) -> dict[str, Any]:
    """Recognize a handwritten word/phrase using CRNN+CTC and segmented-CNN fallback."""
    if crnn_bundle is None:
        crnn_model, crnn_ckpt = load_crnn_checkpoint()
    else:
        crnn_model, crnn_ckpt = crnn_bundle

    if isinstance(image, (str, Path)):
        img = Image.open(image)
    else:
        img = image

    strip = preprocess_word_image(img, target_height=32, fixed_width=256)
    tensor = torch.from_numpy(strip[None, None, :, :].astype(np.float32))
    with torch.no_grad():
        log_probs = crnn_model(tensor)  # (T, 1, C)

    ctc_vocab: list[str] = crnn_ckpt["ctc_vocab"]
    seq = log_probs.argmax(dim=2).squeeze(1).numpy()
    chars = []
    prev = -1
    for idx in seq:
        if idx != 0 and idx != prev:
            chars.append(ctc_vocab[int(idx)])
        prev = int(idx)
    crnn_text = "".join(chars).strip()

    segmented_text = ""
    segmented_crops = segment_word_characters(img)
    if char_bundle is not None and segmented_crops:
        char_model, char_ckpt = char_bundle
        class_names = char_ckpt["class_names"]
        batch = torch.from_numpy(np.stack(segmented_crops)[:, None, :, :].astype(np.float32))
        with torch.no_grad():
            c_preds = char_model(batch).argmax(dim=1).numpy()
        segmented_text = "".join(class_names[int(i)] for i in c_preds)

    return {
        "crnn_prediction": crnn_text,
        "segmented_cnn_prediction": segmented_text,
        "num_segmented_components": len(segmented_crops),
        "preprocessed_strip": strip,
        "segmented_crops": segmented_crops,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Handwritten Character & Word Recognition CLI.")
    parser.add_argument("--mode", choices=["demo", "char", "word"], default="demo")
    parser.add_argument("--image", type=Path, help="Path to an input image.")
    args = parser.parse_args()

    char_bundle = load_char_checkpoint()
    crnn_bundle = load_crnn_checkpoint()

    if args.mode == "char":
        if not args.image:
            raise SystemExit("Provide --image for --mode char")
        res = predict_character(args.image, char_bundle=char_bundle)
        res.pop("preprocessed_image", None)
        print(json.dumps(res, indent=2))
        return

    if args.mode == "word":
        if not args.image:
            raise SystemExit("Provide --image for --mode word")
        res = predict_word(args.image, crnn_bundle=crnn_bundle, char_bundle=char_bundle)
        res.pop("preprocessed_strip", None)
        res.pop("segmented_crops", None)
        print(json.dumps(res, indent=2))
        return

    print("=== Sample Character Predictions (CNN) ===")
    for p in sorted((SAMPLES_DIR / "chars").glob("*.png")):
        res = predict_character(p, char_bundle=char_bundle)
        print(f"  {p.name:15s} -> '{res['predicted_character']}' (conf={res['confidence']:.2%})")

    print("\n=== Sample Word / Phrase Predictions (CRNN + CTC) ===")
    for p in sorted((SAMPLES_DIR / "words").glob("*.png")):
        res = predict_word(p, crnn_bundle=crnn_bundle, char_bundle=char_bundle)
        print(
            f"  {p.name:18s} -> CRNN='{res['crnn_prediction']}' | "
            f"Segmented-CNN='{res['segmented_cnn_prediction']}'"
        )


if __name__ == "__main__":
    main()
