"""Inference utility for predicting speech emotion from WAV audio files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from audio_features import extract_speech_features, load_wav, pad_or_crop_frames
from models import build_model

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = BASE_DIR / "models" / "best_emotion_model.pt"
SAMPLES_DIR = BASE_DIR / "samples"


def load_checkpoint(model_path: Path = DEFAULT_MODEL_PATH) -> tuple[torch.nn.Module, dict[str, Any]]:
    """Load the saved PyTorch emotion model and normalization metadata."""
    if not model_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found at {model_path}. Run 'python src/train_evaluate.py' first."
        )
    ckpt = torch.load(model_path, map_location="cpu", weights_only=False)
    model = build_model(
        ckpt["model_name"],
        in_features=int(ckpt["in_features"]),
        num_classes=len(ckpt["class_names"]),
    )
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


def predict_audio(wav_path: str | Path, model_bundle=None) -> dict[str, Any]:
    """Predict the emotion probabilities and top label for a WAV file."""
    if model_bundle is None:
        model, ckpt = load_checkpoint()
    else:
        model, ckpt = model_bundle

    audio, sr = load_wav(wav_path)
    extracted = extract_speech_features(audio, sr=sr)
    feat = pad_or_crop_frames(extracted["features"], int(ckpt["target_frames"]))

    norm_feat = (feat - ckpt["feat_mean"][0]) / ckpt["feat_std"][0]
    tensor = torch.from_numpy(norm_feat[None, :, :].astype(np.float32))

    with torch.no_grad():
        probs = torch.softmax(model(tensor), dim=1).numpy()[0]

    class_names: list[str] = ckpt["class_names"]
    ranked = sorted(
        [(cname, float(prob)) for cname, prob in zip(class_names, probs)],
        key=lambda x: x[1],
        reverse=True,
    )
    top_emotion, top_conf = ranked[0]
    return {
        "file": str(Path(wav_path).name),
        "predicted_emotion": top_emotion,
        "confidence": round(top_conf, 4),
        "probabilities": {cname: round(prob, 4) for cname, prob in ranked},
        "model_used": ckpt["model_name"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict human emotion from a speech WAV file.")
    parser.add_argument("--wav", type=Path, help="Path to input WAV file.")
    args = parser.parse_args()

    bundle = load_checkpoint()
    if args.wav:
        print(json.dumps(predict_audio(args.wav, model_bundle=bundle), indent=2))
        return

    sample_files = sorted(SAMPLES_DIR.glob("*.wav"))
    if not sample_files:
        print("No sample WAV files found in samples/. Provide --wav <path.wav>.")
        return

    for wav_file in sample_files:
        res = predict_audio(wav_file, model_bundle=bundle)
        print(
            f"{res['file']:25s} -> predicted={res['predicted_emotion']:10s} "
            f"(confidence={res['confidence']:.2%})"
        )


if __name__ == "__main__":
    main()
