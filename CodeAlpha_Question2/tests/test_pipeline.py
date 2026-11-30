"""Automated unit tests for audio feature extraction, PyTorch models, and inference."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import torch

BASE_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = BASE_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from audio_features import (  # noqa: E402
    DEFAULT_SR,
    FEATURE_DIM,
    TARGET_FRAMES,
    extract_speech_features,
    pad_or_crop_frames,
)
from models import build_model  # noqa: E402
from predict import DEFAULT_MODEL_PATH, SAMPLES_DIR, load_checkpoint, predict_audio  # noqa: E402


class TestSpeechEmotionPipeline(unittest.TestCase):
    """Verify signal processing, model forward passes, and saved checkpoint inference."""

    def test_mfcc_extraction_shape_and_finite_values(self):
        t = np.linspace(0, 2.0, DEFAULT_SR * 2, endpoint=False, dtype=np.float32)
        sine_wave = 0.5 * np.sin(2.0 * np.pi * 440.0 * t)
        out = extract_speech_features(sine_wave, sr=DEFAULT_SR)
        padded = pad_or_crop_frames(out["features"], TARGET_FRAMES)

        self.assertEqual(padded.shape, (FEATURE_DIM, TARGET_FRAMES))
        self.assertTrue(np.isfinite(padded).all(), "Extracted features must not contain NaN/Inf")

    def test_all_deep_learning_architectures_forward_pass(self):
        x = torch.randn(4, FEATURE_DIM, TARGET_FRAMES)
        for name in ["CNN (1D Temporal)", "BiLSTM + Attention", "CNN-BiLSTM Hybrid"]:
            model = build_model(name, in_features=FEATURE_DIM, num_classes=7)
            logits = model(x)
            self.assertEqual(logits.shape, (4, 7))

    def test_saved_checkpoint_and_sample_predictions(self):
        self.assertTrue(DEFAULT_MODEL_PATH.exists(), "Saved PyTorch checkpoint should exist")
        bundle = load_checkpoint(DEFAULT_MODEL_PATH)
        sample_wavs = sorted(SAMPLES_DIR.glob("*.wav"))
        self.assertGreater(len(sample_wavs), 0, "Sample WAV clips should exist in samples/")

        res = predict_audio(sample_wavs[0], model_bundle=bundle)
        self.assertIn("predicted_emotion", res)
        self.assertAlmostEqual(sum(res["probabilities"].values()), 1.0, places=2)


if __name__ == "__main__":
    unittest.main()
