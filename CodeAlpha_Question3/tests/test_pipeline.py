"""Automated unit tests for image preprocessing, CNN/CRNN models, and inference."""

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

from image_processing import preprocess_character_image, preprocess_word_image  # noqa: E402
from models import HandwrittenCRNN, build_char_model  # noqa: E402
from predict import (  # noqa: E402
    DEFAULT_CHAR_MODEL_PATH,
    DEFAULT_CRNN_MODEL_PATH,
    SAMPLES_DIR,
    load_char_checkpoint,
    load_crnn_checkpoint,
    predict_character,
    predict_word,
)


class TestHandwrittenOCR(unittest.TestCase):
    """Verify preprocessing polarity handling, CNN/CRNN shapes, and saved checkpoints."""

    def test_preprocessing_auto_inverts_white_paper_image(self):
        # Simulate dark stroke on white paper (255 background, 0 ink)
        paper = np.full((64, 64), 255, dtype=np.uint8)
        paper[16:48, 28:36] = 0
        out = preprocess_character_image(paper, size=28)
        self.assertEqual(out.shape, (28, 28))
        self.assertGreater(out[14, 14], 0.5, "Foreground ink should be bright after normalization")
        self.assertLess(out[0, 0], 0.1, "Background border should be dark (0)")

        word_strip = preprocess_word_image(paper, target_height=32, fixed_width=256)
        self.assertEqual(word_strip.shape, (32, 256))

    def test_cnn_and_crnn_forward_shapes(self):
        x_char = torch.randn(4, 1, 28, 28)
        for name in ["Baseline CNN", "Residual CNN (CharResCNN)"]:
            m = build_char_model(name, num_classes=47)
            self.assertEqual(m(x_char).shape, (4, 47))

        crnn = HandwrittenCRNN(num_ctc_classes=49)
        x_word = torch.randn(3, 1, 32, 256)
        out = crnn(x_word)
        self.assertEqual(out.shape[1:], (3, 49))

    @unittest.skipUnless(
        DEFAULT_CHAR_MODEL_PATH.exists() and DEFAULT_CRNN_MODEL_PATH.exists(),
        "Model checkpoints not yet trained; run 'python src/train_evaluate.py' to generate them.",
    )
    def test_saved_checkpoints_and_sample_inference(self):
        self.assertTrue(DEFAULT_CHAR_MODEL_PATH.exists())
        self.assertTrue(DEFAULT_CRNN_MODEL_PATH.exists())
        char_bundle = load_char_checkpoint()
        crnn_bundle = load_crnn_checkpoint()

        char_samples = sorted((SAMPLES_DIR / "chars").glob("*.png"))
        word_samples = sorted((SAMPLES_DIR / "words").glob("*.png"))
        self.assertGreater(len(char_samples), 0)
        self.assertGreater(len(word_samples), 0)

        c_res = predict_character(char_samples[0], char_bundle=char_bundle)
        self.assertIn("predicted_character", c_res)
        self.assertEqual(len(c_res["top_3"]), 3)

        w_res = predict_word(word_samples[0], crnn_bundle=crnn_bundle, char_bundle=char_bundle)
        self.assertTrue(len(w_res["crnn_prediction"]) > 0)


if __name__ == "__main__":
    unittest.main()
