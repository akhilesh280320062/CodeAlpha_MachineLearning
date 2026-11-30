"""PyTorch CNN architectures for single-character recognition and CRNN for word/sentence OCR."""

from __future__ import annotations

import torch
import torch.nn as nn


class BaselineCNN(nn.Module):
    """Lightweight 2-layer CNN baseline for 28x28 handwritten character classification."""

    def __init__(self, num_classes: int = 47, dropout: float = 0.25):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(64 * 7 * 7, 192),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(192, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


class ResidualConvBlock(nn.Module):
    """Two-layer residual CNN block with BatchNorm and GELU."""

    def __init__(self, channels: int, dropout: float = 0.1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.GELU(),
            nn.Dropout2d(dropout),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.block(x))


class CharResCNN(nn.Module):
    """Compact Residual CNN with BatchNorm and Global Avg+Max Pooling for 47-class EMNIST OCR."""

    def __init__(self, num_classes: int = 47, dropout: float = 0.25):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.GELU(),
        )
        self.stage1 = nn.Sequential(
            ResidualConvBlock(32, dropout=0.05),
            nn.MaxPool2d(2),  # 14x14
        )
        self.stage2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.GELU(),
            ResidualConvBlock(64, dropout=0.08),
            nn.MaxPool2d(2),  # 7x7
        )
        self.stage3 = nn.Sequential(
            nn.Conv2d(64, 112, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(112),
            nn.GELU(),
            nn.MaxPool2d(2),  # 3x3
        )
        self.head = nn.Sequential(
            nn.Linear(112 * 2, 192),
            nn.BatchNorm1d(192),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(192, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        h = self.stage1(h)
        h = self.stage2(h)
        h = self.stage3(h)
        avg_pool = h.mean(dim=(2, 3))
        max_pool = h.amax(dim=(2, 3))
        return self.head(torch.cat([avg_pool, max_pool], dim=1))


class HandwrittenCRNN(nn.Module):
    """Convolutional Recurrent Neural Network (CNN + BiLSTM + CTC) for word/sentence recognition.

    Input shape: (B, 1, 32, W)
    Output shape: (T, B, num_ctc_classes) log-probabilities where class 0 is CTC <blank>.
    """

    def __init__(self, num_ctc_classes: int, hidden_size: int = 96):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.MaxPool2d((2, 2)),  # (32, 16, W/2)
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.MaxPool2d((2, 2)),  # (64, 8, W/4)
            nn.Conv2d(64, 96, kernel_size=3, padding=1),
            nn.BatchNorm2d(96),
            nn.GELU(),
            nn.MaxPool2d((2, 1)),  # (96, 4, W/4)
            nn.Conv2d(96, 128, kernel_size=(4, 1)),  # collapse height 4 -> 1: (128, 1, W/4)
            nn.BatchNorm2d(128),
            nn.GELU(),
        )
        self.rnn = nn.LSTM(
            input_size=128,
            hidden_size=hidden_size,
            num_layers=2,
            bidirectional=True,
            batch_first=False,
            dropout=0.2,
        )
        self.fc = nn.Linear(hidden_size * 2, num_ctc_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 1, 32, W)
        conv = self.cnn(x)  # (B, 160, 1, T)
        seq = conv.squeeze(2).permute(2, 0, 1)  # (T, B, 160)
        rnn_out, _ = self.rnn(seq)  # (T, B, 2*H)
        logits = self.fc(rnn_out)  # (T, B, C)
        return torch.log_softmax(logits, dim=2)


def build_char_model(model_name: str, num_classes: int = 47) -> nn.Module:
    """Factory for single-character classification models."""
    registry = {
        "Baseline CNN": lambda: BaselineCNN(num_classes=num_classes),
        "Residual CNN (CharResCNN)": lambda: CharResCNN(num_classes=num_classes),
    }
    if model_name not in registry:
        raise ValueError(f"Unknown model_name '{model_name}'. Available: {list(registry)}")
    return registry[model_name]()
