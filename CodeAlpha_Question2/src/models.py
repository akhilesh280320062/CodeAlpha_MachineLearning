"""PyTorch deep learning architectures for Speech Emotion Recognition."""

from __future__ import annotations

import torch
import torch.nn as nn


class TemporalAttentionPool(nn.Module):
    """Learnable attention pooling over sequence time steps (B, T, H) -> (B, H)."""

    def __init__(self, hidden_dim: int):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weights = torch.softmax(self.attn(x), dim=1)  # (B, T, 1)
        return torch.sum(weights * x, dim=1)


class Emotion1DCNN(nn.Module):
    """Temporal 1D CNN with residual-style conv blocks and dual global pooling."""

    def __init__(self, in_features: int, num_classes: int, dropout: float = 0.35):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_features, 128, kernel_size=5, padding=2),
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.MaxPool1d(2),
            nn.Dropout(dropout * 0.5),
            nn.Conv1d(128, 192, kernel_size=5, padding=2),
            nn.BatchNorm1d(192),
            nn.GELU(),
            nn.MaxPool1d(2),
            nn.Dropout(dropout * 0.75),
            nn.Conv1d(192, 256, kernel_size=3, padding=1),
            nn.BatchNorm1d(256),
            nn.GELU(),
        )
        self.head = nn.Sequential(
            nn.Linear(256 * 2, 128),
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, F, T)
        h = self.net(x)
        avg_pool = h.mean(dim=-1)
        max_pool = h.amax(dim=-1)
        return self.head(torch.cat([avg_pool, max_pool], dim=1))


class EmotionBiLSTM(nn.Module):
    """Bidirectional LSTM with temporal attention pooling over acoustic frames."""

    def __init__(
        self,
        in_features: int,
        num_classes: int,
        hidden_size: int = 128,
        num_layers: int = 2,
        dropout: float = 0.35,
    ):
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(in_features, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
        )
        self.lstm = nn.LSTM(
            input_size=128,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.attn_pool = TemporalAttentionPool(hidden_size * 2)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size * 2, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, F, T) -> (B, T, F)
        seq = x.transpose(1, 2)
        seq = self.input_proj(seq)
        out, _ = self.lstm(seq)
        pooled = self.attn_pool(out)
        return self.classifier(pooled)


class EmotionCNNBiLSTM(nn.Module):
    """Hybrid CNN + BiLSTM + Temporal Attention for local spectral + global prosodic modeling."""

    def __init__(
        self,
        in_features: int,
        num_classes: int,
        hidden_size: int = 128,
        dropout: float = 0.35,
    ):
        super().__init__()
        self.conv_frontend = nn.Sequential(
            nn.Conv1d(in_features, 128, kernel_size=5, padding=2),
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.MaxPool1d(2),
            nn.Dropout(dropout * 0.5),
            nn.Conv1d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.MaxPool1d(2),
            nn.Dropout(dropout * 0.5),
        )
        self.bilstm = nn.LSTM(
            input_size=128,
            hidden_size=hidden_size,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=dropout,
        )
        self.attn_pool = TemporalAttentionPool(hidden_size * 2)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size * 2, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, F, T)
        conv_out = self.conv_frontend(x)  # (B, 128, T//4)
        seq = conv_out.transpose(1, 2)  # (B, T//4, 128)
        lstm_out, _ = self.bilstm(seq)
        pooled = self.attn_pool(lstm_out)
        return self.classifier(pooled)


def build_model(model_name: str, in_features: int, num_classes: int) -> nn.Module:
    """Factory function for supported Speech Emotion Recognition architectures."""
    registry = {
        "CNN (1D Temporal)": lambda: Emotion1DCNN(in_features, num_classes),
        "BiLSTM + Attention": lambda: EmotionBiLSTM(in_features, num_classes),
        "CNN-BiLSTM Hybrid": lambda: EmotionCNNBiLSTM(in_features, num_classes),
    }
    if model_name not in registry:
        raise ValueError(f"Unknown model_name '{model_name}'. Available: {list(registry)}")
    return registry[model_name]()
