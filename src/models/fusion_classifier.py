"""Baseline and multimodal fusion classifiers."""

from __future__ import annotations

import torch
from torch import nn


class TextMLPClassifier(nn.Module):
    """Text-only baseline classifier."""

    def __init__(self, text_dim: int, hidden_dim: int, num_classes: int) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(text_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, text_embeddings: torch.Tensor) -> torch.Tensor:
        return self.network(text_embeddings)


class ImageMLPClassifier(nn.Module):
    """Image-only baseline classifier."""

    def __init__(self, image_dim: int, hidden_dim: int, num_classes: int) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(image_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, image_embeddings: torch.Tensor) -> torch.Tensor:
        return self.network(image_embeddings)


class MultimodalFusionClassifier(nn.Module):
    """Simple concatenation fusion model."""

    def __init__(
        self,
        text_dim: int,
        image_dim: int,
        hidden_dim: int,
        num_classes: int,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(text_dim + image_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_classes),
        )

    def forward(self, text_embeddings: torch.Tensor, image_embeddings: torch.Tensor) -> torch.Tensor:
        combined = torch.cat([text_embeddings, image_embeddings], dim=1)
        return self.network(combined)

    @staticmethod
    def predict_proba(logits: torch.Tensor) -> torch.Tensor:
        return torch.softmax(logits, dim=1)
