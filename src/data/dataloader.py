"""Dataset and dataloader abstractions."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset


@dataclass
class FeatureBatch:
    text_embeddings: torch.Tensor
    image_embeddings: torch.Tensor
    labels: torch.Tensor


class MultimodalFeatureDataset(Dataset):
    """Dataset for precomputed text/image embeddings and labels."""

    def __init__(self, text_embeddings: torch.Tensor, image_embeddings: torch.Tensor, labels: torch.Tensor) -> None:
        if not (len(text_embeddings) == len(image_embeddings) == len(labels)):
            raise ValueError("All tensors must have matching first dimension")
        self.text_embeddings = text_embeddings
        self.image_embeddings = image_embeddings
        self.labels = labels

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return {
            "text_embeddings": self.text_embeddings[idx],
            "image_embeddings": self.image_embeddings[idx],
            "label": self.labels[idx],
        }


def create_feature_dataloader(dataset: MultimodalFeatureDataset, batch_size: int, shuffle: bool) -> DataLoader:
    """Create a dataloader for feature tensors."""
    return DataLoader(dataset=dataset, batch_size=batch_size, shuffle=shuffle)


def load_dataset_csv(path: str | Path) -> pd.DataFrame:
    """Read dataset CSV."""
    return pd.read_csv(path)
