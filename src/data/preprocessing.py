"""Text/image preprocessing helpers."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split


_ALLOWED_CHARS = re.compile(r"[^a-zA-Z0-9\s.,!?'-]")
_MULTI_SPACE = re.compile(r"\s+")


@dataclass
class LabelEncoderWrapper:
    """Simple deterministic label encoder wrapper."""

    class_to_idx: Dict[str, int]

    @classmethod
    def fit(cls, labels: List[str]) -> "LabelEncoderWrapper":
        unique_labels = sorted(set(labels))
        return cls(class_to_idx={label: idx for idx, label in enumerate(unique_labels)})

    def transform(self, labels: List[str]) -> np.ndarray:
        return np.array([self.class_to_idx[label] for label in labels], dtype=np.int64)

    def inverse_transform(self, ids: List[int] | np.ndarray) -> List[str]:
        idx_to_class = {idx: label for label, idx in self.class_to_idx.items()}
        return [idx_to_class[int(idx)] for idx in ids]


def clean_text(text: str) -> str:
    """Clean text while keeping benign punctuation useful for context."""
    text = text.lower().strip()
    text = _ALLOWED_CHARS.sub(" ", text)
    text = _MULTI_SPACE.sub(" ", text)
    return text.strip()


def load_and_resize_image(image_path: str | Path, image_size: int = 224) -> np.ndarray:
    """Load image, convert to RGB, and resize."""
    image = Image.open(image_path).convert("RGB")
    image = image.resize((image_size, image_size))
    return np.array(image, dtype=np.uint8)


def split_dataset(
    df: pd.DataFrame,
    train_size: float,
    val_size: float,
    test_size: float,
    seed: int,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split dataset into train/val/test splits."""
    if not np.isclose(train_size + val_size + test_size, 1.0):
        raise ValueError("train/val/test sizes must sum to 1.0")

    stratify_labels = df["label"] if df["label"].value_counts().min() >= 2 else None
    train_df, temp_df = train_test_split(
        df,
        test_size=(1.0 - train_size),
        random_state=seed,
        stratify=stratify_labels,
    )

    relative_val = val_size / (val_size + test_size)
    temp_stratify = temp_df["label"] if temp_df["label"].value_counts().min() >= 2 else None
    val_df, test_df = train_test_split(
        temp_df,
        test_size=(1.0 - relative_val),
        random_state=seed,
        stratify=temp_stratify,
    )
    return train_df.reset_index(drop=True), val_df.reset_index(drop=True), test_df.reset_index(drop=True)
