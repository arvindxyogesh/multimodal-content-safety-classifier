"""Evaluation entrypoints."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from src.training.metrics import compute_metrics


def evaluate_and_save(
    labels: np.ndarray,
    predictions: np.ndarray,
    probabilities: np.ndarray,
    class_names: List[str],
    high_risk_class_ids: List[int],
    metrics_path: str | Path,
    confusion_matrix_path: str | Path,
) -> Dict[str, object]:
    """Evaluate classifier and persist metrics + confusion matrix artifact."""
    metrics = compute_metrics(
        labels=labels,
        predictions=predictions,
        probabilities=probabilities,
        class_names=class_names,
        high_risk_class_ids=high_risk_class_ids,
    )

    metrics_path = Path(metrics_path)
    confusion_matrix_path = Path(confusion_matrix_path)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    confusion_matrix_path.parent.mkdir(parents=True, exist_ok=True)

    with metrics_path.open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)

    cm = np.array(metrics["confusion_matrix"])
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names)
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    plt.savefig(confusion_matrix_path)
    plt.close()

    return metrics
