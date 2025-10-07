"""Evaluation metrics for trust and safety."""

from __future__ import annotations

from typing import Dict, List

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support, roc_auc_score


def expected_calibration_error(probabilities: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    """Compute expected calibration error (ECE)."""
    confidences = probabilities.max(axis=1)
    predictions = probabilities.argmax(axis=1)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        in_bin = (confidences >= bin_edges[i]) & (confidences < bin_edges[i + 1])
        if not np.any(in_bin):
            continue
        bin_acc = np.mean(predictions[in_bin] == labels[in_bin])
        bin_conf = np.mean(confidences[in_bin])
        ece += np.abs(bin_acc - bin_conf) * np.mean(in_bin)
    return float(ece)


def recall_at_k(labels: np.ndarray, high_risk_scores: np.ndarray, high_risk_mask: np.ndarray, k: int) -> float:
    """Recall@k over high-risk subset."""
    ranked_indices = np.argsort(-high_risk_scores)[:k]
    true_positives = np.sum(high_risk_mask[ranked_indices])
    total_high_risk = np.sum(high_risk_mask)
    if total_high_risk == 0:
        return 0.0
    return float(true_positives / total_high_risk)


def compute_metrics(
    labels: np.ndarray,
    predictions: np.ndarray,
    probabilities: np.ndarray,
    class_names: List[str],
    high_risk_class_ids: List[int],
    k: int = 5,
) -> Dict[str, float | Dict[str, float] | List[List[int]]]:
    """Compute standard and trust-and-safety-oriented metrics."""
    accuracy = accuracy_score(labels, predictions)
    macro_f1 = f1_score(labels, predictions, average="macro")

    precision, recall, _, _ = precision_recall_fscore_support(
        labels, predictions, labels=np.arange(len(class_names)), zero_division=0
    )

    metrics: Dict[str, float | Dict[str, float] | List[List[int]]] = {
        "accuracy": float(accuracy),
        "macro_f1": float(macro_f1),
        "per_class_precision": {class_names[i]: float(precision[i]) for i in range(len(class_names))},
        "per_class_recall": {class_names[i]: float(recall[i]) for i in range(len(class_names))},
        "confusion_matrix": confusion_matrix(labels, predictions).tolist(),
        "ece": expected_calibration_error(probabilities, labels),
    }

    high_risk_mask = np.isin(labels, high_risk_class_ids)
    high_risk_scores = probabilities[:, high_risk_class_ids].max(axis=1) if high_risk_class_ids else probabilities.max(axis=1)
    metrics["recall_at_k"] = recall_at_k(labels, high_risk_scores, high_risk_mask, k=k)

    try:
        metrics["roc_auc_ovr"] = float(roc_auc_score(labels, probabilities, multi_class="ovr", average="macro"))
    except ValueError:
        metrics["roc_auc_ovr"] = 0.0

    return metrics
