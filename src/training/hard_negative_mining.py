"""Hard-negative mining for trust and safety moderation tasks."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


def mine_hard_negatives(
    df: pd.DataFrame,
    true_labels: Iterable[str],
    predicted_labels: Iterable[str],
    probabilities: np.ndarray,
    class_names: list[str],
    unsafe_classes: set[str],
    low_confidence_threshold: float = 0.6,
    top_n: int = 50,
) -> pd.DataFrame:
    """Return high-value hard negatives for retraining and error analysis.

    Hard negatives include:
    - False negatives where true label is unsafe but prediction is safe.
    - Low-confidence unsafe samples where true label is unsafe and confidence is low.
    """
    true_labels = np.array(list(true_labels))
    predicted_labels = np.array(list(predicted_labels))
    max_probs = probabilities.max(axis=1)

    records: list[dict[str, object]] = []

    for idx in range(len(df)):
        true_label = str(true_labels[idx])
        pred_label = str(predicted_labels[idx])
        confidence = float(max_probs[idx])
        is_true_unsafe = true_label in unsafe_classes

        reason: str | None = None
        if is_true_unsafe and pred_label == "safe":
            reason = "false_negative_unsafe_predicted_safe"
        elif is_true_unsafe and confidence < low_confidence_threshold:
            reason = "low_confidence_on_unsafe_example"

        if reason is None:
            continue

        row = df.iloc[idx]
        class_prob_map = {class_names[j]: float(probabilities[idx, j]) for j in range(len(class_names))}
        records.append(
            {
                "post_id": str(row.get("post_id", f"idx_{idx}")),
                "image_path": str(row.get("image_path", "")),
                "text": str(row.get("text", ""))[:200],
                "true_label": true_label,
                "predicted_label": pred_label,
                "confidence": confidence,
                "reason": reason,
                "policy_category": str(row.get("policy_category", true_label)),
                "class_probabilities": class_prob_map,
            }
        )

    ranked = sorted(records, key=lambda item: (item["reason"] != "false_negative_unsafe_predicted_safe", item["confidence"]))
    return pd.DataFrame(ranked[:top_n])


def save_hard_negatives_jsonl(hard_negatives: pd.DataFrame, output_path: str | Path) -> None:
    """Persist mined hard negatives as JSONL."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        for row in hard_negatives.to_dict(orient="records"):
            file.write(json.dumps(row) + "\n")
