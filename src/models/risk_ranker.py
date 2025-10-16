"""Risk ranking utilities for moderation queues."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import pandas as pd


@dataclass
class RankedPost:
    post_id: str
    predicted_label: str
    risk_score: float
    uncertainty: float
    final_priority: float


class RiskRanker:
    """Rank posts using risk probability, uncertainty, and policy severity."""

    def __init__(self, severity_weights: Dict[str, float]) -> None:
        self.severity_weights = severity_weights

    @staticmethod
    def uncertainty_from_probs(probabilities: np.ndarray) -> np.ndarray:
        max_prob = probabilities.max(axis=1)
        return 1.0 - max_prob

    def rank_posts(
        self,
        df: pd.DataFrame,
        probabilities: np.ndarray,
        predicted_labels: List[str],
        top_k: int = 10,
    ) -> List[RankedPost]:
        uncertainty = self.uncertainty_from_probs(probabilities)
        max_probs = probabilities.max(axis=1)

        severity = np.array([self.severity_weights.get(label, 0.5) for label in predicted_labels], dtype=np.float32)
        final_priority = 0.6 * max_probs + 0.25 * uncertainty + 0.15 * severity

        ranked_idx = np.argsort(-final_priority)[:top_k]
        ranked: List[RankedPost] = []
        for idx in ranked_idx:
            ranked.append(
                RankedPost(
                    post_id=str(df.iloc[idx]["post_id"]),
                    predicted_label=predicted_labels[idx],
                    risk_score=float(max_probs[idx]),
                    uncertainty=float(uncertainty[idx]),
                    final_priority=float(final_priority[idx]),
                )
            )
        return ranked

    @staticmethod
    def high_recall_filter(probabilities: np.ndarray, threshold: float) -> np.ndarray:
        """Mark rows for moderation queue based on low threshold high-recall policy."""
        return probabilities.max(axis=1) >= threshold
