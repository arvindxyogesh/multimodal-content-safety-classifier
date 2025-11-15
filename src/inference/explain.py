"""Structured rationale generation for moderation decisions."""

from __future__ import annotations

from typing import Dict


def moderation_rationale_template(
    text: str,
    predicted_label: str,
    risk_score: float,
    uncertainty: float,
) -> Dict[str, str | float]:
    """Return a safe, structured reasoning template for human reviewers."""
    return {
        "observed_visual_signals": "Placeholder visual cues from uploaded image were evaluated via CLIP embeddings.",
        "observed_text_signals": f"Text indicators from the post were analyzed: '{text[:140]}'.",
        "likely_policy_category": predicted_label,
        "uncertainty": round(float(uncertainty), 4),
        "final_label": predicted_label,
        "risk_score": round(float(risk_score), 4),
    }
