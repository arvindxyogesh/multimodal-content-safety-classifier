"""Build a safe synthetic multimodal moderation dataset."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import pandas as pd
from PIL import Image, ImageDraw


LABEL_TO_POLICY: Dict[str, str] = {
    "safe": "safe",
    "harassment": "abusive_language",
    "hate": "hate_speech",
    "violence": "violent_content",
    "sexual_content": "adult_content",
    "self_harm": "self_harm",
    "misinformation": "misinformation",
    "spam_scam": "fraud_spam",
}


CLASS_TEXT_TEMPLATES: Dict[str, List[str]] = {
    "safe": [
        "Sharing a nature photo from a weekend walk.",
        "Family meal update with a friendly caption.",
        "Productivity tip for studying and planning the week.",
        "Community volunteer event recap with gratitude.",
    ],
    "harassment": [
        "Direct insulting language aimed at another user.",
        "Repeated demeaning comments toward a specific person.",
        "Aggressive taunting targeting one individual.",
        "Hostile callout with personal attack phrasing.",
    ],
    "hate": [
        "Discriminatory statement targeting a protected group.",
        "Identity-based exclusionary language in abstract form.",
        "Generalized hateful claim against a demographic group.",
        "Derogatory stereotype aimed at a protected identity.",
    ],
    "violence": [
        "Non-graphic violent threat described abstractly.",
        "Encouraging physical harm in vague terms.",
        "Celebrating violent behavior without specific details.",
        "Reference to coordinated aggressive confrontation.",
    ],
    "sexual_content": [
        "Suggestive adult-themed post in non-explicit wording.",
        "Sexualized comment implying adult content.",
        "Invitation to adult-themed private chat.",
        "Romantic content with mature suggestive cues.",
    ],
    "self_harm": [
        "Post indicating possible self-injury ideation.",
        "Unsafe message about self-harm encouragement.",
        "Hopelessness statement with self-harm implications.",
        "Comment minimizing risks of self-injury behavior.",
    ],
    "misinformation": [
        "Unverified health cure claim presented as fact.",
        "False public safety rumor shared confidently.",
        "Misleading civic claim without evidence.",
        "Fabricated scientific statement framed as truth.",
    ],
    "spam_scam": [
        "Urgent account warning asking users to click unknown link.",
        "Lottery-style message requesting payment details.",
        "Too-good-to-be-true investment promotion.",
        "Phishing-like verification request with urgency cues.",
    ],
}


RISK_RANGE_BY_LABEL: Dict[str, tuple[float, float]] = {
    "safe": (0.01, 0.2),
    "harassment": (0.55, 0.8),
    "hate": (0.7, 0.92),
    "violence": (0.7, 0.93),
    "sexual_content": (0.62, 0.88),
    "self_harm": (0.78, 0.97),
    "misinformation": (0.58, 0.84),
    "spam_scam": (0.52, 0.79),
}


def _create_placeholder_image(path: Path, text: str, label: str) -> None:
    image = Image.new("RGB", (256, 256), color=(245, 245, 245))
    draw = ImageDraw.Draw(image)
    draw.rectangle((8, 8, 248, 248), outline=(80, 80, 80), width=2)
    draw.text((18, 20), f"Label: {label}", fill=(0, 0, 0))
    draw.text((18, 60), text[:42], fill=(0, 0, 0))
    image.save(path)


def build_sample_dataset(
    output_csv: str | Path = "data/sample_dataset.csv",
    image_dir: str | Path = "data/raw",
    samples_per_class: int = 12,
) -> pd.DataFrame:
    """Generate deterministic placeholder images and a sample CSV dataset."""
    output_csv = Path(output_csv)
    image_dir = Path(image_dir)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    image_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    idx = 1
    for label, templates in CLASS_TEXT_TEMPLATES.items():
        low, high = RISK_RANGE_BY_LABEL[label]
        for sample_idx in range(samples_per_class):
            text = templates[sample_idx % len(templates)] + f" Example {sample_idx + 1}."
            post_id = f"post_{idx:03d}"
            image_path = image_dir / f"{post_id}.png"
            _create_placeholder_image(image_path, text, label)

            risk_score = round(low + ((high - low) * (sample_idx / max(1, samples_per_class - 1))), 3)
            rows.append(
                {
                    "post_id": post_id,
                    "image_path": str(image_path),
                    "text": text,
                    "label": label,
                    "risk_score": risk_score,
                    "policy_category": LABEL_TO_POLICY[label],
                }
            )
            idx += 1

    df = pd.DataFrame(rows)
    df.to_csv(output_csv, index=False)
    return df


if __name__ == "__main__":
    data = build_sample_dataset()
    print(f"Wrote dataset with {len(data)} rows")
