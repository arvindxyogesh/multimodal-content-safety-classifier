"""Inference and ranking helpers."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

from src.models.clip_encoder import ClipEmbedder
from src.models.fusion_classifier import MultimodalFusionClassifier
from src.models.risk_ranker import RiskRanker
from src.inference.explain import moderation_rationale_template


@dataclass
class PredictionOutput:
    predicted_label: str
    risk_score: float
    top_probabilities: Dict[str, float]
    rationale: Dict[str, str | float]


class Predictor:
    """Load artifacts and run multimodal predictions."""

    def __init__(
        self,
        model_path: str | Path,
        label_map_path: str | Path,
        clip_model_name: str,
        hidden_dim: int,
        use_mock_embeddings: bool,
    ) -> None:
        self.model_path = Path(model_path)
        self.label_map_path = Path(label_map_path)
        self.embedder = ClipEmbedder(model_name=clip_model_name, use_mock_embeddings=use_mock_embeddings)

        self.idx_to_label: Dict[int, str] = {}
        self.model: MultimodalFusionClassifier | None = None
        self.hidden_dim = hidden_dim

        self._load()

    def _load(self) -> None:
        if not self.label_map_path.exists() or not self.model_path.exists():
            self.idx_to_label = {0: "safe"}
            self.model = None
            return

        with self.label_map_path.open("r", encoding="utf-8") as file:
            mapping = json.load(file)

        self.idx_to_label = {int(v): k for k, v in mapping.items()}
        num_classes = len(self.idx_to_label)
        self.model = MultimodalFusionClassifier(
            text_dim=self.embedder.embedding_dim,
            image_dim=self.embedder.embedding_dim,
            hidden_dim=self.hidden_dim,
            num_classes=num_classes,
        )
        state_dict = torch.load(self.model_path, map_location="cpu")
        self.model.load_state_dict(state_dict)
        self.model.eval()

    def predict_one(self, text: str, image_path: str | Path) -> PredictionOutput:
        text_emb = torch.tensor(self.embedder.encode_texts([text]), dtype=torch.float32)
        image_emb = torch.tensor(self.embedder.encode_images([image_path]), dtype=torch.float32)

        if self.model is None:
            predicted_label = "safe"
            risk_score = 0.1
            top_probs = {"safe": 0.9}
            rationale = moderation_rationale_template(text=text, predicted_label=predicted_label, risk_score=risk_score, uncertainty=0.1)
            return PredictionOutput(predicted_label=predicted_label, risk_score=risk_score, top_probabilities=top_probs, rationale=rationale)

        with torch.no_grad():
            logits = self.model(text_emb, image_emb)
            probs = torch.softmax(logits, dim=1).cpu().numpy()[0]

        pred_idx = int(np.argmax(probs))
        predicted_label = self.idx_to_label[pred_idx]
        risk_score = float(np.max(probs))
        uncertainty = 1.0 - risk_score

        top_order = np.argsort(-probs)[:3]
        top_probs = {self.idx_to_label[int(i)]: float(probs[int(i)]) for i in top_order}
        rationale = moderation_rationale_template(
            text=text,
            predicted_label=predicted_label,
            risk_score=risk_score,
            uncertainty=uncertainty,
        )
        return PredictionOutput(
            predicted_label=predicted_label,
            risk_score=risk_score,
            top_probabilities=top_probs,
            rationale=rationale,
        )


def rank_batch(
    posts: List[Dict[str, str]],
    predictor: Predictor,
    severity_weights: Dict[str, float],
    top_k: int,
) -> List[Dict[str, float | str]]:
    """Rank a batch of posts by risk for human review queue."""
    labels: List[str] = []
    probs_list: List[np.ndarray] = []

    for post in posts:
        result = predictor.predict_one(text=post["text"], image_path=post["image_path"])
        labels.append(result.predicted_label)

        vec = np.zeros(len(predictor.idx_to_label), dtype=np.float32)
        label_to_idx = {label: idx for idx, label in predictor.idx_to_label.items()}
        for label, prob in result.top_probabilities.items():
            vec[label_to_idx[label]] = prob

        if vec.sum() == 0:
            vec[0] = 1.0
        probs_list.append(vec)

    probabilities = np.vstack(probs_list)

    import pandas as pd

    frame = pd.DataFrame(
        {
            "post_id": [post.get("post_id", f"post_{i+1}") for i, post in enumerate(posts)],
            "text": [post["text"] for post in posts],
            "image_path": [post["image_path"] for post in posts],
        }
    )

    ranker = RiskRanker(severity_weights=severity_weights)
    ranked = ranker.rank_posts(df=frame, probabilities=probabilities, predicted_labels=labels, top_k=top_k)
    return [item.__dict__ for item in ranked]
