"""FastAPI app for moderation inference."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Dict, List

from fastapi import FastAPI, File, Form, UploadFile
from pydantic import BaseModel, Field

from src.inference.predict import Predictor, rank_batch
from src.utils.config import load_config


class PostPayload(BaseModel):
    post_id: str | None = None
    image_path: str
    text: str


class RankRequest(BaseModel):
    posts: List[PostPayload]
    top_k: int = Field(default=5, ge=1, le=100)


config = load_config()
policy_config_path = config["risk"].get("policy_config_path", "configs/moderation_policy_config.yaml")
policy_config = load_config(policy_config_path) if Path(policy_config_path).exists() else {}
app = FastAPI(title="Multimodal Content Safety API", version="0.1.0")

predictor = Predictor(
    model_path=config["paths"]["model_path"],
    label_map_path=config["paths"]["label_map_path"],
    clip_model_name=config["model"]["clip_model_name"],
    hidden_dim=int(config["model"]["hidden_dim"]),
    use_mock_embeddings=bool(config["model"].get("use_mock_embeddings", True)),
)


@app.get("/health")
def health() -> Dict[str, str]:
    return {"status": "ok"}


@app.post("/predict")
async def predict(
    text: str = Form(...),
    image_path: str | None = Form(default=None),
    image_file: UploadFile | None = File(default=None),
) -> Dict[str, object]:
    if image_file is None and not image_path:
        return {"error": "Provide either image_path or image_file."}

    resolved_image_path: str
    if image_file is not None:
        suffix = Path(image_file.filename or "upload.png").suffix or ".png"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            content = await image_file.read()
            tmp.write(content)
            resolved_image_path = tmp.name
    else:
        resolved_image_path = str(image_path)

    result = predictor.predict_one(text=text, image_path=resolved_image_path)
    return {
        "predicted_label": result.predicted_label,
        "risk_score": result.risk_score,
        "top_probabilities": result.top_probabilities,
        "rationale": result.rationale,
    }


@app.post("/rank")
def rank(request: RankRequest) -> Dict[str, object]:
    severity_weights = config["risk"]["severity_weights"]
    if policy_config:
        severity_weights = {
            label: float(meta.get("severity_weight", 0.5))
            for label, meta in policy_config.get("policy", {}).get("categories", {}).items()
        }

    ranked = rank_batch(
        posts=[post.model_dump() for post in request.posts],
        predictor=predictor,
        severity_weights=severity_weights,
        top_k=request.top_k,
    )
    return {"ranked_posts": ranked, "top_k": request.top_k}
