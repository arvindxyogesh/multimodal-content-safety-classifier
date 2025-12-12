"""Streamlit demo for multimodal moderation."""

from __future__ import annotations

import tempfile
from pathlib import Path

import streamlit as st

from src.inference.predict import Predictor
from src.utils.config import load_config


def main() -> None:
    config = load_config()
    predictor = Predictor(
        model_path=config["paths"]["model_path"],
        label_map_path=config["paths"]["label_map_path"],
        clip_model_name=config["model"]["clip_model_name"],
        hidden_dim=int(config["model"]["hidden_dim"]),
        use_mock_embeddings=bool(config["model"].get("use_mock_embeddings", True)),
    )

    st.set_page_config(page_title="Multimodal Content Safety", layout="wide")
    st.title("Multimodal Content Safety Classifier")
    st.caption("Upload an image and provide post text to estimate policy risk.")

    uploaded_image = st.file_uploader("Upload image", type=["png", "jpg", "jpeg"])
    text = st.text_area("Post text", value="A neutral social media caption.")

    if st.button("Analyze Post"):
        if uploaded_image is None:
            st.error("Please upload an image.")
            return

        suffix = Path(uploaded_image.name).suffix or ".png"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(uploaded_image.read())
            image_path = tmp.name

        result = predictor.predict_one(text=text, image_path=image_path)
        human_review = result.risk_score >= float(config["risk"]["threshold_human_review"])

        st.subheader("Prediction")
        st.write({
            "predicted_policy_category": result.predicted_label,
            "risk_score": round(result.risk_score, 4),
            "confidence": round(max(result.top_probabilities.values()), 4),
            "send_for_human_review": human_review,
        })

        st.subheader("Top Probabilities")
        st.json(result.top_probabilities)

        st.subheader("Structured Rationale")
        st.json(result.rationale)


if __name__ == "__main__":
    main()
