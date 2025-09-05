"""CLIP embedding utilities with lightweight mock fallback."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor


class ClipEmbedder:
    """Wrapper over CLIP model for text/image embeddings."""

    def __init__(self, model_name: str, use_mock_embeddings: bool = True, device: str | None = None) -> None:
        self.model_name = model_name
        self.use_mock_embeddings = use_mock_embeddings
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.embedding_dim = 512

        self.model: CLIPModel | None = None
        self.processor: CLIPProcessor | None = None
        if not self.use_mock_embeddings:
            self.processor = CLIPProcessor.from_pretrained(model_name)
            self.model = CLIPModel.from_pretrained(model_name).to(self.device)
            self.model.eval()

    def _mock_embedding(self, value: str) -> np.ndarray:
        digest = hashlib.sha256(value.encode("utf-8")).digest()
        seed = int.from_bytes(digest[:8], byteorder="big", signed=False)
        rng = np.random.default_rng(seed)
        embedding = rng.normal(loc=0.0, scale=1.0, size=self.embedding_dim)
        norm = np.linalg.norm(embedding) + 1e-12
        return embedding / norm

    def encode_texts(self, texts: Iterable[str]) -> np.ndarray:
        texts = list(texts)
        if self.use_mock_embeddings:
            return np.vstack([self._mock_embedding(text) for text in texts]).astype(np.float32)

        assert self.processor is not None and self.model is not None
        with torch.no_grad():
            inputs = self.processor(text=texts, return_tensors="pt", padding=True, truncation=True).to(self.device)
            features = self.model.get_text_features(**inputs)
            features = torch.nn.functional.normalize(features, p=2, dim=1)
        return features.cpu().numpy().astype(np.float32)

    def encode_images(self, image_paths: Iterable[str | Path]) -> np.ndarray:
        paths = [str(path) for path in image_paths]
        if self.use_mock_embeddings:
            return np.vstack([self._mock_embedding(path) for path in paths]).astype(np.float32)

        assert self.processor is not None and self.model is not None
        images = [Image.open(path).convert("RGB") for path in paths]
        with torch.no_grad():
            inputs = self.processor(images=images, return_tensors="pt").to(self.device)
            features = self.model.get_image_features(**inputs)
            features = torch.nn.functional.normalize(features, p=2, dim=1)
        return features.cpu().numpy().astype(np.float32)

    def zero_shot_scores(self, image_paths: Iterable[str | Path], prompts: Iterable[str]) -> np.ndarray:
        """Compute cosine similarity scores between image and prompt text embeddings."""
        image_emb = self.encode_images(image_paths)
        prompt_emb = self.encode_texts(prompts)
        return image_emb @ prompt_emb.T
