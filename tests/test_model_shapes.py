import torch

from src.models.fusion_classifier import MultimodalFusionClassifier


def test_fusion_shape() -> None:
    model = MultimodalFusionClassifier(text_dim=512, image_dim=512, hidden_dim=128, num_classes=8)
    text = torch.randn(4, 512)
    image = torch.randn(4, 512)
    logits = model(text, image)
    assert logits.shape == (4, 8)
