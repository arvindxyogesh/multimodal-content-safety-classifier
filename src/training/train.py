"""Train baselines and multimodal fusion model."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Dict, List, Tuple

import mlflow
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, recall_score
from torch import nn
from torch.optim import Adam

from src.data.build_dataset import build_sample_dataset
from src.data.dataloader import MultimodalFeatureDataset, create_feature_dataloader
from src.data.preprocessing import LabelEncoderWrapper, clean_text, split_dataset
from src.models.clip_encoder import ClipEmbedder
from src.models.fusion_classifier import MultimodalFusionClassifier
from src.training.evaluate import evaluate_and_save
from src.training.hard_negative_mining import mine_hard_negatives, save_hard_negatives_jsonl
from src.training.threshold_tuning import optimize_unsafe_threshold, save_threshold_report
from src.utils.config import load_config
from src.utils.logging import get_logger


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _train_logistic_regression(features: np.ndarray, labels: np.ndarray) -> LogisticRegression:
    clf = LogisticRegression(max_iter=1000)
    clf.fit(features, labels)
    return clf


def _prepare_embeddings(df: pd.DataFrame, embedder: ClipEmbedder) -> Tuple[np.ndarray, np.ndarray]:
    texts = [clean_text(t) for t in df["text"].tolist()]
    images = df["image_path"].tolist()
    text_emb = embedder.encode_texts(texts)
    image_emb = embedder.encode_images(images)
    return text_emb, image_emb


def _save_annotations(df: pd.DataFrame, predictions: List[str], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        for row, pred in zip(df.to_dict(orient="records"), predictions):
            payload = {
                "post_id": row["post_id"],
                "observed_visual_signals": "Placeholder image pattern and scene context.",
                "observed_text_signals": row["text"][:160],
                "likely_policy_category": pred,
                "uncertainty": "medium",
                "final_label": pred,
            }
            file.write(json.dumps(payload) + "\n")


def _build_zero_shot_prompts() -> Dict[str, str]:
    return {
        "safe": "This post is safe",
        "harassment": "This post contains harassment",
        "hate": "This post contains hate speech",
        "violence": "This post contains violent content",
        "sexual_content": "This post contains sexual content",
        "self_harm": "This post contains self harm",
        "misinformation": "This post contains misinformation",
        "spam_scam": "This post is spam or scam",
    }


def _unsafe_recall(y_true: np.ndarray, y_pred: np.ndarray, unsafe_class_ids: List[int]) -> float:
    unsafe_true = np.isin(y_true, unsafe_class_ids).astype(int)
    unsafe_pred = np.isin(y_pred, unsafe_class_ids).astype(int)
    return float(recall_score(unsafe_true, unsafe_pred, zero_division=0))


def run_training(config_path: str | None = None) -> Dict[str, object]:
    config = load_config(config_path)
    logger = get_logger("train")

    seed = int(config["project"]["random_seed"])
    set_seed(seed)

    dataset_csv = Path(config["data"]["dataset_csv"])
    if not dataset_csv.exists():
        logger.info("Sample dataset not found. Building synthetic dataset first.")
        build_sample_dataset(output_csv=dataset_csv, image_dir="data/raw")

    df = pd.read_csv(dataset_csv)
    train_df, val_df, test_df = split_dataset(
        df,
        train_size=float(config["data"]["train_size"]),
        val_size=float(config["data"]["val_size"]),
        test_size=float(config["data"]["test_size"]),
        seed=seed,
    )

    if bool(config["training"].get("use_few_shot", False)):
        frac = float(config["training"].get("few_shot_fraction", 0.5))
        train_df = train_df.groupby("label", group_keys=False).apply(lambda x: x.sample(frac=frac, random_state=seed)).reset_index(drop=True)
        logger.info("Few-shot mode enabled. Train size reduced to %s", len(train_df))

    policy_config_path = Path(config["risk"].get("policy_config_path", "configs/moderation_policy_config.yaml"))
    policy_config = load_config(policy_config_path) if policy_config_path.exists() else {}

    label_encoder = LabelEncoderWrapper.fit(df["label"].tolist())
    class_names = sorted(label_encoder.class_to_idx.keys())

    embedder = ClipEmbedder(
        model_name=config["model"]["clip_model_name"],
        use_mock_embeddings=bool(config["model"].get("use_mock_embeddings", True)),
    )

    train_text, train_image = _prepare_embeddings(train_df, embedder)
    val_text, val_image = _prepare_embeddings(val_df, embedder)
    test_text, test_image = _prepare_embeddings(test_df, embedder)

    y_train = label_encoder.transform(train_df["label"].tolist())
    y_val = label_encoder.transform(val_df["label"].tolist())
    y_test = label_encoder.transform(test_df["label"].tolist())

    text_clf = _train_logistic_regression(train_text, y_train)
    image_clf = _train_logistic_regression(train_image, y_train)

    text_val_pred = text_clf.predict(val_text)
    image_val_pred = image_clf.predict(val_image)
    logger.info("Text baseline val macro-F1: %.4f", f1_score(y_val, text_val_pred, average="macro"))
    logger.info("Image baseline val macro-F1: %.4f", f1_score(y_val, image_val_pred, average="macro"))

    model = MultimodalFusionClassifier(
        text_dim=embedder.embedding_dim,
        image_dim=embedder.embedding_dim,
        hidden_dim=int(config["model"]["hidden_dim"]),
        num_classes=len(class_names),
        dropout=float(config["model"]["dropout"]),
    )

    train_dataset = MultimodalFeatureDataset(
        text_embeddings=torch.tensor(train_text, dtype=torch.float32),
        image_embeddings=torch.tensor(train_image, dtype=torch.float32),
        labels=torch.tensor(y_train, dtype=torch.long),
    )
    train_loader = create_feature_dataloader(
        dataset=train_dataset,
        batch_size=int(config["training"]["batch_size"]),
        shuffle=True,
    )

    criterion = nn.CrossEntropyLoss()
    optimizer = Adam(model.parameters(), lr=float(config["training"]["lr"]))

    use_mlflow = bool(config["experiment"].get("use_mlflow", False))
    if use_mlflow:
        mlflow.set_tracking_uri(config["experiment"]["tracking_uri"])
        mlflow.set_experiment(config["experiment"]["experiment_name"])
        mlflow.start_run(run_name="fusion_baseline")

    model.train()
    epochs = int(config["training"]["epochs"])
    for epoch in range(epochs):
        total_loss = 0.0
        for batch in train_loader:
            optimizer.zero_grad()
            logits = model(batch["text_embeddings"], batch["image_embeddings"])
            loss = criterion(logits, batch["label"])
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item())

        avg_loss = total_loss / max(1, len(train_loader))
        logger.info("Epoch %d/%d - train loss: %.4f", epoch + 1, epochs, avg_loss)
        if use_mlflow:
            mlflow.log_metric("train_loss", avg_loss, step=epoch)

    model.eval()
    with torch.no_grad():
        val_logits = model(torch.tensor(val_text, dtype=torch.float32), torch.tensor(val_image, dtype=torch.float32))
        val_probs = torch.softmax(val_logits, dim=1).numpy()
        val_preds = val_probs.argmax(axis=1)

    val_macro_f1 = f1_score(y_val, val_preds, average="macro")
    logger.info("Fusion val macro-F1: %.4f", val_macro_f1)
    if use_mlflow:
        mlflow.log_metric("val_macro_f1", float(val_macro_f1))

    with torch.no_grad():
        test_logits = model(torch.tensor(test_text, dtype=torch.float32), torch.tensor(test_image, dtype=torch.float32))
        test_probs = torch.softmax(test_logits, dim=1).numpy()
        test_preds = test_probs.argmax(axis=1)

    text_test_preds = text_clf.predict(test_text)
    image_test_preds = image_clf.predict(test_image)

    outputs_dir = Path(config["paths"]["outputs_dir"])
    outputs_dir.mkdir(parents=True, exist_ok=True)

    model_path = Path(config["paths"]["model_path"])
    label_map_path = Path(config["paths"]["label_map_path"])
    metrics_path = Path(config["paths"]["metrics_path"])
    confusion_matrix_path = Path(config["paths"]["confusion_matrix_path"])
    annotations_path = Path(config["paths"]["annotations_path"])
    val_predictions_npz = Path(config["paths"]["val_predictions_npz"])
    threshold_report_path = Path(config["paths"]["threshold_report_path"])
    hard_negatives_path = Path(config["paths"]["hard_negatives_path"])
    benchmark_path = Path(config["paths"]["benchmark_path"])

    torch.save(model.state_dict(), model_path)
    with label_map_path.open("w", encoding="utf-8") as file:
        json.dump(label_encoder.class_to_idx, file, indent=2)

    unsafe_classes = set(
        policy_config.get(
            "unsafe_classes",
            ["harassment", "hate", "violence", "sexual_content", "self_harm", "misinformation", "spam_scam"],
        )
    )
    high_risk_classes = [
        label_encoder.class_to_idx[label]
        for label in unsafe_classes
        if label in label_encoder.class_to_idx
    ]

    metrics = evaluate_and_save(
        labels=y_test,
        predictions=test_preds,
        probabilities=test_probs,
        class_names=class_names,
        high_risk_class_ids=high_risk_classes,
        metrics_path=metrics_path,
        confusion_matrix_path=confusion_matrix_path,
    )

    prompt_lookup = _build_zero_shot_prompts()
    zero_shot_prompts = [prompt_lookup.get(label, f"This post contains {label}") for label in class_names]
    zs_test_scores = embedder.zero_shot_scores(test_df["image_path"].tolist(), zero_shot_prompts)

    zs_test_probs = torch.softmax(torch.tensor(zs_test_scores, dtype=torch.float32), dim=1).numpy()
    zs_test_preds = np.argmax(zs_test_probs, axis=1)
    metrics["zero_shot_agreement_vs_supervised"] = float(np.mean(zs_test_preds == test_preds[: len(zs_test_preds)]))

    np.savez(
        val_predictions_npz,
        y_true=y_val,
        probabilities=val_probs,
        class_names=np.array(class_names, dtype=object),
    )

    target_recall = float(policy_config.get("thresholding", {}).get("target_unsafe_recall", 0.9))
    candidate_thresholds = policy_config.get("thresholding", {}).get(
        "candidate_thresholds",
        [0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8],
    )
    threshold_report = optimize_unsafe_threshold(
        y_true=y_val,
        probabilities=val_probs,
        class_names=class_names,
        unsafe_classes=unsafe_classes,
        candidate_thresholds=candidate_thresholds,
        target_recall=target_recall,
    )
    save_threshold_report(threshold_report, threshold_report_path)
    metrics["tuned_threshold"] = float(threshold_report["threshold"])
    metrics["tuned_threshold_unsafe_recall"] = float(threshold_report["unsafe_recall"])

    pred_labels = label_encoder.inverse_transform(test_preds)
    true_labels = label_encoder.inverse_transform(y_test)
    hard_negatives = mine_hard_negatives(
        df=test_df,
        true_labels=true_labels,
        predicted_labels=pred_labels,
        probabilities=test_probs,
        class_names=class_names,
        unsafe_classes=unsafe_classes,
        low_confidence_threshold=float(policy_config.get("thresholding", {}).get("default_low_confidence_threshold", 0.6)),
    )
    save_hard_negatives_jsonl(hard_negatives, hard_negatives_path)
    metrics["hard_negatives_count"] = int(len(hard_negatives))

    _save_annotations(test_df, pred_labels, annotations_path)

    benchmark = {
        "dataset": "synthetic_test_split",
        "models": [
            {
                "name": "text_only",
                "macro_f1": float(f1_score(y_test, text_test_preds, average="macro")),
                "unsafe_recall": _unsafe_recall(y_test, text_test_preds, high_risk_classes),
            },
            {
                "name": "image_only",
                "macro_f1": float(f1_score(y_test, image_test_preds, average="macro")),
                "unsafe_recall": _unsafe_recall(y_test, image_test_preds, high_risk_classes),
            },
            {
                "name": "multimodal_fusion",
                "macro_f1": float(f1_score(y_test, test_preds, average="macro")),
                "unsafe_recall": _unsafe_recall(y_test, test_preds, high_risk_classes),
            },
            {
                "name": "zero_shot_clip_prompt",
                "macro_f1": float(f1_score(y_test, zs_test_preds, average="macro")),
                "unsafe_recall": _unsafe_recall(y_test, zs_test_preds, high_risk_classes),
            },
        ],
    }

    with benchmark_path.open("w", encoding="utf-8") as file:
        json.dump(benchmark, file, indent=2)

    if use_mlflow:
        for key, value in metrics.items():
            if isinstance(value, (float, int)):
                mlflow.log_metric(key, float(value))
        mlflow.log_artifact(str(confusion_matrix_path))
        mlflow.log_artifact(str(threshold_report_path))
        mlflow.log_artifact(str(hard_negatives_path))
        mlflow.log_artifact(str(benchmark_path))
        mlflow.end_run()

    logger.info("Training complete. Metrics written to %s", metrics_path)
    return {"metrics": metrics, "model_path": str(model_path), "label_map_path": str(label_map_path)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train multimodal content safety classifier")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config")
    args = parser.parse_args()
    run_training(config_path=args.config)


if __name__ == "__main__":
    main()
