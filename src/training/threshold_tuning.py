"""Threshold tuning focused on unsafe-class recall."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

import numpy as np
from sklearn.metrics import precision_score, recall_score

from src.utils.config import load_config


def optimize_unsafe_threshold(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    class_names: list[str],
    unsafe_classes: Iterable[str],
    candidate_thresholds: Iterable[float],
    target_recall: float,
) -> dict[str, float | int]:
    """Pick threshold that maximizes precision while meeting unsafe recall target."""
    unsafe_classes = set(unsafe_classes)
    unsafe_indices = [idx for idx, name in enumerate(class_names) if name in unsafe_classes]
    if not unsafe_indices:
        raise ValueError("No unsafe class indices available for tuning")

    unsafe_true = np.isin(y_true, unsafe_indices).astype(int)
    unsafe_probs = probabilities[:, unsafe_indices].max(axis=1)

    best = {
        "threshold": 0.5,
        "unsafe_recall": 0.0,
        "unsafe_precision": 0.0,
        "flagged_rate": 0.0,
    }

    for threshold in candidate_thresholds:
        unsafe_pred = (unsafe_probs >= float(threshold)).astype(int)
        rec = recall_score(unsafe_true, unsafe_pred, zero_division=0)
        prec = precision_score(unsafe_true, unsafe_pred, zero_division=0)
        flagged_rate = float(np.mean(unsafe_pred))

        meets_target = rec >= target_recall
        best_meets_target = best["unsafe_recall"] >= target_recall

        if meets_target and not best_meets_target:
            best = {
                "threshold": float(threshold),
                "unsafe_recall": float(rec),
                "unsafe_precision": float(prec),
                "flagged_rate": flagged_rate,
            }
        elif meets_target and best_meets_target and prec > best["unsafe_precision"]:
            best = {
                "threshold": float(threshold),
                "unsafe_recall": float(rec),
                "unsafe_precision": float(prec),
                "flagged_rate": flagged_rate,
            }
        elif (not best_meets_target) and rec > best["unsafe_recall"]:
            best = {
                "threshold": float(threshold),
                "unsafe_recall": float(rec),
                "unsafe_precision": float(prec),
                "flagged_rate": flagged_rate,
            }

    best["num_unsafe_classes"] = len(unsafe_indices)
    return best


def save_threshold_report(report: dict[str, float | int], output_path: str | Path) -> None:
    """Save threshold tuning report to JSON."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2)


def main() -> None:
    parser = argparse.ArgumentParser(description="Tune moderation threshold for high unsafe recall")
    parser.add_argument("--predictions_npz", type=str, required=True, help="NPZ with y_true, probabilities, class_names")
    parser.add_argument("--output", type=str, default="outputs/threshold_tuning.json", help="Output JSON report path")
    parser.add_argument("--config", type=str, default="configs/moderation_policy_config.yaml", help="Policy config path")
    args = parser.parse_args()

    policy_cfg = load_config(args.config)
    npz = np.load(args.predictions_npz, allow_pickle=True)

    y_true = npz["y_true"]
    probabilities = npz["probabilities"]
    class_names = [str(x) for x in npz["class_names"]]

    report = optimize_unsafe_threshold(
        y_true=y_true,
        probabilities=probabilities,
        class_names=class_names,
        unsafe_classes=policy_cfg["unsafe_classes"],
        candidate_thresholds=policy_cfg["thresholding"]["candidate_thresholds"],
        target_recall=float(policy_cfg["thresholding"]["target_unsafe_recall"]),
    )
    save_threshold_report(report, args.output)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
