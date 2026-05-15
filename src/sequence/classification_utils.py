from __future__ import annotations

from typing import Iterable

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def resolve_task_num_classes(config: dict, fallback: int = 3) -> int:
    task_cfg = config.get("task", {})
    num_classes = int(task_cfg.get("num_classes", fallback))
    if num_classes not in (2, 3):
        raise ValueError(f"task.num_classes must be 2 or 3, got: {num_classes}")
    return num_classes


def resolve_positive_labels(config: dict) -> list[int]:
    task_cfg = config.get("task", {})
    values = task_cfg.get("positive_labels", [1, 2])
    if values is None:
        return [1, 2]
    return sorted({int(v) for v in values})


def remap_stroke_labels(
    y: np.ndarray | Iterable[int],
    num_classes: int,
    positive_labels: Iterable[int] | None = None,
) -> np.ndarray:
    labels = np.asarray(y, dtype=np.int64)
    if num_classes == 3:
        return labels

    positive = {1, 2} if positive_labels is None else {int(v) for v in positive_labels}
    return np.isin(labels, list(positive)).astype(np.int64)


def class_labels(num_classes: int) -> list[int]:
    return list(range(int(num_classes)))


def probability_columns(num_classes: int) -> list[str]:
    return [f"prob_{i}" for i in range(int(num_classes))]


def default_class_names(num_classes: int) -> list[str]:
    if int(num_classes) == 2:
        return ["non_stroke", "stroke"]
    return ["non_stroke", "ischemic", "hemorrhagic"]


def compute_auc(y_true: np.ndarray, y_prob: np.ndarray, num_classes: int) -> float:
    if len(y_true) == 0 or y_prob.size == 0:
        return 0.0

    try:
        if int(num_classes) == 2:
            if y_prob.ndim != 2 or y_prob.shape[1] < 2 or np.unique(y_true).size < 2:
                return 0.0
            return float(roc_auc_score(y_true, y_prob[:, 1]))
        return float(roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro"))
    except Exception:
        return 0.0


def expected_calibration_error(
    y_true: np.ndarray, y_prob_pos: np.ndarray, n_bins: int = 15
) -> float:
    """Equal-width binning ECE for binary classification."""
    if len(y_true) == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_ids = np.clip(np.digitize(y_prob_pos, edges[1:-1], right=False), 0, n_bins - 1)
    ece = 0.0
    n = len(y_true)
    for b in range(n_bins):
        mask = bin_ids == b
        if not np.any(mask):
            continue
        bin_conf = float(y_prob_pos[mask].mean())
        bin_acc = float(y_true[mask].mean())
        ece += (mask.sum() / n) * abs(bin_acc - bin_conf)
    return float(ece)


def recall_at_fpr(
    y_true: np.ndarray, y_score: np.ndarray, fpr_target: float
) -> float:
    """Recall (TPR) at a target FPR, using ROC curve interpolation."""
    if len(y_true) == 0 or np.unique(y_true).size < 2:
        return 0.0
    fpr, tpr, _ = roc_curve(y_true, y_score)
    if fpr_target <= fpr[0]:
        return float(tpr[0])
    if fpr_target >= fpr[-1]:
        return float(tpr[-1])
    return float(np.interp(fpr_target, fpr, tpr))


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    num_classes: int,
) -> dict:
    labels = class_labels(num_classes)
    metrics = {
        "AUC": compute_auc(y_true, y_prob, num_classes),
        "F1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "Recall": recall_score(y_true, y_pred, average="macro", zero_division=0),
    }

    # Imbalanced-friendly binary metrics: AUPRC, calibration, recall@k%-FPR.
    # Skip gracefully for the multi-class case (3-way stroke) which is rare.
    if int(num_classes) == 2 and y_prob is not None and y_prob.ndim == 2 and y_prob.shape[1] >= 2:
        y_score = np.asarray(y_prob[:, 1], dtype=np.float64)
        y_true_bin = np.asarray(y_true, dtype=np.int64)
        prevalence = float(y_true_bin.mean()) if len(y_true_bin) else 0.0
        try:
            auprc = float(average_precision_score(y_true_bin, y_score)) if np.unique(y_true_bin).size >= 2 else 0.0
        except Exception:
            auprc = 0.0
        try:
            brier = float(brier_score_loss(y_true_bin, y_score))
        except Exception:
            brier = 0.0
        metrics.update({
            "AUPRC": auprc,
            "Prevalence": prevalence,
            "Brier": brier,
            "ECE": expected_calibration_error(y_true_bin, y_score),
            "Recall_at_FPR_5": recall_at_fpr(y_true_bin, y_score, 0.05),
            "Recall_at_FPR_10": recall_at_fpr(y_true_bin, y_score, 0.10),
            "Recall_at_FPR_20": recall_at_fpr(y_true_bin, y_score, 0.20),
        })

    cm = confusion_matrix(y_true, y_pred, labels=labels)
    metrics["ConfusionMatrix"] = cm
    if int(num_classes) == 2 and cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()
        metrics.update({
            "TP": int(tp),
            "FP": int(fp),
            "TN": int(tn),
            "FN": int(fn),
        })
    return metrics
