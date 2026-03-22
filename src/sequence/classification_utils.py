from __future__ import annotations

from typing import Iterable

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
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
