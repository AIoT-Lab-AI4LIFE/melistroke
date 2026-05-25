from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_binary_metrics(
    y_true: np.ndarray,
    risk_scores: np.ndarray,
    y_pred: np.ndarray,
) -> dict:
    y_true = np.asarray(y_true, dtype=np.int64)
    risk_scores = np.asarray(risk_scores, dtype=np.float32)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    if y_true.size == 0:
        zero_cm = np.zeros((2, 2), dtype=np.int64)
        metrics = {
            "AUC": 0.0,
            "F1": 0.0,
            "Accuracy": 0.0,
            "Precision": 0.0,
            "Recall": 0.0,
            "Specificity": 0.0,
            "ConfusionMatrix": zero_cm,
            "TP": 0,
            "FP": 0,
            "TN": 0,
            "FN": 0,
        }
        return metrics

    try:
        auc = (
            float(roc_auc_score(y_true, risk_scores))
            if np.unique(y_true).size >= 2
            else 0.0
        )
    except ValueError:
        auc = 0.0

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    metrics = {
        "AUC": auc,
        "F1": float(f1_score(y_true, y_pred, zero_division=0)),
        "Accuracy": float(accuracy_score(y_true, y_pred)),
        "Precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "Recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "Specificity": specificity,
        "ConfusionMatrix": cm,
        "TP": int(tp),
        "FP": int(fp),
        "TN": int(tn),
        "FN": int(fn),
    }
    return metrics
