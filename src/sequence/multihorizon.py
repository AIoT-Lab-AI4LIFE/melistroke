from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.sequence.classification_utils import (
    expected_calibration_error,
    recall_at_fpr,
)


DEFAULT_HORIZON_DAYS: tuple[int, ...] = (7, 30, 90, 180, 365)


def horizon_label_keys(horizons: Iterable[int] | None = None) -> list[str]:
    values = tuple(DEFAULT_HORIZON_DAYS if horizons is None else horizons)
    return [f"stroke_{int(day)}d" for day in values]


def resolve_horizon_keys(config: dict) -> list[str]:
    data_cfg = dict(config.get("data", {}))
    if data_cfg.get("label_keys"):
        return [str(item) for item in data_cfg["label_keys"]]
    task_cfg = dict(config.get("task", {}))
    horizons = task_cfg.get("horizons_days", DEFAULT_HORIZON_DAYS)
    return horizon_label_keys(horizons)


def horizon_names_from_keys(keys: Iterable[str]) -> list[str]:
    return [str(key).replace("stroke_", "").replace("d", "d") for key in keys]


def is_multihorizon_config(config: dict) -> bool:
    task_cfg = dict(config.get("task", {}))
    data_cfg = dict(config.get("data", {}))
    return (
        str(task_cfg.get("type", "")).lower() in {"multi_horizon", "multihorizon"}
        or bool(data_cfg.get("label_keys"))
    )


def masked_bce_with_logits(
    logits: torch.Tensor,
    targets: torch.Tensor,
    masks: torch.Tensor,
    pos_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    targets = targets.float()
    masks = masks.float()
    loss = F.binary_cross_entropy_with_logits(
        logits,
        targets,
        reduction="none",
        pos_weight=pos_weight,
    )
    return (loss * masks).sum() / masks.sum().clamp_min(1.0)


def monotonic_horizon_penalty(logits: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
    if logits.size(-1) < 2:
        return logits.new_zeros(())
    probs = torch.sigmoid(logits)
    pair_mask = (masks[:, :-1] > 0) & (masks[:, 1:] > 0)
    if int(pair_mask.sum().item()) == 0:
        return logits.new_zeros(())
    violations = F.relu(probs[:, :-1] - probs[:, 1:])
    return violations[pair_mask].mean()


class MaskedMultiHorizonBCELoss(nn.Module):
    def __init__(
        self,
        pos_weight: torch.Tensor | np.ndarray | list[float] | None = None,
        monotonic_weight: float = 0.0,
    ):
        super().__init__()
        self.monotonic_weight = float(monotonic_weight)
        if pos_weight is None:
            self.register_buffer("pos_weight", None)
        else:
            tensor = torch.as_tensor(pos_weight, dtype=torch.float32)
            self.register_buffer("pos_weight", tensor)

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        masks: torch.Tensor,
    ) -> torch.Tensor:
        pos_weight = self.pos_weight
        if pos_weight is not None:
            pos_weight = pos_weight.to(device=logits.device, dtype=logits.dtype)
        loss = masked_bce_with_logits(
            logits=logits,
            targets=targets,
            masks=masks,
            pos_weight=pos_weight,
        )
        if self.monotonic_weight > 0:
            loss = loss + self.monotonic_weight * monotonic_horizon_penalty(logits, masks)
        return loss


def compute_pos_weight(
    labels: np.ndarray,
    masks: np.ndarray,
    clamp_max: float | None = 100.0,
) -> np.ndarray:
    y = np.asarray(labels, dtype=np.float32)
    m = np.asarray(masks, dtype=np.float32)
    pos = (y * m).sum(axis=0)
    observed = m.sum(axis=0)
    neg = observed - pos
    weights = np.ones((y.shape[1],), dtype=np.float32)
    valid = pos > 0
    weights[valid] = (neg[valid] / pos[valid]).astype(np.float32)
    if clamp_max is not None:
        weights = np.minimum(weights, float(clamp_max)).astype(np.float32)
    return weights


def _binary_horizon_metrics(y_true: np.ndarray, y_score: np.ndarray, threshold: float) -> dict:
    y_true = np.asarray(y_true, dtype=np.int64)
    y_score = np.asarray(y_score, dtype=np.float64)
    y_pred = (y_score >= float(threshold)).astype(np.int64)
    out = {
        "observed": int(len(y_true)),
        "positive": int(y_true.sum()),
        "negative": int(len(y_true) - int(y_true.sum())),
        "prevalence": float(y_true.mean()) if len(y_true) else 0.0,
        "F1": float(f1_score(y_true, y_pred, zero_division=0)) if len(y_true) else 0.0,
        "Precision": float(precision_score(y_true, y_pred, zero_division=0)) if len(y_true) else 0.0,
        "Recall": float(recall_score(y_true, y_pred, zero_division=0)) if len(y_true) else 0.0,
        "ECE": float(expected_calibration_error(y_true, y_score)) if len(y_true) else 0.0,
    }
    if len(y_true) and np.unique(y_true).size >= 2:
        out["AUC"] = float(roc_auc_score(y_true, y_score))
        out["AUPRC"] = float(average_precision_score(y_true, y_score))
        out["Brier"] = float(brier_score_loss(y_true, y_score))
        out["Recall_at_FPR_5"] = recall_at_fpr(y_true, y_score, 0.05)
        out["Recall_at_FPR_10"] = recall_at_fpr(y_true, y_score, 0.10)
        out["Recall_at_FPR_20"] = recall_at_fpr(y_true, y_score, 0.20)
    else:
        out.update(
            {
                "AUC": 0.0,
                "AUPRC": 0.0,
                "Brier": 0.0,
                "Recall_at_FPR_5": 0.0,
                "Recall_at_FPR_10": 0.0,
                "Recall_at_FPR_20": 0.0,
            }
        )
    return out


def compute_multihorizon_metrics(
    labels: np.ndarray,
    masks: np.ndarray,
    scores: np.ndarray,
    horizon_keys: Iterable[str],
    threshold: float = 0.5,
) -> dict:
    y = np.asarray(labels, dtype=np.float32)
    m = np.asarray(masks, dtype=np.float32)
    s = np.asarray(scores, dtype=np.float32)
    keys = [str(key) for key in horizon_keys]
    rows = []
    for h, key in enumerate(keys):
        observed = m[:, h] > 0
        metrics = _binary_horizon_metrics(y[observed, h], s[observed, h], threshold)
        metrics["horizon"] = key
        metrics["horizon_idx"] = int(h)
        rows.append(metrics)

    numeric_keys = [
        "AUC",
        "AUPRC",
        "Brier",
        "ECE",
        "F1",
        "Precision",
        "Recall",
        "Recall_at_FPR_5",
        "Recall_at_FPR_10",
        "Recall_at_FPR_20",
    ]
    macro = {}
    for key in numeric_keys:
        values = [row[key] for row in rows if row["observed"] > 0 and not math.isnan(row[key])]
        macro[f"macro_{key}"] = float(np.mean(values)) if values else 0.0
    macro["observed_total"] = int(m.sum())
    macro["samples"] = int(y.shape[0])
    return {"macro": macro, "by_horizon": rows}


def metrics_for_selection(metrics: dict, selection_metric: str = "macro_AUPRC") -> float:
    macro = metrics.get("macro", metrics)
    value = macro.get(selection_metric)
    if value is None:
        value = macro.get("macro_AUC", 0.0)
    return float(value)


def save_multihorizon_metrics(metrics: dict, output_dir: str, prefix: str, fold_id: int) -> None:
    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, f"{prefix}_metrics_fold_{fold_id}.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    pd.DataFrame(metrics.get("by_horizon", [])).to_csv(
        os.path.join(output_dir, f"{prefix}_metrics_by_horizon_fold_{fold_id}.csv"),
        index=False,
    )


def save_multihorizon_summary(all_metrics: list[dict], output_dir: str) -> dict:
    if not all_metrics:
        return {}
    os.makedirs(output_dir, exist_ok=True)
    rows = []
    for fold_idx, metrics in enumerate(all_metrics, start=1):
        row = {"fold": fold_idx}
        row.update(metrics.get("macro", {}))
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(output_dir, "final_summary_folds.csv"), index=False)
    summary = {}
    for col in df.columns:
        if col == "fold":
            continue
        values = df[col].to_numpy(dtype=np.float64)
        summary[col] = {"mean": float(np.mean(values)), "std": float(np.std(values))}
    with open(os.path.join(output_dir, "final_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    return summary


def build_prediction_frame(
    idxs: np.ndarray,
    labels: np.ndarray,
    masks: np.ndarray,
    scores: np.ndarray,
    horizon_keys: Iterable[str],
    meta_df: pd.DataFrame | None = None,
    threshold: float = 0.5,
) -> pd.DataFrame:
    keys = [str(key) for key in horizon_keys]
    data = {"idx": np.asarray(idxs, dtype=np.int64)}
    preds = (scores >= float(threshold)).astype(np.int64)
    for h, key in enumerate(keys):
        data[f"y_true_{key}"] = labels[:, h].astype(np.int64)
        data[f"mask_{key}"] = masks[:, h].astype(np.int64)
        data[f"prob_{key}"] = scores[:, h].astype(np.float32)
        data[f"y_pred_{key}"] = preds[:, h].astype(np.int64)
    df = pd.DataFrame(data)
    if meta_df is not None:
        df = df.merge(meta_df, on="idx", how="left")
    return df


def read_split_ids(split_path: str | os.PathLike, split_unit: str = "patients") -> dict[str, list]:
    with Path(split_path).open() as f:
        raw = json.load(f)
    if all(key in raw for key in ("train", "val", "test")):
        return {key: list(raw[key]) for key in ("train", "val", "test")}
    split_unit = str(split_unit).lower()
    if split_unit in raw and all(key in raw[split_unit] for key in ("train", "val", "test")):
        return {key: list(raw[split_unit][key]) for key in ("train", "val", "test")}
    if "patients" in raw and all(key in raw["patients"] for key in ("train", "val", "test")):
        return {key: list(raw["patients"][key]) for key in ("train", "val", "test")}
    if "samples" in raw and all(key in raw["samples"] for key in ("train", "val", "test")):
        return {key: list(raw["samples"][key]) for key in ("train", "val", "test")}
    raise ValueError(
        f"split file {split_path} must contain train/val/test either top-level or under patients/samples."
    )


@dataclass(frozen=True)
class MultihorizonSplit:
    fold_id: int
    train_idx: np.ndarray
    val_idx: np.ndarray
    test_idx: np.ndarray

