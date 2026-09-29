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

from src.haced.metrics import (
    expected_calibration_error,
    recall_at_fpr,
)


DEFAULT_HORIZON_DAYS: tuple[int, ...] = (7, 30, 90, 180, 365)


def horizon_label_keys(horizons: Iterable[int] | None = None) -> list[str]:
    values = tuple(DEFAULT_HORIZON_DAYS if horizons is None else horizons)
    return [f"stroke_{int(day)}d" for day in values]


def resolve_horizon_values(config: dict) -> list[int]:
    """Resolve durations in data.time_unit, retaining legacy horizons_days configs."""
    task = dict(config.get("task", {}))
    unit = str(config.get("data", {}).get("time_unit", "days")).lower()
    if unit not in {"days", "hours"}:
        raise ValueError(f"Unsupported time_unit={unit!r}.")
    if "horizons_hours" in task:
        if unit != "hours":
            raise ValueError("task.horizons_hours requires data.time_unit='hours'.")
        raw = task["horizons_hours"]
        if "horizons_days" in task and list(task["horizons_days"]) != list(raw):
            raise ValueError("Conflicting horizons_hours and legacy horizons_days.")
    else:
        raw = task.get("horizons_days", DEFAULT_HORIZON_DAYS)
    values = [int(v) for v in raw]
    if not values or any(v <= 0 or float(v) != float(r) for v, r in zip(values, raw)):
        raise ValueError("Horizon durations must be positive integers.")
    if any(a >= b for a, b in zip(values, values[1:])):
        raise ValueError("Horizon durations must be strictly increasing.")
    return values


def resolve_horizon_keys(config: dict) -> list[str]:
    data_cfg = dict(config.get("data", {}))
    if data_cfg.get("label_keys"):
        keys = [str(item) for item in data_cfg["label_keys"]]
        if "horizons_hours" in config.get("task", {}):
            horizons = resolve_horizon_values(config)
            expected = [f"{config['task']['name']}_{h}h" for h in horizons]
            if keys != expected:
                raise ValueError(f"Hourly label_keys must match task horizons: {expected}.")
        return keys
    task_cfg = dict(config.get("task", {}))
    if "horizons_hours" in task_cfg:
        return [f"{task_cfg['name']}_{h}h" for h in resolve_horizon_values(config)]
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
        "valid_binary": bool(len(y_true) and np.unique(y_true).size >= 2),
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
                # A single-class horizon has no discrimination metric.  NaN is
                # deliberate: recording zero incorrectly penalises macro scores
                # and previously made unsupported long horizons look like model
                # failures rather than unavailable outcomes.
                "AUC": float("nan"),
                "AUPRC": float("nan"),
                "Brier": (
                    float(brier_score_loss(y_true, y_score)) if len(y_true) else float("nan")
                ),
                "Recall_at_FPR_5": float("nan"),
                "Recall_at_FPR_10": float("nan"),
                "Recall_at_FPR_20": float("nan"),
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
        macro[f"macro_{key}"] = float(np.mean(values)) if values else float("nan")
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
        valid = values[~np.isnan(values)]
        summary[col] = {
            "mean": float(np.mean(valid)) if len(valid) else float("nan"),
            "std": float(np.std(valid)) if len(valid) else float("nan"),
        }
    with open(os.path.join(output_dir, "final_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    return summary


def save_oof_summary(
    prediction_dir: str,
    output_dir: str,
    horizon_keys: Iterable[str],
    n_folds: int,
) -> dict:
    """Aggregate one non-overlapping test prediction per sample across folds."""

    prediction_paths = [
        Path(prediction_dir) / f"preds_fold_{fold_id}.csv"
        for fold_id in range(1, int(n_folds) + 1)
    ]
    missing = [str(path) for path in prediction_paths if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Cannot build OOF summary; missing fold prediction files: " + ", ".join(missing)
        )
    frames = [pd.read_csv(path) for path in prediction_paths]
    oof = pd.concat(frames, ignore_index=True)
    if "idx" not in oof.columns:
        raise ValueError("Fold prediction files must contain an 'idx' column for OOF aggregation.")
    if oof["idx"].duplicated().any():
        raise ValueError("OOF aggregation found duplicate sample indices across test folds.")

    keys = [str(key) for key in horizon_keys]

    def _columns_with_legacy_aliases(prefix: str) -> list[str]:
        """Resolve columns from both the canonical and pre-fix prediction schema.

        Older prediction files were made by merging a metadata frame that already
        contained ``mask_<horizon>`` with the prediction frame.  Pandas therefore
        renamed the two copies to ``mask_<horizon>_x`` and ``mask_<horizon>_y``.
        The prediction copy (``_x``) and metadata copy (``_y``) are equivalent for
        this dataset, but the OOF aggregator must accept those completed files so
        that five-fold experiments do not need to be retrained.
        """

        candidates_by_key = {
            key: [
                f"{prefix}_{key}",
                f"{prefix}_{key}_x",
                f"stroke_{prefix}_{key}",
                f"{prefix}_{key}_y",
                f"label_{prefix}_{key}",
            ]
            for key in keys
        }
        resolved = []
        missing = []
        for key, candidates in candidates_by_key.items():
            match = next((column for column in candidates if column in oof.columns), None)
            if match is None:
                missing.append(f"{prefix}_{key}")
            else:
                resolved.append(match)
        if missing:
            raise KeyError(
                f"OOF prediction files are missing required {prefix} columns: {missing}. "
                f"Available columns: {list(oof.columns)}"
            )
        return resolved

    label_columns = _columns_with_legacy_aliases("y_true")
    mask_columns = _columns_with_legacy_aliases("mask")
    score_columns = _columns_with_legacy_aliases("prob")
    labels = oof[label_columns].to_numpy(dtype=np.float32)
    masks = oof[mask_columns].to_numpy(dtype=np.float32)
    scores = oof[score_columns].to_numpy(dtype=np.float32)
    metrics = compute_multihorizon_metrics(labels, masks, scores, keys)

    # Normalize the persisted OOF table as well.  This keeps the output stable
    # for downstream audit scripts even when it was assembled from legacy fold
    # files containing ``*_x``/``*_y`` columns.
    for prefix, columns in (
        ("y_true", label_columns),
        ("mask", mask_columns),
        ("prob", score_columns),
    ):
        for key, source_column in zip(keys, columns):
            canonical = f"{prefix}_{key}"
            if source_column != canonical:
                oof[canonical] = oof[source_column]
            for suffix in ("_x", "_y"):
                legacy = f"{prefix}_{key}{suffix}"
                if legacy in oof.columns:
                    oof.drop(columns=legacy, inplace=True)
    os.makedirs(output_dir, exist_ok=True)
    metrics_path = Path(output_dir) / "oof_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2))
    pd.DataFrame(metrics.get("by_horizon", [])).to_csv(
        Path(output_dir) / "oof_metrics_by_horizon.csv",
        index=False,
    )
    oof.to_csv(Path(output_dir) / "oof_predictions.csv", index=False)
    return metrics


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
        # ``meta_df`` contains diagnostic columns named ``mask_<horizon>``.  Do
        # not let pandas suffix the prediction columns to ``_x``/``_y`` again;
        # preserve the canonical prediction schema and retain all other metadata.
        metadata = meta_df.drop(
            columns=[
                column
                for column in data
                if column != "idx" and column in meta_df.columns
            ],
            errors="ignore",
        )
        df = df.merge(metadata, on="idx", how="left")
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
