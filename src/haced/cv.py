from __future__ import annotations

import json
import os
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import (
    GroupKFold,
    GroupShuffleSplit,
    StratifiedGroupKFold,
    StratifiedKFold,
    StratifiedShuffleSplit,
)

from src.haced.metrics import class_labels
from src.haced.clinical_features import split_digest


@dataclass(frozen=True)
class BenchmarkFold:
    fold_id: int
    train_idx: np.ndarray
    val_idx: np.ndarray
    test_idx: np.ndarray


def validate_hospital_disjoint_fold(meta_df: pd.DataFrame, fold: BenchmarkFold) -> None:
    """Fail before fitting anything if an external-hospital protocol is violated."""
    rows = {name: getattr(fold, f"{name}_idx") for name in ("train", "val", "test")}
    all_rows = np.concatenate(list(rows.values()))
    if len(all_rows) != len(meta_df) or len(np.unique(all_rows)) != len(meta_df):
        raise ValueError("External hospital split must cover every sample exactly once.")
    if "hospital_id" not in meta_df or meta_df["hospital_id"].isna().any():
        raise ValueError("External hospital evaluation requires hospital_id metadata.")
    for column in ("patient_id", "hospital_id"):
        sets = {name: set(meta_df.iloc[idx][column].tolist()) for name, idx in rows.items()}
        for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
            if sets[a] & sets[b]:
                raise ValueError(f"External hospital split overlaps {column}: {a}/{b}.")
    if "subset_split" in meta_df:
        for name, idx in rows.items():
            if not meta_df.iloc[idx]["subset_split"].eq(name).all():
                raise ValueError(f"Fixed split disagrees with dataset partition for {name}.")


def iter_grouped_cv_splits(
    y: np.ndarray,
    groups: np.ndarray,
    n_folds: int,
    val_ratio: float,
    random_state: int,
    strategy: str = "grouped",
    split_path: str | None = None,
    masks: np.ndarray | None = None,
    fold_manifest_path: str | None = None,
):
    y = np.asarray(y)
    groups = np.asarray(groups)
    x_dummy = np.zeros((len(y), 1), dtype=np.float32)
    strategy = str(strategy).lower().strip()

    if fold_manifest_path:
        with open(fold_manifest_path, encoding="utf-8") as handle:
            manifest = json.load(handle)
        if manifest.get("split_digest") != split_digest(y, groups, masks):
            raise ValueError("Frozen CV manifest disagrees with cohort/order/labels/masks. Run M1 audit.")
        folds = manifest.get("folds", [])
        if len(folds) != n_folds:
            raise ValueError("Frozen CV manifest fold count mismatch.")
        test_coverage = []
        resolved = []
        for expected_id, item in enumerate(folds, 1):
            if item.get("fold_id") != expected_id:
                raise ValueError("Frozen CV fold IDs must be consecutive.")
            indices = {name: np.asarray(item[f"{name}_idx"], dtype=np.int64)
                       for name in ("train", "val", "test")}
            combined = np.concatenate(list(indices.values()))
            if (any(not len(idx) for idx in indices.values()) or len(combined) != len(y)
                    or not np.array_equal(np.sort(combined), np.arange(len(y)))):
                raise ValueError("Frozen CV partitions must cover every sample exactly once.")
            patient_sets = [set(groups[idx].tolist()) for idx in indices.values()]
            if any(patient_sets[a] & patient_sets[b] for a, b in ((0, 1), (0, 2), (1, 2))):
                raise ValueError("Frozen CV has patient leakage.")
            test_coverage.extend(indices["test"].tolist())
            resolved.append(BenchmarkFold(expected_id, **{f"{k}_idx": v for k, v in indices.items()}))
        if not np.array_equal(np.sort(test_coverage), np.arange(len(y))):
            raise ValueError("Frozen outer-test folds must cover the cohort exactly once.")
        yield from resolved
        return

    if strategy in {"fixed_split", "fixed", "predefined"}:
        if not split_path:
            raise ValueError(
                "strategy='fixed_split' requires cv.split_path pointing at a JSON file "
                "with {'train': [...], 'val': [...], 'test': [...]} of patient ids."
            )
        with open(split_path) as f:
            splits = json.load(f)
        if not all(key in splits for key in ("train", "val", "test")):
            if "patients" in splits and all(
                key in splits["patients"] for key in ("train", "val", "test")
            ):
                splits = splits["patients"]
            elif "samples" in splits and all(
                key in splits["samples"] for key in ("train", "val", "test")
            ):
                splits = splits["samples"]
        for key in ("train", "val", "test"):
            if key not in splits:
                raise ValueError(f"split file {split_path} missing required key '{key}'.")

        idx_lookup: dict[int, list[int]] = {}
        for idx, patient_id in enumerate(groups.tolist()):
            idx_lookup.setdefault(int(patient_id), []).append(idx)

        def _resolve(name: str) -> np.ndarray:
            ids = [int(p) for p in splits[name]]
            mapped: list[int] = []
            for patient_id in ids:
                mapped.extend(idx_lookup.get(patient_id, []))
            return np.asarray(mapped, dtype=np.int64)

        train_idx = _resolve("train")
        val_idx = _resolve("val")
        test_idx = _resolve("test")
        if len(train_idx) == 0 or len(val_idx) == 0 or len(test_idx) == 0:
            raise ValueError(
                f"fixed_split produced empty partition: "
                f"train={len(train_idx)} val={len(val_idx)} test={len(test_idx)} "
                f"(check that patient_ids in {split_path} match groups in the loaded benchmark)."
            )
        yield BenchmarkFold(
            fold_id=1,
            train_idx=train_idx,
            val_idx=val_idx,
            test_idx=test_idx,
        )
        return

    if strategy == "stratified_grouped":
        y_array = np.asarray(y)
        mask_array = None if masks is None else np.asarray(masks)
        if y_array.ndim not in (1, 2):
            raise ValueError("stratified_grouped expects a 1-D or 2-D label array.")
        if y_array.ndim == 2 and mask_array is not None and mask_array.shape != y_array.shape:
            raise ValueError(
                f"stratified_grouped masks shape {mask_array.shape} does not match labels {y_array.shape}."
            )

        stratification_labels = _multihorizon_stratification_labels(y_array, mask_array)
        outer = StratifiedGroupKFold(
            n_splits=int(n_folds),
            shuffle=True,
            random_state=int(random_state),
        )
        outer_iter = outer.split(x_dummy, stratification_labels, groups=groups)
        for fold_id, (train_val_idx, test_idx) in enumerate(outer_iter, start=1):
            inner_bins = max(2, int(round(1.0 / float(val_ratio))))
            inner_labels = stratification_labels[train_val_idx]
            inner = StratifiedGroupKFold(
                n_splits=inner_bins,
                shuffle=True,
                random_state=int(random_state) + fold_id - 1,
            )
            _, inner_val_idx = next(
                inner.split(
                    x_dummy[train_val_idx],
                    inner_labels,
                    groups=groups[train_val_idx],
                )
            )
            val_idx = train_val_idx[inner_val_idx].astype(np.int64)
            train_idx = np.setdiff1d(train_val_idx, val_idx, assume_unique=False).astype(np.int64)
            yield BenchmarkFold(
                fold_id=fold_id,
                train_idx=train_idx,
                val_idx=val_idx,
                test_idx=test_idx,
            )
        return

    if strategy == "grouped":
        outer = GroupKFold(n_splits=int(n_folds))
        outer_iter = outer.split(x_dummy, y, groups=groups)
        for fold_id, (train_val_idx, test_idx) in enumerate(outer_iter, start=1):
            inner = GroupShuffleSplit(
                n_splits=1,
                test_size=float(val_ratio),
                random_state=int(random_state) + fold_id - 1,
            )
            inner_train_idx, inner_val_idx = next(
                inner.split(
                    x_dummy[train_val_idx],
                    y[train_val_idx],
                    groups=groups[train_val_idx],
                )
            )
            yield BenchmarkFold(
                fold_id=fold_id,
                train_idx=train_val_idx[inner_train_idx],
                val_idx=train_val_idx[inner_val_idx],
                test_idx=test_idx,
            )
        return

    if strategy == "stratified":
        outer = StratifiedKFold(
            n_splits=int(n_folds),
            shuffle=True,
            random_state=int(random_state),
        )
        outer_iter = outer.split(x_dummy, y)
        for fold_id, (train_val_idx, test_idx) in enumerate(outer_iter, start=1):
            inner = StratifiedShuffleSplit(
                n_splits=1,
                test_size=float(val_ratio),
                random_state=int(random_state) + fold_id - 1,
            )
            inner_train_idx, inner_val_idx = next(
                inner.split(
                    x_dummy[train_val_idx],
                    y[train_val_idx],
                )
            )
            yield BenchmarkFold(
                fold_id=fold_id,
                train_idx=train_val_idx[inner_train_idx],
                val_idx=train_val_idx[inner_val_idx],
                test_idx=test_idx,
            )
        return

    raise ValueError(
        f"Unsupported CV strategy '{strategy}'. Choose from {{'grouped', 'stratified', 'stratified_grouped'}}."
    )


def _multihorizon_stratification_labels(
    y: np.ndarray,
    masks: np.ndarray | None,
) -> np.ndarray:
    """Encode observed-negative/positive/censored states for group stratification."""

    labels = np.asarray(y)
    if labels.ndim == 1:
        return labels.astype(np.int64)
    if masks is None:
        observed = np.ones_like(labels, dtype=bool)
    else:
        observed = np.asarray(masks).astype(bool)
    states = np.where(observed, 1 + (labels > 0).astype(np.int64), 0)
    # Base-3 encoding keeps the complete five-horizon observation/event pattern
    # while avoiding a separate class for every horizon metric.
    powers = (3 ** np.arange(states.shape[1], dtype=np.int64)).reshape(1, -1)
    return (states * powers).sum(axis=1).astype(np.int64)


def save_test_metrics_and_confusion_matrix(
    test_metrics: dict,
    fold_id: int,
    fold_res_dir: str,
    task_num_classes: int,
) -> None:
    os.makedirs(fold_res_dir, exist_ok=True)
    metrics_path = os.path.join(fold_res_dir, f"test_metrics_fold_{fold_id}.json")
    with open(metrics_path, "w") as f:
        json.dump(_jsonify_metrics(test_metrics), f, indent=2)

    cm = test_metrics.get("ConfusionMatrix")
    if cm is None:
        return

    cm_labels = class_labels(task_num_classes)
    cm_csv = os.path.join(fold_res_dir, f"confusion_matrix_test_fold_{fold_id}.csv")
    pd.DataFrame(cm, index=cm_labels, columns=cm_labels).to_csv(cm_csv)

    plt.figure(figsize=(4, 4))
    plt.imshow(cm, interpolation="nearest", cmap="Blues")
    plt.title(f"Confusion Matrix Test Fold {fold_id}")
    plt.colorbar()
    tick_marks = np.arange(task_num_classes)
    plt.xticks(tick_marks, cm_labels)
    plt.yticks(tick_marks, cm_labels)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    img_path = os.path.join(fold_res_dir, f"confusion_matrix_test_fold_{fold_id}.png")
    plt.savefig(img_path, dpi=200)
    plt.close()


def save_metric_summary(all_fold_metrics: list[dict], output_dir: str) -> dict:
    if not all_fold_metrics:
        return {}

    summary = {}
    keys = [k for k in all_fold_metrics[0].keys() if k != "ConfusionMatrix"]
    for key in keys:
        values = [metric[key] for metric in all_fold_metrics]
        summary[key] = {
            "mean": float(np.mean(values)),
            "std": float(np.std(values)),
        }

    summary_path = os.path.join(output_dir, "final_summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    summary_df = pd.DataFrame(
        [{"Metric": key, "Mean": value["mean"], "Std": value["std"]} for key, value in summary.items()]
    )
    summary_csv = os.path.join(output_dir, "final_summary.csv")
    summary_df.to_csv(summary_csv, index=False)
    return summary


def _jsonify_metrics(metrics: dict) -> dict:
    return {
        key: (value.tolist() if hasattr(value, "tolist") else value)
        for key, value in metrics.items()
    }
