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
    StratifiedKFold,
    StratifiedShuffleSplit,
)

from src.sequence.classification_utils import class_labels


@dataclass(frozen=True)
class BenchmarkFold:
    fold_id: int
    train_idx: np.ndarray
    val_idx: np.ndarray
    test_idx: np.ndarray


def iter_grouped_cv_splits(
    y: np.ndarray,
    groups: np.ndarray,
    n_folds: int,
    val_ratio: float,
    random_state: int,
    strategy: str = "grouped",
    split_path: str | None = None,
):
    y = np.asarray(y)
    groups = np.asarray(groups)
    x_dummy = np.zeros((len(y), 1), dtype=np.float32)
    strategy = str(strategy).lower().strip()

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
        f"Unsupported CV strategy '{strategy}'. Choose from {{'grouped', 'stratified'}}."
    )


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
