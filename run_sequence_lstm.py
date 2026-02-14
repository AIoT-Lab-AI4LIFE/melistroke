import os
import yaml
import json
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
import matplotlib.pyplot as plt

from src.sequence.dataset import SequenceDataset
from src.sequence.model import LSTMClassifier
from src.sequence.trainer import SequenceTrainer
from src.utils import setup_logger, set_seed


def compute_seq_stats(X_seq, lengths):
    parts = []
    for i, L in enumerate(lengths):
        if L > 0:
            parts.append(X_seq[i, :L])
    if not parts:
        stacked = np.zeros((1, X_seq.shape[2]), dtype=np.float32)
    else:
        stacked = np.concatenate(parts, axis=0)
    mean = stacked.mean(axis=0)
    std = stacked.std(axis=0)
    std[std < 1e-6] = 1.0
    return mean, std


def compute_static_stats(X_static):
    if X_static is None or X_static.size == 0:
        return None, None
    mean = X_static.mean(axis=0)
    std = X_static.std(axis=0)
    std[std < 1e-6] = 1.0
    return mean, std


def normalize_seq(X_seq, mean, std):
    return (X_seq - mean[None, None, :]) / std[None, None, :]


def normalize_static(X_static, mean, std):
    if X_static is None:
        return None
    return (X_static - mean[None, :]) / std[None, :]


def main():
    config_path = "configs/sequence_config.yaml"
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    set_seed(config["cv"]["random_state"])
    logger = setup_logger(config["output"]["log_dir"], "sequence_lstm")

    data_cfg = config["data"]
    npz = np.load(data_cfg["sequence_npz"], allow_pickle=True)
    X_seq = npz["X_seq"]
    X_static = npz["X_static"]
    lengths = npz["lengths"]
    y = npz["y"]
    subject_ids = npz["subject_id"]

    meta_df = pd.read_csv(data_cfg["meta_csv"])
    if "idx" not in meta_df.columns:
        meta_df["idx"] = np.arange(len(meta_df))

    logger.info(f"Loaded sequences: {X_seq.shape}, static: {X_static.shape}")
    logger.info(f"Classes: {np.unique(y)}")

    # GroupKFold by subject_id
    n_folds = int(config["cv"]["n_folds"])
    gkf = GroupKFold(n_splits=n_folds)
    val_ratio = float(config["cv"].get("val_ratio", 0.1))

    all_fold_metrics = []
    output_dir = config["output"]["result_dir"]
    os.makedirs(output_dir, exist_ok=True)

    for fold_id, (train_val_idx, test_idx) in enumerate(
        gkf.split(X_seq, y, groups=subject_ids), start=1
    ):
        logger.info(f"\n=== FOLD {fold_id}/{n_folds} ===")

        gss = GroupShuffleSplit(n_splits=1, test_size=val_ratio, random_state=fold_id)
        inner_train_idx, inner_val_idx = next(
            gss.split(
                X_seq[train_val_idx],
                y[train_val_idx],
                groups=subject_ids[train_val_idx],
            )
        )
        train_idx = train_val_idx[inner_train_idx]
        val_idx = train_val_idx[inner_val_idx]

        X_seq_train = X_seq[train_idx].copy()
        X_seq_val = X_seq[val_idx].copy()
        X_seq_test = X_seq[test_idx].copy()
        lengths_train = lengths[train_idx].copy()
        lengths_val = lengths[val_idx].copy()
        lengths_test = lengths[test_idx].copy()

        X_static_train = X_static[train_idx].copy()
        X_static_val = X_static[val_idx].copy()
        X_static_test = X_static[test_idx].copy()

        y_train = y[train_idx]
        y_val = y[val_idx]
        y_test = y[test_idx]
        logger.info(
            f"Split sizes | train: {len(train_idx)} | val: {len(val_idx)} | test: {len(test_idx)}"
        )

        # Normalize using train stats only
        seq_mean, seq_std = compute_seq_stats(X_seq_train, lengths_train)
        X_seq_train = normalize_seq(X_seq_train, seq_mean, seq_std)
        X_seq_val = normalize_seq(X_seq_val, seq_mean, seq_std)
        X_seq_test = normalize_seq(X_seq_test, seq_mean, seq_std)

        static_mean, static_std = compute_static_stats(X_static_train)
        X_static_train = normalize_static(X_static_train, static_mean, static_std)
        X_static_val = normalize_static(X_static_val, static_mean, static_std)
        X_static_test = normalize_static(X_static_test, static_mean, static_std)

        # Class weights (robust to missing classes in a fold)
        counts = np.bincount(y_train, minlength=int(config["model"]["num_classes"]))
        total = counts.sum()
        weights = np.zeros_like(counts, dtype=np.float32)
        for i, c in enumerate(counts):
            weights[i] = (total / (len(counts) * c)) if c > 0 else 0.0
        config["training"]["class_weights"] = weights.tolist()

        # Build datasets
        train_ds = SequenceDataset(
            X_seq_train,
            lengths_train,
            y_train,
            X_static=X_static_train,
            meta_idx=train_idx,
        )
        val_ds = SequenceDataset(
            X_seq_val,
            lengths_val,
            y_val,
            X_static=X_static_val,
            meta_idx=val_idx,
        )
        test_ds = SequenceDataset(
            X_seq_test,
            lengths_test,
            y_test,
            X_static=X_static_test,
            meta_idx=test_idx,
        )

        # Model
        model_cfg = config["model"]
        model = LSTMClassifier(
            input_dim=X_seq.shape[2],
            static_dim=X_static.shape[1],
            hidden_dim=int(model_cfg["hidden_dim"]),
            num_layers=int(model_cfg["num_layers"]),
            dropout=float(model_cfg["dropout"]),
            bidirectional=bool(model_cfg["bidirectional"]),
            num_classes=int(model_cfg["num_classes"]),
        )

        trainer = SequenceTrainer(model, train_ds, val_ds, config, logger, fold_id, output_dir)
        trainer.train()

        # Evaluate on TEST (untouched)
        test_loader = trainer._get_loader(test_ds, shuffle=False)
        test_metrics, _ = trainer.evaluate(test_loader)

        # Save test predictions with meta
        trainer.save_predictions(test_loader, meta_df)

        # Save test metrics + confusion matrix
        fold_res_dir = os.path.join(output_dir, "results")
        os.makedirs(fold_res_dir, exist_ok=True)
        metrics_path = os.path.join(fold_res_dir, f"test_metrics_fold_{fold_id}.json")
        with open(metrics_path, "w") as f:
            json.dump(
                {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in test_metrics.items()},
                f,
                indent=2,
            )

        cm = test_metrics.get("ConfusionMatrix")
        if cm is not None:
            cm_csv = os.path.join(fold_res_dir, f"confusion_matrix_test_fold_{fold_id}.csv")
            pd.DataFrame(cm, index=[0, 1, 2], columns=[0, 1, 2]).to_csv(cm_csv)
            plt.figure(figsize=(4, 4))
            plt.imshow(cm, interpolation="nearest", cmap="Blues")
            plt.title(f"Confusion Matrix Test Fold {fold_id}")
            plt.colorbar()
            tick_marks = np.arange(3)
            plt.xticks(tick_marks, [0, 1, 2])
            plt.yticks(tick_marks, [0, 1, 2])
            plt.xlabel("Predicted")
            plt.ylabel("True")
            plt.tight_layout()
            img_path = os.path.join(
                fold_res_dir, f"confusion_matrix_test_fold_{fold_id}.png"
            )
            plt.savefig(img_path, dpi=200)
            plt.close()

        # Collect TEST metrics
        all_fold_metrics.append(test_metrics)

    # Summary
    if all_fold_metrics:
        summary = {}
        keys = [k for k in all_fold_metrics[0].keys() if k != "ConfusionMatrix"]
        for k in keys:
            vals = [m[k] for m in all_fold_metrics]
            summary[k] = {"mean": float(np.mean(vals)), "std": float(np.std(vals))}

        summary_path = os.path.join(output_dir, "final_summary.json")
        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2)

        summary_df = pd.DataFrame(
            [
                {"Metric": k, "Mean": v["mean"], "Std": v["std"]}
                for k, v in summary.items()
            ]
        )
        summary_csv = os.path.join(output_dir, "final_summary.csv")
        summary_df.to_csv(summary_csv, index=False)

        logger.info("✅ Final summary saved.")


if __name__ == "__main__":
    main()
