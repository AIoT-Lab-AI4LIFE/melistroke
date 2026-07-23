#!/usr/bin/env python
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from transformers import AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from run_sequence_experiment import (  # noqa: E402
    build_model,
    build_times_from_raw,
    compute_seq_stats,
    compute_static_stats,
    normalize_seq,
    normalize_static,
    resolve_time_index,
)
from run_sequence_multihorizon import align_meta  # noqa: E402
from src.sequence.benchmark_cv import iter_grouped_cv_splits  # noqa: E402
from src.sequence.benchmark_loader import load_sequence_benchmark  # noqa: E402
from src.sequence.carer_benchmark import (  # noqa: E402
    ADDITIONAL_BASELINE_TYPES,
    CANONICAL_RACE_CATEGORIES,
    CARERBenchmarkDataset,
    CARERMultiHorizonTrainer,
    build_carer_model,
    compute_lab_stats,
    load_carer_benchmark_bundle,
    load_rationale_map,
    resolve_rationales_path,
)
from src.sequence.dataset import SequenceDataset  # noqa: E402
from src.sequence.graph_builder import build_adjacency_matrix_from_sequences  # noqa: E402
from src.sequence.multihorizon import (  # noqa: E402
    compute_pos_weight,
    resolve_horizon_keys,
    save_multihorizon_metrics,
    save_multihorizon_summary,
)
from src.sequence.multihorizon_trainer import MultiHorizonSequenceTrainer  # noqa: E402
from src.utils import set_seed, setup_logger  # noqa: E402


SUPPORTED_MODEL_TYPES = {"lstm", "ode_gat", "hitanet"}
CARER_MODEL_TYPES = {
    "carer",
    "time_aware_carer",
    "chrono_concept_carer",
    "latent_temporal_evidence_carer",
    "haced_surv_carer",
    "haced_rank_carer",
    "haced_ts_carer",
    "matched_discrete_hazard_carer",
    "tft_bce_carer",
    "deephit_single_carer",
}


def _load_config(config_path: str, experiment: str | None, batch_size: int | None) -> tuple[dict, str]:
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    exp_name = experiment or config.get("run_experiment")
    if not exp_name:
        raise ValueError("run_experiment is not set in config and --experiment was not provided.")
    if exp_name not in config.get("experiments", {}):
        raise ValueError(f"Experiment '{exp_name}' not found in config.")

    exp_cfg = config["experiments"][exp_name]
    config["model"] = dict(exp_cfg["model"])
    config["training"] = dict(exp_cfg["training"])
    config["loss"] = dict(exp_cfg.get("loss", {}))
    config["rationale"] = {**config.get("rationale", {}), **exp_cfg.get("rationale", {})}
    if batch_size is not None:
        config["training"]["batch_size"] = int(batch_size)
    return config, exp_name


def _default_checkpoint_path(output_dir: Path, model_type: str, fold_id: int) -> Path:
    return output_dir / "models" / f"{model_type}_fold_{fold_id}_best.pth"


def _torch_load(path: Path, map_location: torch.device) -> Any:
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def _state_dict_from_checkpoint(checkpoint: Any) -> dict[str, torch.Tensor]:
    if isinstance(checkpoint, dict):
        if "model" in checkpoint:
            return checkpoint["model"]
        if "model_state_dict" in checkpoint:
            return checkpoint["model_state_dict"]
        if checkpoint and all(torch.is_tensor(value) for value in checkpoint.values()):
            return checkpoint
    raise ValueError(
        "Unsupported checkpoint format. Expected a dict with key 'model' or 'model_state_dict'."
    )


def _checkpoint_metrics(checkpoint: Any) -> dict | None:
    if isinstance(checkpoint, dict) and isinstance(checkpoint.get("metrics"), dict):
        return checkpoint["metrics"]
    return None




def _is_carer_config(config: dict) -> bool:
    data_format = str(config.get("data", {}).get("format", "")).strip().lower()
    model_type = str(config.get("model", {}).get("type", "")).strip().lower()
    return data_format == "carer_jsonl_benchmark" or model_type in CARER_MODEL_TYPES or model_type.endswith("_carer")


def _find_fold(config: dict, y: np.ndarray, groups: np.ndarray, fold_id: int):
    split_y = y[:, -1].astype(np.int64) if y.ndim > 1 else y.astype(np.int64)
    n_folds = int(config["cv"].get("n_folds", 1))
    for fold in iter_grouped_cv_splits(
        y=split_y,
        groups=groups,
        n_folds=n_folds,
        val_ratio=float(config["cv"].get("val_ratio", 0.1)),
        random_state=int(config["cv"]["random_state"]),
        strategy=str(config["cv"].get("strategy", "fixed_split")),
        split_path=config["cv"].get("split_path"),
    ):
        if fold.fold_id == int(fold_id):
            return fold, n_folds
    raise ValueError(f"Fold {fold_id} was not produced by the configured CV splitter.")


def select_records(records: list[dict], indices: np.ndarray) -> list[dict]:
    return [records[int(i)] for i in np.asarray(indices, dtype=np.int64)]


def evaluate_carer_fold(
    *,
    config: dict,
    exp_name: str,
    fold_id: int,
    checkpoint_path: Path | None,
    output_dir: Path,
    logger,
    save_val_from_checkpoint: bool,
) -> dict:
    horizon_keys = resolve_horizon_keys(config)
    num_horizons = len(horizon_keys)
    config.setdefault("task", {})["type"] = "multi_horizon"
    config["task"]["num_horizons"] = num_horizons
    config["model"]["num_classes"] = num_horizons
    config["model"]["num_horizons"] = num_horizons

    bundle = load_carer_benchmark_bundle(config)
    if bundle.y_masks is None:
        raise ValueError("CARER multi-horizon evaluation requires label masks.")

    y = bundle.y_raw.astype(np.float32)
    y_masks = bundle.y_masks.astype(np.float32)
    meta_df = align_meta(bundle.meta_df, y, y_masks, horizon_keys)
    logger.info(
        f"Loaded CARER benchmark | samples={len(bundle.records)} | max_visits={bundle.max_visits} | "
        f"horizons={horizon_keys} | observed={y_masks.sum(axis=0).astype(int).tolist()} | "
        f"positives={(y * y_masks).sum(axis=0).astype(int).tolist()}"
    )
    logger.info(
        f"ICD features={len(bundle.icd_codes) + int(bundle.include_icd_other_bucket)} "
        f"(top_k={len(bundle.icd_codes)}, other={bundle.include_icd_other_bucket}, full_vocab={bundle.full_icd_vocab_size}) | "
        f"labs={len(bundle.lab_names)} | lab_value_key={bundle.lab_value_key}"
    )

    fold, n_folds = _find_fold(config, y, bundle.groups, fold_id)
    logger.info(f"Evaluating CARER fold {fold.fold_id}/{n_folds}")
    logger.info(
        f"Split sizes | train={len(fold.train_idx)} | val={len(fold.val_idx)} | test={len(fold.test_idx)}"
    )
    logger.info(f"Train pos_weight={compute_pos_weight(y[fold.train_idx], y_masks[fold.train_idx]).round(4).tolist()}")

    rationale_enabled = bool(config.get("rationale", {}).get("enabled", False))
    use_notes = bool(config.get("model", {}).get("use_notes", False))
    note_mode = str(config.get("model", {}).get("note_mode", "patient")).strip().lower()
    note_sources = config.get("data", {}).get("note_sources", ["discharge", "radiology"])
    note_char_per_visit = config.get("data", {}).get("note_char_per_visit", 2000)
    rationale_map = load_rationale_map(resolve_rationales_path(config), enabled=rationale_enabled, logger=logger)
    tokenizer = AutoTokenizer.from_pretrained(config["model"]["clinical_longformer"])

    train_records = select_records(bundle.records, fold.train_idx)
    val_records = select_records(bundle.records, fold.val_idx)
    test_records = select_records(bundle.records, fold.test_idx)
    normalize_labs = bundle.lab_value_key != "z_value"
    lab_mean, lab_std, lab_counts = compute_lab_stats(train_records, bundle.lab_names, value_key=bundle.lab_value_key)
    logger.info(
        f"Lab source={bundle.lab_value_key} | normalize_labs={normalize_labs} | "
        f"observed_counts={lab_counts.astype(int).tolist()}"
    )

    common_ds = dict(
        icd_codes=bundle.icd_codes,
        include_icd_other_bucket=bundle.include_icd_other_bucket,
        lab_names=bundle.lab_names,
        rationale_map=rationale_map,
        max_visits=bundle.max_visits,
        use_rationale=rationale_enabled,
        lab_mean=lab_mean,
        lab_std=lab_std,
        lab_value_key=bundle.lab_value_key,
        normalize_labs=normalize_labs,
        use_notes=use_notes,
        note_sources=note_sources,
        note_char_per_visit=note_char_per_visit,
        note_mode=note_mode,
        horizon_days=list(config.get("task", {}).get("horizons_days", [7, 30, 90, 180, 365])),
    )
    train_ds = CARERBenchmarkDataset(
        records=train_records,
        labels=y[fold.train_idx],
        label_masks=y_masks[fold.train_idx],
        meta_idx=fold.train_idx,
        **common_ds,
    )
    val_ds = CARERBenchmarkDataset(
        records=val_records,
        labels=y[fold.val_idx],
        label_masks=y_masks[fold.val_idx],
        meta_idx=fold.val_idx,
        **common_ds,
    )
    test_ds = CARERBenchmarkDataset(
        records=test_records,
        labels=y[fold.test_idx],
        label_masks=y_masks[fold.test_idx],
        meta_idx=fold.test_idx,
        **common_ds,
    )

    model = build_carer_model(
        config=config,
        num_icd_codes=len(bundle.icd_codes) + int(bundle.include_icd_other_bucket),
        num_lab_items=len(bundle.lab_names),
        demo_input_dim=1 + 2 + len(CANONICAL_RACE_CATEGORIES),
        output_dim=num_horizons,
    )
    trainer = CARERMultiHorizonTrainer(
        model=model,
        train_ds=train_ds,
        val_ds=val_ds,
        config=config,
        logger=logger,
        fold_id=fold.fold_id,
        output_dir=str(output_dir),
        tokenizer=tokenizer,
        horizon_keys=horizon_keys,
        model_name=(
            exp_name
            if str(config["model"].get("type", "")).lower() in ADDITIONAL_BASELINE_TYPES
            else "carer"
        ),
    )

    if checkpoint_path is None:
        checkpoint_name = (
            exp_name
            if str(config["model"].get("type", "")).lower() in ADDITIONAL_BASELINE_TYPES
            else "carer"
        )
        checkpoint_path = _default_checkpoint_path(output_dir, checkpoint_name, fold.fold_id)
    checkpoint_path = checkpoint_path.resolve()
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    checkpoint = _torch_load(checkpoint_path, map_location=trainer.device)
    trainer.model.load_state_dict(_state_dict_from_checkpoint(checkpoint))
    logger.info(f"Loaded CARER checkpoint: {checkpoint_path}")
    if isinstance(checkpoint, dict) and "epoch" in checkpoint:
        logger.info(f"Checkpoint best epoch: {checkpoint['epoch']}")

    res_dir = output_dir / "results"
    if save_val_from_checkpoint:
        val_metrics = _checkpoint_metrics(checkpoint)
        if val_metrics:
            save_multihorizon_metrics(val_metrics, str(res_dir), prefix="val", fold_id=fold.fold_id)
            logger.info("Saved validation metrics from checkpoint.")

    test_loader = trainer._get_loader(test_ds, shuffle=False)
    test_metrics, test_loss = trainer.evaluate(test_loader)
    save_multihorizon_metrics(test_metrics, str(res_dir), prefix="test", fold_id=fold.fold_id)
    trainer.save_predictions(test_loader, meta_df)
    logger.info(
        f"Test loss={test_loss:.4f} | macro_AUPRC={test_metrics['macro']['macro_AUPRC']:.4f} | "
        f"macro_AUC={test_metrics['macro']['macro_AUC']:.4f}"
    )
    logger.info(f"Saved test metrics under: {res_dir}")
    logger.info(f"Saved test predictions under: {output_dir / 'predictions'}")
    return test_metrics


def evaluate_fold(
    *,
    config: dict,
    exp_name: str,
    fold_id: int,
    checkpoint_path: Path | None,
    output_dir: Path,
    logger,
    save_val_from_checkpoint: bool,
) -> dict:
    horizon_keys = resolve_horizon_keys(config)
    num_horizons = len(horizon_keys)
    config.setdefault("task", {})["type"] = "multi_horizon"
    config["task"]["num_horizons"] = num_horizons
    config["model"]["num_classes"] = num_horizons
    config["model"]["num_horizons"] = num_horizons

    benchmark = load_sequence_benchmark(config)
    if benchmark.y_masks is None:
        raise ValueError("Multi-horizon evaluation requires label masks.")

    X_seq = benchmark.X_seq
    X_static = benchmark.X_static
    lengths = benchmark.lengths
    y = benchmark.y_raw.astype(np.float32)
    y_masks = benchmark.y_masks.astype(np.float32)
    subject_ids = benchmark.groups
    meta_df = align_meta(benchmark.meta_df, y, y_masks, horizon_keys)

    logger.info(
        f"Loaded benchmark | seq={X_seq.shape} | static={None if X_static is None else X_static.shape} | "
        f"horizons={horizon_keys}"
    )

    feature_meta = benchmark.feature_meta or {}
    model_cfg = config["model"]
    model_type = str(model_cfg.get("type", "lstm"))
    if model_type not in SUPPORTED_MODEL_TYPES:
        raise ValueError(
            f"This recovery script currently supports {sorted(SUPPORTED_MODEL_TYPES)} only; "
            f"got model type '{model_type}'."
        )

    time_index = resolve_time_index(model_cfg, feature_meta)
    time_scale = float(model_cfg.get("time_scale", 365.0))
    fold, n_folds = _find_fold(config, y, subject_ids, fold_id)
    logger.info(f"Evaluating fold {fold.fold_id}/{n_folds}")
    logger.info(
        f"Split sizes | train={len(fold.train_idx)} | val={len(fold.val_idx)} | test={len(fold.test_idx)}"
    )
    pos_weight = compute_pos_weight(y[fold.train_idx], y_masks[fold.train_idx])
    logger.info(f"Train pos_weight={pos_weight.round(4).tolist()}")

    X_seq_train_raw = X_seq[fold.train_idx].copy()
    X_seq_val_raw = X_seq[fold.val_idx].copy()
    X_seq_test_raw = X_seq[fold.test_idx].copy()
    lengths_train = lengths[fold.train_idx].copy()
    lengths_val = lengths[fold.val_idx].copy()
    lengths_test = lengths[fold.test_idx].copy()
    X_static_train = None if X_static is None else X_static[fold.train_idx].copy()
    X_static_val = None if X_static is None else X_static[fold.val_idx].copy()
    X_static_test = None if X_static is None else X_static[fold.test_idx].copy()

    times_train = build_times_from_raw(X_seq_train_raw, lengths_train, time_index, time_scale)
    times_val = build_times_from_raw(X_seq_val_raw, lengths_val, time_index, time_scale)
    times_test = build_times_from_raw(X_seq_test_raw, lengths_test, time_index, time_scale)

    seq_mean, seq_std = compute_seq_stats(X_seq_train_raw, lengths_train)
    X_seq_train = normalize_seq(X_seq_train_raw, seq_mean, seq_std)
    X_seq_val = normalize_seq(X_seq_val_raw, seq_mean, seq_std)
    X_seq_test = normalize_seq(X_seq_test_raw, seq_mean, seq_std)
    static_mean, static_std = compute_static_stats(X_static_train)
    X_static_train = normalize_static(X_static_train, static_mean, static_std)
    X_static_val = normalize_static(X_static_val, static_mean, static_std)
    X_static_test = normalize_static(X_static_test, static_mean, static_std)

    train_ds = SequenceDataset(
        X_seq_train,
        lengths_train,
        y[fold.train_idx],
        X_static=X_static_train,
        meta_idx=fold.train_idx,
        times=times_train,
        y_mask=y_masks[fold.train_idx],
    )
    val_ds = SequenceDataset(
        X_seq_val,
        lengths_val,
        y[fold.val_idx],
        X_static=X_static_val,
        meta_idx=fold.val_idx,
        times=times_val,
        y_mask=y_masks[fold.val_idx],
    )
    test_ds = SequenceDataset(
        X_seq_test,
        lengths_test,
        y[fold.test_idx],
        X_static=X_static_test,
        meta_idx=fold.test_idx,
        times=times_test,
        y_mask=y_masks[fold.test_idx],
    )

    static_dim = X_static.shape[1] if X_static is not None else 0
    model = build_model(
        model_cfg,
        input_dim=X_seq.shape[2],
        static_dim=static_dim,
        max_visits=X_seq.shape[1],
        time_feature_index=time_index,
    )
    if model_type == "ode_gat":
        adj = build_adjacency_matrix_from_sequences(
            X_seq_train,
            lengths_train,
            threshold=float(model_cfg.get("adj_threshold", 0.3)),
        )
        model.set_adj_matrix(adj)

    trainer = MultiHorizonSequenceTrainer(
        model,
        train_ds,
        val_ds,
        config,
        logger,
        fold.fold_id,
        str(output_dir),
        horizon_keys,
        model_name=model_type,
    )

    if checkpoint_path is None:
        checkpoint_path = _default_checkpoint_path(output_dir, model_type, fold.fold_id)
    checkpoint_path = checkpoint_path.resolve()
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    checkpoint = _torch_load(checkpoint_path, map_location=trainer.device)
    trainer.model.load_state_dict(_state_dict_from_checkpoint(checkpoint))
    logger.info(f"Loaded checkpoint: {checkpoint_path}")
    if isinstance(checkpoint, dict) and "epoch" in checkpoint:
        logger.info(f"Checkpoint best epoch: {checkpoint['epoch']}")

    res_dir = output_dir / "results"
    if save_val_from_checkpoint:
        val_metrics = _checkpoint_metrics(checkpoint)
        if val_metrics:
            save_multihorizon_metrics(val_metrics, str(res_dir), prefix="val", fold_id=fold.fold_id)
            logger.info("Saved validation metrics from checkpoint.")

    test_loader = trainer._get_loader(test_ds, shuffle=False)
    test_metrics, test_loss = trainer.evaluate(test_loader)
    save_multihorizon_metrics(test_metrics, str(res_dir), prefix="test", fold_id=fold.fold_id)
    trainer.save_predictions(test_loader, meta_df)
    logger.info(
        f"Test loss={test_loss:.4f} | macro_AUPRC={test_metrics['macro']['macro_AUPRC']:.4f} | "
        f"macro_AUC={test_metrics['macro']['macro_AUC']:.4f}"
    )
    logger.info(f"Saved test metrics under: {res_dir}")
    logger.info(f"Saved test predictions under: {output_dir / 'predictions'}")
    return test_metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate a saved multi-horizon sequence checkpoint after an interrupted run."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/sequence_ami_v2_1_existing_methods_config.yaml",
        help="Path to the multi-horizon config used for training.",
    )
    parser.add_argument("--experiment", type=str, required=True, help="Experiment name in the config.")
    parser.add_argument("--fold", type=int, default=1, help="Fold id to evaluate.")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Checkpoint path. Defaults to <output_dir>/models/<model>_fold_<fold>_best.pth.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output directory. Defaults to <paths.root_output_dir>/<experiment>.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Override evaluation batch size. Defaults to the experiment config batch size.",
    )
    parser.add_argument(
        "--no-save-val",
        action="store_true",
        help="Do not write validation metrics stored in the checkpoint.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config, exp_name = _load_config(args.config, args.experiment, args.batch_size)
    set_seed(int(config["cv"]["random_state"]))

    output_dir = (
        Path(args.output_dir)
        if args.output_dir is not None
        else Path(config["paths"]["root_output_dir"]) / exp_name
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    log_dir = output_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(str(log_dir), f"recover_multihorizon_{exp_name}")

    if torch.cuda.is_available():
        logger.info(f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}")
        logger.info(f"Visible CUDA devices: {torch.cuda.device_count()}")
        for i in range(torch.cuda.device_count()):
            logger.info(f"GPU {i}: {torch.cuda.get_device_name(i)}")

    checkpoint_path = Path(args.checkpoint) if args.checkpoint else None
    evaluator = evaluate_carer_fold if _is_carer_config(config) else evaluate_fold
    test_metrics = evaluator(
        config=config,
        exp_name=exp_name,
        fold_id=args.fold,
        checkpoint_path=checkpoint_path,
        output_dir=output_dir,
        logger=logger,
        save_val_from_checkpoint=not args.no_save_val,
    )
    save_multihorizon_summary([test_metrics], str(output_dir))
    logger.info("Final multi-horizon summary saved.")


if __name__ == "__main__":
    main()
