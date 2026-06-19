from __future__ import annotations

import argparse
import os

import numpy as np
import torch
import yaml

from run_sequence_experiment import (
    build_model,
    build_times_from_raw,
    compute_seq_stats,
    compute_static_stats,
    normalize_seq,
    normalize_static,
    resolve_time_index,
)
from src.sequence.benchmark_cv import iter_grouped_cv_splits
from src.sequence.benchmark_loader import load_sequence_benchmark
from src.sequence.dataset import SequenceDataset
from src.sequence.ethos_dataset import EthosSequenceDataset
from src.sequence.ethos_tokenizer import EthosSequenceTokenizer
from src.sequence.gt_behrt_dataset import GTBEHRTDataset, GTBEHRTVisitTokenizer
from src.sequence.kedgn_dataset import KEDGNFeatureAdapter, KEDGNDataset, ensure_kedgn_variable_reps
from src.sequence.graph_builder import build_adjacency_matrix_from_sequences
from src.sequence.multihorizon import (
    compute_pos_weight,
    resolve_horizon_keys,
    save_multihorizon_metrics,
    save_multihorizon_summary,
)
from src.sequence.multihorizon_trainer import (
    MultiHorizonEthosTrainer,
    MultiHorizonGTBEHRTTrainer,
    MultiHorizonKEDGNTrainer,
    MultiHorizonSequenceTrainer,
)
from src.utils import set_seed, setup_logger


def align_meta(meta_df, labels, masks, horizon_keys):
    meta = meta_df.copy()
    meta.sort_values("idx", inplace=True)
    meta.reset_index(drop=True, inplace=True)
    idx_array = meta["idx"].to_numpy(dtype=np.int64)
    if idx_array.min() < 0 or idx_array.max() >= len(labels):
        raise ValueError("meta idx values are out of range for loaded labels.")
    for h, key in enumerate(horizon_keys):
        label_values = labels[idx_array, h].astype(np.int64)
        mask_values = masks[idx_array, h].astype(np.int64)
        meta[f"label_{key}"] = label_values
        meta[f"mask_{key}"] = mask_values
        meta[f"stroke_label_{key}"] = label_values
        meta[f"stroke_mask_{key}"] = mask_values
    return meta


def main(
    config_path: str,
    experiment: str | None = None,
    start_fold: int = 1,
    end_fold: int | None = None,
    max_samples: int | None = None,
    epochs: int | None = None,
    batch_size: int | None = None,
    cv_strategy: str | None = None,
):
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    if max_samples is not None:
        config.setdefault("data", {})["max_samples"] = int(max_samples)
    if cv_strategy is not None:
        config.setdefault("cv", {})["strategy"] = str(cv_strategy)

    exp_name = experiment or config.get("run_experiment")
    if not exp_name:
        raise ValueError("run_experiment is not set in config and --experiment not provided.")
    if exp_name not in config.get("experiments", {}):
        raise ValueError(f"Experiment '{exp_name}' not found in config.")

    exp_cfg = config["experiments"][exp_name]
    config["model"] = dict(exp_cfg["model"])
    config["training"] = dict(exp_cfg["training"])
    config["loss"] = dict(exp_cfg.get("loss", {}))
    if epochs is not None:
        config["training"]["epochs"] = int(epochs)
    if batch_size is not None:
        config["training"]["batch_size"] = int(batch_size)

    horizon_keys = resolve_horizon_keys(config)
    num_horizons = len(horizon_keys)
    config.setdefault("task", {})["type"] = "multi_horizon"
    config["task"]["num_horizons"] = num_horizons
    config["model"]["num_classes"] = num_horizons
    config["model"]["num_horizons"] = num_horizons

    set_seed(int(config["cv"]["random_state"]))
    root_output = config["paths"]["root_output_dir"]
    output_dir = os.path.join(root_output, exp_name)
    log_dir = os.path.join(output_dir, "logs")
    os.makedirs(log_dir, exist_ok=True)
    logger = setup_logger(log_dir, f"sequence_multihorizon_{exp_name}")

    if torch.cuda.is_available():
        logger.info(f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}")
        logger.info(f"Visible CUDA devices: {torch.cuda.device_count()}")
        for i in range(torch.cuda.device_count()):
            logger.info(f"GPU {i}: {torch.cuda.get_device_name(i)}")

    benchmark = load_sequence_benchmark(config)
    if benchmark.y_masks is None:
        raise ValueError("Multi-horizon runner requires label masks. Check data.label_keys/task.type.")
    X_seq = benchmark.X_seq
    X_static = benchmark.X_static
    lengths = benchmark.lengths
    y = benchmark.y_raw.astype(np.float32)
    y_masks = benchmark.y_masks.astype(np.float32)
    subject_ids = benchmark.groups
    meta_df = align_meta(benchmark.meta_df, y, y_masks, horizon_keys)

    logger.info(
        f"Loaded v2.1 benchmark | seq={X_seq.shape} | static={None if X_static is None else X_static.shape} | "
        f"horizons={horizon_keys} | observed={y_masks.sum(axis=0).astype(int).tolist()} | "
        f"positives={(y * y_masks).sum(axis=0).astype(int).tolist()}"
    )

    feature_meta = benchmark.feature_meta or {}
    model_cfg = config["model"]
    model_type = str(model_cfg.get("type", "lstm"))
    time_index = resolve_time_index(model_cfg, feature_meta)
    time_scale = float(model_cfg.get("time_scale", 365.0))
    split_y = y[:, -1].astype(np.int64)

    n_folds = int(config["cv"].get("n_folds", 1))
    end_fold = n_folds if end_fold is None else int(end_fold)
    all_test_metrics = []

    for fold in iter_grouped_cv_splits(
        y=split_y,
        groups=subject_ids,
        n_folds=n_folds,
        val_ratio=float(config["cv"].get("val_ratio", 0.1)),
        random_state=int(config["cv"]["random_state"]),
        strategy=str(config["cv"].get("strategy", "fixed_split")),
        split_path=config["cv"].get("split_path"),
    ):
        if fold.fold_id < int(start_fold) or fold.fold_id > end_fold:
            logger.info(f"Skipping fold {fold.fold_id}/{n_folds}")
            continue
        logger.info(f"\n=== FOLD {fold.fold_id}/{n_folds} ===")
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

        if model_type == "gt_behrt":
            tok_cfg = model_cfg.get("tokenizer", {})
            tokenizer = GTBEHRTVisitTokenizer(
                feature_names=list((feature_meta or {}).get("dyn_feature_names", [])),
                static_feature_names=list((feature_meta or {}).get("static_feature_names", [])),
                max_nodes_per_visit=int(tok_cfg.get("max_nodes_per_visit", 32)),
                num_value_bins=int(tok_cfg.get("num_value_bins", 10)),
                include_icd=bool(tok_cfg.get("include_icd", True)),
                include_lab_bins=bool(tok_cfg.get("include_lab_bins", True)),
                include_omr_bins=bool(tok_cfg.get("include_omr_bins", True)),
                min_values_for_bins=int(tok_cfg.get("min_values_for_bins", 8)),
            ).fit(X_seq_train_raw, lengths_train)
            tok_dir = os.path.join(output_dir, "tokenizers")
            os.makedirs(tok_dir, exist_ok=True)
            tokenizer.dump_metadata(os.path.join(tok_dir, f"gt_behrt_tokenizer_fold_{fold.fold_id}.json"))
            logger.info(
                f"GT-BEHRT tokenizer | vocab={tokenizer.vocab_size} | "
                f"max_nodes_per_visit={tokenizer.max_nodes_per_visit} | bins={tokenizer.num_value_bins}"
            )

            times_train_days = build_times_from_raw(X_seq_train_raw, lengths_train, time_index, 1.0)
            times_val_days = build_times_from_raw(X_seq_val_raw, lengths_val, time_index, 1.0)
            times_test_days = build_times_from_raw(X_seq_test_raw, lengths_test, time_index, 1.0)
            train_ds = GTBEHRTDataset(
                X_seq_train_raw,
                lengths_train,
                y[fold.train_idx],
                y_masks[fold.train_idx],
                tokenizer=tokenizer,
                X_static=X_static_train,
                times_days=times_train_days,
                meta_idx=fold.train_idx,
            )
            val_ds = GTBEHRTDataset(
                X_seq_val_raw,
                lengths_val,
                y[fold.val_idx],
                y_masks[fold.val_idx],
                tokenizer=tokenizer,
                X_static=X_static_val,
                times_days=times_val_days,
                meta_idx=fold.val_idx,
            )
            test_ds = GTBEHRTDataset(
                X_seq_test_raw,
                lengths_test,
                y[fold.test_idx],
                y_masks[fold.test_idx],
                tokenizer=tokenizer,
                X_static=X_static_test,
                times_days=times_test_days,
                meta_idx=fold.test_idx,
            )
            static_dim = X_static.shape[1] if X_static is not None else 0
            model = build_model(
                model_cfg,
                input_dim=X_seq.shape[2],
                static_dim=static_dim,
                vocab_size=tokenizer.vocab_size,
                max_visits=X_seq.shape[1],
                time_feature_index=time_index,
            )
            trainer = MultiHorizonGTBEHRTTrainer(
                model, train_ds, val_ds, config, logger, fold.fold_id, output_dir, horizon_keys, model_name=model_type
            )
        elif model_type == "kedgn":
            var_cfg = dict(model_cfg.get("variables", {}) or {})
            adapter = KEDGNFeatureAdapter(
                feature_names=list((feature_meta or {}).get("dyn_feature_names", [])),
                patients_jsonl=config.get("data", {}).get("patients_jsonl"),
                include_icd=bool(var_cfg.get("include_icd", True)),
                include_labs=bool(var_cfg.get("include_labs", True)),
                include_omr=bool(var_cfg.get("include_omr", True)),
                normalize_continuous=bool(var_cfg.get("normalize_continuous", True)),
                time_scale=float(model_cfg.get("time_scale", time_scale)),
            ).fit(X_seq_train_raw, lengths_train)
            tok_dir = os.path.join(output_dir, "tokenizers")
            os.makedirs(tok_dir, exist_ok=True)
            adapter.dump_metadata(os.path.join(tok_dir, f"kedgn_adapter_fold_{fold.fold_id}.json"))

            semantic_cfg = dict(model_cfg.get("semantic", {}) or {})
            semantic_cfg.setdefault("plm_rep_dim", int(model_cfg.get("plm_rep_dim", 768)))
            variable_reps = ensure_kedgn_variable_reps(
                adapter.variable_metadata(),
                semantic_cfg,
                logger=logger,
            )
            logger.info(
                f"KEDGN adapter | variables={adapter.num_variables} | "
                f"semantic_reps={tuple(variable_reps.shape)}"
            )

            times_train_days = build_times_from_raw(X_seq_train_raw, lengths_train, time_index, 1.0)
            times_val_days = build_times_from_raw(X_seq_val_raw, lengths_val, time_index, 1.0)
            times_test_days = build_times_from_raw(X_seq_test_raw, lengths_test, time_index, 1.0)
            train_ds = KEDGNDataset(
                X_seq_train_raw,
                lengths_train,
                y[fold.train_idx],
                y_masks[fold.train_idx],
                adapter,
                X_static=X_static_train,
                times_days=times_train_days,
                meta_idx=fold.train_idx,
            )
            val_ds = KEDGNDataset(
                X_seq_val_raw,
                lengths_val,
                y[fold.val_idx],
                y_masks[fold.val_idx],
                adapter,
                X_static=X_static_val,
                times_days=times_val_days,
                meta_idx=fold.val_idx,
            )
            test_ds = KEDGNDataset(
                X_seq_test_raw,
                lengths_test,
                y[fold.test_idx],
                y_masks[fold.test_idx],
                adapter,
                X_static=X_static_test,
                times_days=times_test_days,
                meta_idx=fold.test_idx,
            )
            static_dim = X_static.shape[1] if X_static is not None else 0
            model = build_model(
                model_cfg,
                input_dim=X_seq.shape[2],
                static_dim=static_dim,
                max_visits=X_seq.shape[1],
                time_feature_index=time_index,
                num_variables=adapter.num_variables,
                variable_reps=variable_reps,
            )
            trainer = MultiHorizonKEDGNTrainer(
                model, train_ds, val_ds, config, logger, fold.fold_id, output_dir, horizon_keys, model_name=model_type
            )
        elif model_type == "ethos_transformer":
            tok_cfg = model_cfg.get("tokenizer", {})
            tokenizer = EthosSequenceTokenizer(
                n_quantiles=int(tok_cfg.get("n_quantiles", 10)),
                max_seq_len=int(tok_cfg.get("max_seq_len", 512)),
                dynamic_top_k=int(tok_cfg.get("dynamic_top_k", 12)),
                static_top_k=int(tok_cfg.get("static_top_k", 8)),
                time_feature_index=time_index,
                include_time_tokens=bool(tok_cfg.get("include_time_tokens", True)),
                num_classes=2,
            )
            tokenizer.fit(X_seq_train_raw, lengths_train, X_static=X_static_train, times=times_train)
            dummy_train = np.zeros((len(fold.train_idx),), dtype=np.int64)
            dummy_val = np.zeros((len(fold.val_idx),), dtype=np.int64)
            dummy_test = np.zeros((len(fold.test_idx),), dtype=np.int64)
            tokenized_train = tokenizer.transform(X_seq_train_raw, lengths_train, dummy_train, X_static_train, times_train)
            tokenized_val = tokenizer.transform(X_seq_val_raw, lengths_val, dummy_val, X_static_val, times_val)
            tokenized_test = tokenizer.transform(X_seq_test_raw, lengths_test, dummy_test, X_static_test, times_test)
            tok_dir = os.path.join(output_dir, "tokenizers")
            os.makedirs(tok_dir, exist_ok=True)
            tokenizer.dump_metadata(os.path.join(tok_dir, f"ethos_tokenizer_fold_{fold.fold_id}.json"))
            train_ds = EthosSequenceDataset(
                tokenized_train,
                meta_idx=fold.train_idx,
                labels=y[fold.train_idx],
                label_mask=y_masks[fold.train_idx],
            )
            val_ds = EthosSequenceDataset(
                tokenized_val,
                meta_idx=fold.val_idx,
                labels=y[fold.val_idx],
                label_mask=y_masks[fold.val_idx],
            )
            test_ds = EthosSequenceDataset(
                tokenized_test,
                meta_idx=fold.test_idx,
                labels=y[fold.test_idx],
                label_mask=y_masks[fold.test_idx],
            )
            static_dim = X_static.shape[1] if X_static is not None else 0
            model = build_model(
                model_cfg,
                input_dim=X_seq.shape[2],
                static_dim=static_dim,
                vocab_size=tokenizer.vocab_size,
                max_visits=X_seq.shape[1],
                time_feature_index=time_index,
            )
            trainer = MultiHorizonEthosTrainer(
                model, train_ds, val_ds, config, logger, fold.fold_id, output_dir, horizon_keys, model_name=model_type
            )
        else:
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
                model, train_ds, val_ds, config, logger, fold.fold_id, output_dir, horizon_keys, model_name=model_type
            )

        trainer.train()
        test_loader = trainer._get_loader(test_ds, shuffle=False)
        test_metrics, _ = trainer.evaluate(test_loader)
        save_multihorizon_metrics(test_metrics, os.path.join(output_dir, "results"), prefix="test", fold_id=fold.fold_id)
        trainer.save_predictions(test_loader, meta_df)
        all_test_metrics.append(test_metrics)

    summary = save_multihorizon_summary(all_test_metrics, output_dir)
    if summary:
        logger.info("Final multi-horizon summary saved.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run structured multi-horizon sequence experiments on stroke v2.1.")
    parser.add_argument("--config", type=str, default="configs/sequence_stroke_v2_1_existing_methods_config.yaml")
    parser.add_argument("--experiment", type=str, default=None)
    parser.add_argument("--start-fold", type=int, default=1)
    parser.add_argument("--end-fold", type=int, default=None)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--cv-strategy", type=str, default=None)
    args = parser.parse_args()
    main(
        args.config,
        experiment=args.experiment,
        start_fold=args.start_fold,
        end_fold=args.end_fold,
        max_samples=args.max_samples,
        epochs=args.epochs,
        batch_size=args.batch_size,
        cv_strategy=args.cv_strategy,
    )
