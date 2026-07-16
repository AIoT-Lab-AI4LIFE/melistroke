import os
import argparse
import yaml
import numpy as np
import torch

from src.sequence.benchmark_cv import (
    iter_grouped_cv_splits,
    save_metric_summary,
    save_test_metrics_and_confusion_matrix,
)
from src.sequence.benchmark_loader import load_sequence_benchmark
from src.sequence.classification_utils import (
    remap_stroke_labels,
    resolve_positive_labels,
    resolve_task_num_classes,
)
from src.sequence.dataset import SequenceDataset
from src.sequence.model import LSTMClassifier
from src.sequence.hitanet import HiTANetClassifier
from src.sequence.ode_gat import ODEGATClassifier
from src.sequence.trainer import SequenceTrainer
from src.sequence.graph_builder import build_adjacency_matrix_from_sequences
from src.sequence.losses import ODEGATCompositeLoss
from src.sequence.ethos_dataset import EthosSequenceDataset
from src.sequence.ethos_model import EthosTransformerLM
from src.sequence.ethos_trainer import EthosSequenceTrainer
from src.sequence.ethos_tokenizer import EthosSequenceTokenizer
from src.sequence.gt_behrt import GTBEHRTClassifier
from src.sequence.kedgn import KEDGNClassifier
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


def compute_balanced_class_weights(y_train, num_classes):
    counts = np.bincount(y_train, minlength=int(num_classes))
    total = counts.sum()
    weights = np.zeros_like(counts, dtype=np.float32)
    for i, c in enumerate(counts):
        weights[i] = (total / (len(counts) * c)) if c > 0 else 0.0
    return counts, weights


def resolve_time_index(model_cfg, feature_meta):
    if model_cfg.get("time_mode", "feature") == "uniform":
        return None
    if "time_feature_index" in model_cfg:
        return int(model_cfg["time_feature_index"])
    time_name = model_cfg.get("time_feature_name", "delta_days")
    if feature_meta and "dyn_feature_names" in feature_meta:
        names = feature_meta["dyn_feature_names"]
        if time_name in names:
            return int(names.index(time_name))
    return None


def build_times_from_raw(X_seq_raw, lengths, time_index, time_scale):
    if time_index is None:
        return None
    delta = X_seq_raw[:, :, time_index]
    delta = np.where(delta < 0, 0.0, delta)
    times = np.cumsum(delta, axis=1)
    if time_scale and time_scale > 0:
        times = times / float(time_scale)
    return times.astype(np.float32)


def build_model(
    model_cfg,
    input_dim,
    static_dim,
    vocab_size=None,
    max_visits=None,
    time_feature_index=None,
    num_variables=None,
    variable_reps=None,
):
    model_type = model_cfg.get("type", "lstm")
    if model_type == "lstm":
        return LSTMClassifier(
            input_dim=input_dim,
            static_dim=static_dim,
            hidden_dim=int(model_cfg["hidden_dim"]),
            num_layers=int(model_cfg["num_layers"]),
            dropout=float(model_cfg["dropout"]),
            bidirectional=bool(model_cfg["bidirectional"]),
            num_classes=int(model_cfg["num_classes"]),
        )

    if model_type == "ode_gat":
        ode_cfg = model_cfg["ode"]
        gat_cfg = model_cfg["gat"]
        fusion_cfg = model_cfg["fusion"]
        return ODEGATClassifier(
            input_dim=input_dim,
            static_dim=static_dim,
            num_classes=int(model_cfg["num_classes"]),
            ode_hidden=int(ode_cfg["hidden_dim"]),
            gat_hidden=int(gat_cfg["hidden_dim"]),
            gat_heads=int(gat_cfg["num_heads"]),
            gat_dropout=float(gat_cfg["dropout"]),
            mlp_hidden=fusion_cfg["mlp_hidden"],
            mlp_dropout=float(fusion_cfg.get("dropout", 0.2)),
            solver=ode_cfg.get("solver", "dopri5"),
            atol=float(ode_cfg.get("atol", 1e-3)),
            rtol=float(ode_cfg.get("rtol", 1e-3)),
            max_delta_t=ode_cfg.get("max_delta_t"),
        )

    if model_type == "ethos_transformer":
        if vocab_size is None:
            raise ValueError("vocab_size is required for ethos_transformer.")
        tr_cfg = model_cfg["transformer"]
        tok_cfg = model_cfg.get("tokenizer", {})
        return EthosTransformerLM(
            vocab_size=int(vocab_size),
            max_seq_len=int(tok_cfg.get("max_seq_len", 512)),
            d_model=int(tr_cfg.get("d_model", 256)),
            num_heads=int(tr_cfg.get("num_heads", 8)),
            num_layers=int(tr_cfg.get("num_layers", 4)),
            ff_mult=int(tr_cfg.get("ff_mult", 4)),
            dropout=float(tr_cfg.get("dropout", 0.1)),
            tie_weights=bool(tr_cfg.get("tie_weights", True)),
            num_horizons=(
                int(model_cfg["num_horizons"])
                if model_cfg.get("num_horizons") is not None
                else None
            ),
        )

    if model_type == "gt_behrt":
        if vocab_size is None:
            raise ValueError("vocab_size is required for gt_behrt.")
        tok_cfg = model_cfg.get("tokenizer", {})
        graph_cfg = model_cfg.get("graph", {})
        temporal_cfg = model_cfg.get("temporal", {})
        graph_embed_dim = int(graph_cfg.get("embed_dim", model_cfg.get("graph_embed_dim", 108)))
        return GTBEHRTClassifier(
            vocab_size=int(vocab_size),
            num_horizons=int(model_cfg.get("num_horizons", model_cfg["num_classes"])),
            max_visits=int(tok_cfg.get("max_visits", max_visits or 50)),
            graph_embed_dim=graph_embed_dim,
            graph_layers=int(graph_cfg.get("num_layers", 3)),
            graph_heads=int(graph_cfg.get("num_heads", 2)),
            graph_dropout=float(graph_cfg.get("dropout", model_cfg.get("graph_dropout_prob", 0.2))),
            hidden_size=int(temporal_cfg.get("hidden_size", graph_embed_dim * 5)),
            temporal_layers=int(temporal_cfg.get("num_layers", model_cfg.get("num_hidden_layers", 6))),
            temporal_heads=int(temporal_cfg.get("num_heads", model_cfg.get("num_attention_heads", 12))),
            intermediate_size=int(temporal_cfg.get("intermediate_size", model_cfg.get("intermediate_size", 512))),
            dropout=float(temporal_cfg.get("dropout", model_cfg.get("hidden_dropout_prob", 0.2))),
            age_vocab_size=int(temporal_cfg.get("age_vocab_size", 103)),
            time_vocab_size=int(temporal_cfg.get("time_vocab_size", 367)),
            type_vocab_size=int(temporal_cfg.get("type_vocab_size", 11)),
        )

    if model_type == "kedgn":
        if num_variables is None:
            raise ValueError("num_variables is required for KEDGN.")
        if variable_reps is None:
            raise ValueError("variable_reps is required for KEDGN.")
        semantic_cfg = dict(model_cfg.get("semantic", {}) or {})
        plm_rep_dim = int(model_cfg.get("plm_rep_dim", semantic_cfg.get("plm_rep_dim", variable_reps.shape[1])))
        return KEDGNClassifier(
            num_variables=int(num_variables),
            num_horizons=int(model_cfg.get("num_horizons", model_cfg["num_classes"])),
            hidden_dim=int(model_cfg.get("hidden_dim", 12)),
            static_dim=int(static_dim),
            classifier_hidden=int(model_cfg.get("classifier_hidden", 200)),
            rarity_alpha=float(model_cfg.get("rarity_alpha", 1.0)),
            query_vector_dim=int(model_cfg.get("query_vector_dim", 5)),
            node_emb_dim=int(model_cfg.get("node_emb_dim", 16)),
            plm_rep_dim=plm_rep_dim,
            variable_reps=variable_reps,
            use_static=bool(model_cfg.get("use_static", True)),
        )

    if model_type == "hitanet":
        return HiTANetClassifier(
            input_dim=input_dim,
            static_dim=static_dim,
            num_classes=int(model_cfg["num_classes"]),
            hidden_dim=int(model_cfg.get("hidden_dim", 256)),
            time_hidden_dim=int(model_cfg.get("time_hidden_dim", 64)),
            key_hidden_dim=int(model_cfg.get("key_hidden_dim", 64)),
            time_attn_dim=int(model_cfg.get("time_attn_dim", 64)),
            num_heads=int(model_cfg.get("num_heads", 4)),
            num_layers=int(model_cfg.get("num_layers", 1)),
            ff_dim=int(model_cfg.get("ff_dim", 1024)),
            dropout=float(model_cfg.get("dropout", 0.5)),
            max_visits=int(model_cfg.get("max_visits", max_visits or 50)),
            time_scale=float(model_cfg.get("time_scale", 365.0)),
            time_feature_index=time_feature_index,
            use_static=bool(model_cfg.get("use_static", True)),
        )

    raise ValueError(f"Unknown model type: {model_type}")


def align_meta_with_task_labels(meta_df, y_raw, y_task):
    meta = meta_df.copy()
    meta.sort_values("idx", inplace=True)
    meta.reset_index(drop=True, inplace=True)

    if len(meta) != len(y_task):
        raise ValueError(
            f"meta_csv length ({len(meta)}) does not match sequence labels length ({len(y_task)})."
        )

    idx_array = meta["idx"].to_numpy(dtype=np.int64)
    if idx_array.min() < 0 or idx_array.max() >= len(y_task):
        raise ValueError("meta_csv idx values are out of range for the loaded sequence labels.")

    meta["stroke_label_raw"] = np.asarray(y_raw, dtype=np.int64)[idx_array]
    meta["stroke_label"] = np.asarray(y_task, dtype=np.int64)[idx_array]
    return meta


def main(config_path: str = "configs/sequence_config.yaml", experiment: str | None = None):
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    exp_name = experiment or config.get("run_experiment")
    exp_alias = {
        "exp03_ethos_transformer": "exp03_ethos_supervised_cv",
    }
    if exp_name in exp_alias and exp_alias[exp_name] in config.get("experiments", {}):
        exp_name = exp_alias[exp_name]
    if not exp_name:
        raise ValueError("run_experiment is not set in config and --experiment not provided.")
    if exp_name not in config.get("experiments", {}):
        raise ValueError(f"Experiment '{exp_name}' not found in config.")

    exp_cfg = config["experiments"][exp_name]
    config["model"] = exp_cfg["model"]
    config["training"] = exp_cfg["training"]
    config["loss"] = exp_cfg.get("loss", {})
    task_num_classes = resolve_task_num_classes(
        config, fallback=int(config["model"].get("num_classes", 3))
    )
    config.setdefault("task", {})
    config["task"]["num_classes"] = task_num_classes
    config["model"]["num_classes"] = task_num_classes

    set_seed(config["cv"]["random_state"])

    root_output = config["paths"]["root_output_dir"]
    output_dir = os.path.join(root_output, exp_name)
    log_dir = os.path.join(output_dir, "logs")
    os.makedirs(log_dir, exist_ok=True)
    logger = setup_logger(log_dir, f"sequence_{exp_name}")

    if torch.cuda.is_available():
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", None)
        logger.info(f"CUDA_VISIBLE_DEVICES={visible}")
        logger.info(f"Visible CUDA devices: {torch.cuda.device_count()}")
        for i in range(torch.cuda.device_count()):
            logger.info(f"GPU {i}: {torch.cuda.get_device_name(i)}")

    benchmark = load_sequence_benchmark(config)
    X_seq = benchmark.X_seq
    X_static = benchmark.X_static
    lengths = benchmark.lengths
    y_raw = benchmark.y_raw
    subject_ids = benchmark.groups

    meta_df = benchmark.meta_df
    positive_labels = resolve_positive_labels(config)
    y = remap_stroke_labels(y_raw, task_num_classes, positive_labels=positive_labels)
    meta_df = align_meta_with_task_labels(meta_df, y_raw=y_raw, y_task=y)

    static_shape = X_static.shape if X_static is not None else None
    logger.info(
        f"Loaded benchmark format={benchmark.data_format} | seq={X_seq.shape} | static={static_shape}"
    )
    logger.info(
        f"Task num_classes={task_num_classes} | raw labels={np.unique(y_raw)} | train labels={np.unique(y)}"
    )

    feature_meta = benchmark.feature_meta
    model_cfg = config["model"]
    model_type = model_cfg.get("type", "lstm")

    time_index = resolve_time_index(model_cfg, feature_meta)
    time_scale = float(model_cfg.get("time_scale", 365.0))
    if model_type in ("ode_gat", "ethos_transformer", "hitanet"):
        if time_index is None:
            logger.info("Time feature not resolved; using uniform time steps.")
        else:
            logger.info(f"Using time feature index {time_index} with scale {time_scale}.")

    n_folds = int(config["cv"]["n_folds"])
    all_fold_metrics = []

    for fold in iter_grouped_cv_splits(
        y=y,
        groups=subject_ids,
        n_folds=n_folds,
        val_ratio=float(config["cv"].get("val_ratio", 0.1)),
        random_state=int(config["cv"]["random_state"]),
        strategy=str(config["cv"].get("strategy", "grouped")),
        split_path=config["cv"].get("split_path"),
    ):
        fold_id = fold.fold_id
        train_idx = fold.train_idx
        val_idx = fold.val_idx
        test_idx = fold.test_idx
        logger.info(f"\n=== FOLD {fold_id}/{n_folds} ===")

        X_seq_train_raw = X_seq[train_idx].copy()
        X_seq_val_raw = X_seq[val_idx].copy()
        X_seq_test_raw = X_seq[test_idx].copy()
        lengths_train = lengths[train_idx].copy()
        lengths_val = lengths[val_idx].copy()
        lengths_test = lengths[test_idx].copy()

        if X_static is not None:
            X_static_train = X_static[train_idx].copy()
            X_static_val = X_static[val_idx].copy()
            X_static_test = X_static[test_idx].copy()
        else:
            X_static_train = None
            X_static_val = None
            X_static_test = None

        y_train = y[train_idx]
        y_val = y[val_idx]
        y_test = y[test_idx]
        logger.info(
            f"Split sizes | train: {len(train_idx)} | val: {len(val_idx)} | test: {len(test_idx)}"
        )
        counts, weights = compute_balanced_class_weights(y_train, task_num_classes)
        config["training"]["class_weights"] = weights.tolist()
        logger.info(
            f"Train label counts={counts.tolist()} | class_weights={weights.round(4).tolist()}"
        )

        times_train = build_times_from_raw(
            X_seq_train_raw, lengths_train, time_index, time_scale
        )
        times_val = build_times_from_raw(
            X_seq_val_raw, lengths_val, time_index, time_scale
        )
        times_test = build_times_from_raw(
            X_seq_test_raw, lengths_test, time_index, time_scale
        )

        if model_type == "ethos_transformer":
            tok_cfg = model_cfg.get("tokenizer", {})
            tokenizer = EthosSequenceTokenizer(
                n_quantiles=int(tok_cfg.get("n_quantiles", 10)),
                max_seq_len=int(tok_cfg.get("max_seq_len", 512)),
                dynamic_top_k=int(tok_cfg.get("dynamic_top_k", 12)),
                static_top_k=int(tok_cfg.get("static_top_k", 8)),
                time_feature_index=time_index,
                include_time_tokens=bool(tok_cfg.get("include_time_tokens", True)),
                num_classes=task_num_classes,
            )
            tokenizer.fit(
                X_seq=X_seq_train_raw,
                lengths=lengths_train,
                X_static=X_static_train,
                times=times_train,
            )

            tokenized_train = tokenizer.transform(
                X_seq=X_seq_train_raw,
                lengths=lengths_train,
                y=y_train,
                X_static=X_static_train,
                times=times_train,
            )
            tokenized_val = tokenizer.transform(
                X_seq=X_seq_val_raw,
                lengths=lengths_val,
                y=y_val,
                X_static=X_static_val,
                times=times_val,
            )
            tokenized_test = tokenizer.transform(
                X_seq=X_seq_test_raw,
                lengths=lengths_test,
                y=y_test,
                X_static=X_static_test,
                times=times_test,
            )

            tok_dir = os.path.join(output_dir, "tokenizers")
            os.makedirs(tok_dir, exist_ok=True)
            tok_meta_path = os.path.join(tok_dir, f"ethos_tokenizer_fold_{fold_id}.json")
            tokenizer.dump_metadata(tok_meta_path)
            logger.info(
                f"ETHOS tokenizer | vocab_size={tokenizer.vocab_size} | "
                f"dyn={len(tokenizer.dynamic_indices)} | sta={len(tokenizer.static_indices)}"
            )

            train_ds = EthosSequenceDataset(tokenized_train, meta_idx=train_idx)
            val_ds = EthosSequenceDataset(tokenized_val, meta_idx=val_idx)
            test_ds = EthosSequenceDataset(tokenized_test, meta_idx=test_idx)

            static_dim = X_static.shape[1] if X_static is not None else 0
            model = build_model(
                model_cfg,
                input_dim=X_seq.shape[2],
                static_dim=static_dim,
                vocab_size=tokenizer.vocab_size,
                max_visits=X_seq.shape[1],
                time_feature_index=time_index,
            )
            trainer = EthosSequenceTrainer(
                model,
                train_ds,
                val_ds,
                config,
                logger,
                fold_id,
                output_dir,
                label_token_ids=tokenizer.label_token_ids,
                model_name=model_type,
            )
        else:
            # Normalize using train stats only
            seq_mean, seq_std = compute_seq_stats(X_seq_train_raw, lengths_train)
            X_seq_train = normalize_seq(X_seq_train_raw, seq_mean, seq_std)
            X_seq_val = normalize_seq(X_seq_val_raw, seq_mean, seq_std)
            X_seq_test = normalize_seq(X_seq_test_raw, seq_mean, seq_std)

            static_mean, static_std = compute_static_stats(X_static_train)
            X_static_train = normalize_static(X_static_train, static_mean, static_std)
            X_static_val = normalize_static(X_static_val, static_mean, static_std)
            X_static_test = normalize_static(X_static_test, static_mean, static_std)

            criterion = None
            if model_type == "ode_gat":
                loss_cfg = config.get("loss", {})
                criterion = ODEGATCompositeLoss(
                    lambda_1=float(loss_cfg.get("lambda_1", 0.1)),
                    lambda_2=float(loss_cfg.get("lambda_2", 0.01)),
                    ce_mode=str(loss_cfg.get("ce_mode", "last")),
                    classification_loss=str(loss_cfg.get("classification_loss", "cross_entropy")),
                    focal_gamma=float(loss_cfg.get("focal_gamma", 2.0)),
                    class_weights=weights.tolist(),
                )

            train_ds = SequenceDataset(
                X_seq_train,
                lengths_train,
                y_train,
                X_static=X_static_train,
                meta_idx=train_idx,
                times=times_train,
            )
            val_ds = SequenceDataset(
                X_seq_val,
                lengths_val,
                y_val,
                X_static=X_static_val,
                meta_idx=val_idx,
                times=times_val,
            )
            test_ds = SequenceDataset(
                X_seq_test,
                lengths_test,
                y_test,
                X_static=X_static_test,
                meta_idx=test_idx,
                times=times_test,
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

            trainer = SequenceTrainer(
                model,
                train_ds,
                val_ds,
                config,
                logger,
                fold_id,
                output_dir,
                model_name=model_type,
                criterion=criterion,
            )
        trainer.train()

        # Evaluate on TEST (untouched)
        test_loader = trainer._get_loader(test_ds, shuffle=False)
        test_eval = trainer.evaluate(test_loader)
        if isinstance(test_eval, tuple) and len(test_eval) == 4:
            test_metrics, _, _, _ = test_eval
        else:
            test_metrics, _ = test_eval

        # Save test predictions with meta
        trainer.save_predictions(test_loader, meta_df)

        # Save test metrics + confusion matrix
        save_test_metrics_and_confusion_matrix(
            test_metrics=test_metrics,
            fold_id=fold_id,
            fold_res_dir=os.path.join(output_dir, "results"),
            task_num_classes=task_num_classes,
        )
        all_fold_metrics.append(test_metrics)

    if save_metric_summary(all_fold_metrics, output_dir):
        logger.info("✅ Final summary saved.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run sequence experiments (LSTM / ODE-GAT / ETHOS-Transformer / HiTANet)."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/sequence_config.yaml",
        help="Path to YAML config file.",
    )
    parser.add_argument(
        "--experiment",
        type=str,
        default=None,
        help="Override run_experiment in config.",
    )
    args = parser.parse_args()
    main(args.config, experiment=args.experiment)
