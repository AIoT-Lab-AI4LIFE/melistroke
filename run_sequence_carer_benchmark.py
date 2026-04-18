import argparse
import os

import numpy as np
import torch
import yaml
from transformers import AutoTokenizer

from src.sequence.benchmark_cv import (
    iter_grouped_cv_splits,
    save_metric_summary,
    save_test_metrics_and_confusion_matrix,
)
from src.sequence.carer_benchmark import (
    CANONICAL_RACE_CATEGORIES,
    CARERBenchmarkDataset,
    CARERBenchmarkTrainer,
    build_carer_model,
    compute_lab_stats,
    load_carer_benchmark_bundle,
    load_rationale_map,
    resolve_rationales_path,
)
from src.sequence.classification_utils import (
    remap_stroke_labels,
    resolve_positive_labels,
    resolve_task_num_classes,
)
from src.utils import set_seed, setup_logger


def align_meta_with_task_labels(meta_df, y_raw, y_task):
    meta = meta_df.copy()
    meta.sort_values("idx", inplace=True)
    meta.reset_index(drop=True, inplace=True)

    if len(meta) != len(y_task):
        raise ValueError(
            f"meta length ({len(meta)}) does not match label length ({len(y_task)})."
        )

    idx_array = meta["idx"].to_numpy(dtype=np.int64)
    meta["stroke_label_raw"] = np.asarray(y_raw, dtype=np.int64)[idx_array]
    meta["stroke_label"] = np.asarray(y_task, dtype=np.int64)[idx_array]
    return meta


def select_records(records, indices):
    return [records[int(i)] for i in np.asarray(indices, dtype=np.int64)]


def log_param_counts(logger, model):
    n_total = sum(p.numel() for p in model.parameters())
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Params: {n_total:,} total | {n_train:,} trainable")


def main(config_path="configs/sequence_carer_model_benchmark_config.yaml", experiment=None):
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    exp_name = experiment or config.get("run_experiment")
    if not exp_name:
        raise ValueError("run_experiment is not set in config and --experiment not provided.")
    if exp_name not in config.get("experiments", {}):
        raise ValueError(f"Experiment '{exp_name}' not found in config.")

    exp_cfg = config["experiments"][exp_name]
    config["model"] = exp_cfg["model"]
    config["training"] = exp_cfg["training"]
    config["rationale"] = {
        **config.get("rationale", {}),
        **exp_cfg.get("rationale", {}),
    }

    task_num_classes = resolve_task_num_classes(
        config, fallback=int(config["model"].get("num_classes", 2))
    )
    if task_num_classes != 2:
        raise ValueError("CARER benchmark runner currently supports only task.num_classes=2.")
    config.setdefault("task", {})
    config["task"]["num_classes"] = task_num_classes

    set_seed(config["cv"]["random_state"])

    root_output = config["paths"]["root_output_dir"]
    output_dir = os.path.join(root_output, exp_name)
    log_dir = os.path.join(output_dir, "logs")
    os.makedirs(log_dir, exist_ok=True)
    logger = setup_logger(log_dir, f"sequence_carer_{exp_name}")

    if torch.cuda.is_available():
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", None)
        logger.info(f"CUDA_VISIBLE_DEVICES={visible}")
        logger.info(f"Visible CUDA devices: {torch.cuda.device_count()}")
        for i in range(torch.cuda.device_count()):
            logger.info(f"GPU {i}: {torch.cuda.get_device_name(i)}")

    bundle = load_carer_benchmark_bundle(config)
    positive_labels = resolve_positive_labels(config)
    y = remap_stroke_labels(bundle.y_raw, task_num_classes, positive_labels=positive_labels)
    meta_df = align_meta_with_task_labels(bundle.meta_df, y_raw=bundle.y_raw, y_task=y)
    subject_ids = bundle.groups

    logger.info(
        f"Loaded CARER benchmark | patients={len(bundle.records)} | max_visits={bundle.max_visits} | "
        f"visit_truncation={bundle.visit_truncation}"
    )
    logger.info(
        f"ICD features for CARER={len(bundle.icd_codes) + int(bundle.include_icd_other_bucket)} "
        f"(top_k={len(bundle.icd_codes)}, other={bundle.include_icd_other_bucket}, "
        f"full_vocab={bundle.full_icd_vocab_size}) | labs={len(bundle.lab_names)} | "
        f"lab_value_key={bundle.lab_value_key}"
    )

    rationale_enabled = bool(config.get("rationale", {}).get("enabled", True))
    rationale_map = load_rationale_map(
        resolve_rationales_path(config),
        enabled=rationale_enabled,
        logger=logger,
    )

    tokenizer = AutoTokenizer.from_pretrained(config["model"]["clinical_longformer"])

    n_folds = int(config["cv"]["n_folds"])
    val_ratio = float(config["cv"].get("val_ratio", 0.1))
    random_state = int(config["cv"]["random_state"])
    all_fold_metrics = []

    for fold in iter_grouped_cv_splits(
        y=y,
        groups=subject_ids,
        n_folds=n_folds,
        val_ratio=val_ratio,
        random_state=random_state,
        strategy=str(config["cv"].get("strategy", "grouped")),
    ):
        logger.info(f"\n=== FOLD {fold.fold_id}/{n_folds} ===")
        logger.info(
            f"Split sizes | train: {len(fold.train_idx)} | val: {len(fold.val_idx)} | test: {len(fold.test_idx)}"
        )
        train_counts = np.bincount(y[fold.train_idx], minlength=task_num_classes)
        logger.info(f"Train label counts={train_counts.tolist()}")

        train_records = select_records(bundle.records, fold.train_idx)
        val_records = select_records(bundle.records, fold.val_idx)
        test_records = select_records(bundle.records, fold.test_idx)
        normalize_labs = bundle.lab_value_key != "z_value"
        lab_mean, lab_std, lab_counts = compute_lab_stats(
            train_records,
            bundle.lab_names,
            value_key=bundle.lab_value_key,
        )
        logger.info(
            f"Lab source={bundle.lab_value_key} | normalize_labs={normalize_labs} | "
            f"observed_counts={lab_counts.astype(int).tolist()}"
        )

        train_ds = CARERBenchmarkDataset(
            records=train_records,
            labels=y[fold.train_idx],
            meta_idx=fold.train_idx,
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
        )
        val_ds = CARERBenchmarkDataset(
            records=val_records,
            labels=y[fold.val_idx],
            meta_idx=fold.val_idx,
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
        )
        test_ds = CARERBenchmarkDataset(
            records=test_records,
            labels=y[fold.test_idx],
            meta_idx=fold.test_idx,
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
        )

        model = build_carer_model(
            config=config,
            num_icd_codes=len(bundle.icd_codes) + int(bundle.include_icd_other_bucket),
            num_lab_items=len(bundle.lab_names),
            demo_input_dim=1 + 2 + len(CANONICAL_RACE_CATEGORIES),
        )
        log_param_counts(logger, model)

        trainer = CARERBenchmarkTrainer(
            model=model,
            train_ds=train_ds,
            val_ds=val_ds,
            config=config,
            logger=logger,
            fold_id=fold.fold_id,
            output_dir=output_dir,
            tokenizer=tokenizer,
            model_name="carer",
        )
        trainer.train()

        test_loader = trainer._get_loader(test_ds, shuffle=False)
        test_metrics, _ = trainer.evaluate(test_loader)
        trainer.save_predictions(test_loader, meta_df)
        save_test_metrics_and_confusion_matrix(
            test_metrics=test_metrics,
            fold_id=fold.fold_id,
            fold_res_dir=os.path.join(output_dir, "results"),
            task_num_classes=task_num_classes,
        )
        all_fold_metrics.append(test_metrics)

    summary = save_metric_summary(all_fold_metrics, output_dir)
    if summary:
        logger.info("Final summary saved.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run CARER benchmark experiments with sequence-style CV/output layout."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/sequence_carer_model_benchmark_config.yaml",
    )
    parser.add_argument("--experiment", type=str, default=None)
    args = parser.parse_args()
    main(args.config, experiment=args.experiment)
