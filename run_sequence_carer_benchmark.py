import argparse
import json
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


def load_saved_test_metrics(results_dir: str, n_folds: int, logger=None):
    metrics = []
    found_folds = []
    for fold_id in range(1, int(n_folds) + 1):
        path = os.path.join(results_dir, f"test_metrics_fold_{fold_id}.json")
        if not os.path.exists(path):
            continue
        with open(path, "r") as f:
            metrics.append(json.load(f))
        found_folds.append(fold_id)
    if logger is not None:
        logger.info(
            f"Saved test metric files found for folds={found_folds if found_folds else []}"
        )
    return metrics


def main(
    config_path="configs/sequence_carer_model_benchmark_config.yaml",
    experiment=None,
    start_fold: int = 1,
    end_fold: int | None = None,
    resume: str | None = None,
):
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
    if resume is not None:
        # CLI flag wins over any config-level resume_path; "auto" => let the
        # trainer pick last.pth or best.pth in the model_dir.
        config["training"]["resume_path"] = resume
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
    use_notes = bool(config.get("model", {}).get("use_notes", False))
    model_type = str(config.get("model", {}).get("type", "carer")).strip().lower()
    note_mode = str(config.get("model", {}).get("note_mode", "patient")).strip().lower()
    note_sources = config.get("data", {}).get("note_sources", ["discharge", "radiology"])
    note_char_per_visit = config.get("data", {}).get("note_char_per_visit", 2000)
    rationale_map = load_rationale_map(
        resolve_rationales_path(config),
        enabled=rationale_enabled,
        logger=logger,
    )

    tokenizer = AutoTokenizer.from_pretrained(config["model"]["clinical_longformer"])

    n_folds = int(config["cv"]["n_folds"])
    val_ratio = float(config["cv"].get("val_ratio", 0.1))
    random_state = int(config["cv"]["random_state"])
    start_fold = int(start_fold)
    end_fold = n_folds if end_fold is None else int(end_fold)
    if start_fold < 1 or end_fold < start_fold or end_fold > n_folds:
        raise ValueError(
            f"Invalid fold range start={start_fold}, end={end_fold}, n_folds={n_folds}."
        )
    logger.info(f"Requested fold range: {start_fold}-{end_fold}")
    logger.info(
        f"CARER model_type={model_type} | raw note branch enabled={use_notes} | "
        f"note_mode={note_mode} | note_sources={note_sources} | "
        f"note_char_per_visit={note_char_per_visit} | "
        f"max_note_tokens={int(config['training'].get('max_note_tokens', 1536))}"
    )
    all_fold_metrics = []

    for fold in iter_grouped_cv_splits(
        y=y,
        groups=subject_ids,
        n_folds=n_folds,
        val_ratio=val_ratio,
        random_state=random_state,
        strategy=str(config["cv"].get("strategy", "grouped")),
        split_path=config["cv"].get("split_path"),
    ):
        if fold.fold_id < start_fold or fold.fold_id > end_fold:
            logger.info(
                f"Skipping fold {fold.fold_id}/{n_folds} (outside requested range {start_fold}-{end_fold})."
            )
            continue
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
            use_notes=use_notes,
            note_sources=note_sources,
            note_char_per_visit=note_char_per_visit,
            note_mode=note_mode,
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
            use_notes=use_notes,
            note_sources=note_sources,
            note_char_per_visit=note_char_per_visit,
            note_mode=note_mode,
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
            use_notes=use_notes,
            note_sources=note_sources,
            note_char_per_visit=note_char_per_visit,
            note_mode=note_mode,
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

    saved_metrics = load_saved_test_metrics(os.path.join(output_dir, "results"), n_folds, logger=logger)
    if len(saved_metrics) == n_folds:
        summary = save_metric_summary(saved_metrics, output_dir)
        if summary:
            logger.info("Final summary saved from all folds.")
    else:
        logger.info(
            f"Final summary not written yet: found {len(saved_metrics)}/{n_folds} saved test metric files."
        )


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
    parser.add_argument("--start-fold", type=int, default=1)
    parser.add_argument("--end-fold", type=int, default=None)
    parser.add_argument(
        "--resume",
        nargs="?",
        const="auto",
        default=None,
        help=(
            "Resume training from a checkpoint. Bare --resume (no value) auto-detects "
            "<model_dir>/carer_fold_<id>_last.pth, falling back to ..._best.pth. "
            "Pass an explicit .pth path to load that file."
        ),
    )
    args = parser.parse_args()
    main(
        args.config,
        experiment=args.experiment,
        start_fold=args.start_fold,
        end_fold=args.end_fold,
        resume=args.resume,
    )
