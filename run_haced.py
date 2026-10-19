from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch
import yaml
from transformers import AutoTokenizer

from src.haced.cv import iter_grouped_cv_splits, validate_hospital_disjoint_fold
from src.haced.benchmark import (
    CANONICAL_RACE_CATEGORIES,
    HACEDDataset,
    HACEDTrainer,
    build_haced_model,
    resolve_lab_stats,
    load_haced_bundle,
    select_records_view,
    load_rationale_map,
    resolve_rationales_path,
)
from src.haced.multihorizon import (
    compute_pos_weight,
    resolve_horizon_keys,
    resolve_horizon_values,
    save_multihorizon_metrics,
    save_multihorizon_summary,
    save_oof_summary,
)
from src.haced.utils import set_seed, setup_logger
from src.haced.checkpoints import load_haced_checkpoint, load_haced_transfer_checkpoint
from src.haced.clinical_features import dataset_kwargs as m1_dataset_kwargs, feature_names, m1_mode, save_json, file_sha


def deep_merge(base: dict, override: dict) -> dict:
    """Recursive dict merge used to layer an `experiments:` variant over the base.

    A variant then only states what it changes instead of restating the whole
    model/training block. Configs without an `experiments:` section never reach
    this function, so MIMIC-IV and eICU runs are unaffected.
    """
    out = dict(base or {})
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def apply_cv_profile(config: dict, profile_name: str | None) -> str | None:
    """Layer a named CV profile without changing the legacy one-fold default."""

    profiles = config.get("cv_profiles") or {}
    selected = profile_name or config.get("default_cv_profile")
    if not profiles:
        if selected:
            raise ValueError(f"CV profile '{selected}' requested, but config has no cv_profiles block.")
        return None
    if selected is None:
        selected = next(iter(profiles))
    if selected not in profiles:
        raise ValueError(f"CV profile '{selected}' not found. Available: {sorted(profiles)}")
    profile = dict(profiles[selected] or {})
    profile.pop("run_suffix", None)
    config["cv"] = deep_merge(config.get("cv", {}), profile)
    config["_cv_profile"] = str(selected)
    return str(selected)


def align_meta(meta_df, labels, masks, horizon_keys):
    meta = meta_df.copy()
    meta.sort_values("idx", inplace=True)
    meta.reset_index(drop=True, inplace=True)
    idx_array = meta["idx"].to_numpy(dtype=np.int64)
    for h, key in enumerate(horizon_keys):
        label_values = labels[idx_array, h].astype(np.int64)
        mask_values = masks[idx_array, h].astype(np.int64)
        meta[f"label_{key}"] = label_values
        meta[f"mask_{key}"] = mask_values
        meta[f"stroke_label_{key}"] = label_values
        meta[f"stroke_mask_{key}"] = mask_values
    return meta


def select_records(records, indices):
    # Delegates to the bundle's lazy view so picking a fold does not copy
    # 250k parsed records into a new list.
    return select_records_view(records, indices)


def log_param_counts(logger, model):
    n_total = sum(p.numel() for p in model.parameters())
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Params: {n_total:,} total | {n_train:,} trainable")


def main(
    config_path: str,
    experiment: str | None = None,
    start_fold: int = 1,
    end_fold: int | None = None,
    max_samples: int | None = None,
    epochs: int | None = None,
    batch_size: int | None = None,
    cv_strategy: str | None = None,
    cv_profile: str | None = None,
    resume: bool = False,
    resume_path: str | None = None,
    init_checkpoint: str | None = None,
    seed: int | None = None,
):
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    if max_samples is not None:
        config.setdefault("data", {})["max_samples"] = int(max_samples)
    if "experiments" in config:
        blocks = config["experiments"] or {}
        exp_key = experiment or config.get("default_experiment")
        if exp_key is None:
            raise ValueError(
                f"This config defines experiments; pass --experiment. Available: {sorted(blocks)}"
            )
        if exp_key not in blocks:
            raise ValueError(f"Experiment '{exp_key}' not found. Available: {sorted(blocks)}")
        exp_cfg = blocks[exp_key] or {}
        # Layer the variant over the shared base. A variant states only its own
        # deltas, so one dataset and one task need exactly one config file.
        for section in ("data", "cv", "model", "training", "loss", "rationale"):
            if section in exp_cfg:
                config[section] = deep_merge(config.get(section, {}), exp_cfg[section])
        exp_name = str(exp_cfg.get("run_name", exp_key))
        execution = str(exp_cfg.get("execution", "")).strip().lower()
        if execution == "checkpoint_eval":
            raise ValueError(
                f"Experiment '{exp_key}' is checkpoint-only evaluation, not training. "
                "Run it with tools/evaluate_multihorizon_checkpoint.py "
                f"--config {config_path} --experiment {exp_key} --cv-profile five_fold "
                "--all-folds."
            )
        if execution and execution not in {"train_init_checkpoint", "train_from_scratch"}:
            raise ValueError(
                f"Unsupported execution mode '{execution}' for run_haced.py."
            )
        if execution == "train_init_checkpoint" and not config.get("training", {}).get("init_checkpoint"):
            raise ValueError(
                f"Experiment '{exp_key}' requires training.init_checkpoint."
            )
        if execution == "train_from_scratch" and config.get("training", {}).get("init_checkpoint"):
            raise ValueError(
                f"Experiment '{exp_key}' is configured for scratch training but has "
                "training.init_checkpoint set."
            )
    else:
        exp_name = experiment or config.get("run_name", "HACED")
        if "model" not in config or "training" not in config:
            raise ValueError("A HACED config must define top-level model and training sections.")

    selected_cv_profile = apply_cv_profile(config, cv_profile)
    if cv_strategy is not None:
        config.setdefault("cv", {})["strategy"] = str(cv_strategy)
    if selected_cv_profile:
        suffix = str((config.get("cv_profiles", {}).get(selected_cv_profile) or {}).get("run_suffix", ""))
        if suffix and not exp_name.endswith(suffix):
            exp_name = f"{exp_name}{suffix}"

    if seed is not None:
        base_seed = int(config["cv"].get("random_state", 42))
        config["cv"]["random_state"] = int(seed)
        if int(seed) != base_seed:
            exp_name = f"{exp_name}_seed{int(seed)}"

    # --max-samples means a smoke test. Divert it to its own directory so a quick
    # check can never overwrite a completed run's checkpoints or predictions.
    if config.get("data", {}).get("max_samples"):
        exp_name = f"{exp_name}_smoke"
    if epochs is not None:
        config["training"]["epochs"] = int(epochs)
    if batch_size is not None:
        config["training"]["batch_size"] = int(batch_size)
    if resume_path is not None:
        config["training"]["resume_path"] = str(resume_path)
    elif resume:
        config["training"]["resume_path"] = "auto"
    if init_checkpoint is not None:
        config["training"]["init_checkpoint"] = str(init_checkpoint)

    horizon_keys = resolve_horizon_keys(config)
    num_horizons = len(horizon_keys)
    config.setdefault("task", {})["type"] = "multi_horizon"
    config["task"]["num_horizons"] = num_horizons
    config["model"]["num_classes"] = num_horizons
    config["model"]["num_horizons"] = num_horizons

    set_seed(int(config["cv"]["random_state"]))
    output_dir = os.path.join(config["paths"]["root_output_dir"], exp_name)
    log_dir = os.path.join(output_dir, "logs")
    os.makedirs(log_dir, exist_ok=True)
    logger = setup_logger(log_dir, f"haced_{exp_name}")

    if torch.cuda.is_available():
        logger.info(f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}")
        logger.info(f"Visible CUDA devices: {torch.cuda.device_count()}")
        for i in range(torch.cuda.device_count()):
            logger.info(f"GPU {i}: {torch.cuda.get_device_name(i)}")

    bundle = load_haced_bundle(config)
    if m1_mode(config) != "off" and not config["data"].get("max_samples"):
        audit_path = config["data"].get("m1_audit_json")
        if not audit_path or not os.path.isfile(audit_path):
            raise FileNotFoundError("Run python tools/audit_internal_m1.py before full M1 training.")
        with open(audit_path, encoding="utf-8") as handle:
            audit = json.load(handle)
        if audit.get("cohort_sha256") != file_sha(config["data"]["patients_jsonl"]):
            raise ValueError("M1 audit cohort hash changed; rerun audit before training.")
    if bundle.y_masks is None:
        raise ValueError("HACED requires multi-horizon label masks.")
    y = bundle.y_raw.astype(np.float32)
    y_masks = bundle.y_masks.astype(np.float32)
    meta_df = align_meta(bundle.meta_df, y, y_masks, horizon_keys)
    logger.info(
        f"Loaded HACED dataset | samples={len(bundle.records)} | max_visits={bundle.max_visits} | "
        f"horizons={horizon_keys} | observed={y_masks.sum(axis=0).astype(int).tolist()} | "
        f"positives={(y * y_masks).sum(axis=0).astype(int).tolist()}"
    )
    logger.info(
        f"ICD features={len(bundle.icd_codes) + int(bundle.include_icd_other_bucket)} "
        f"(top_k={len(bundle.icd_codes)}, other={bundle.include_icd_other_bucket}, full_vocab={bundle.full_icd_vocab_size}) | "
        f"labs={len(bundle.lab_names)} | lab_value_key={bundle.lab_value_key}"
    )

    rationale_enabled = bool(config.get("rationale", {}).get("enabled", False))
    use_notes = bool(config.get("model", {}).get("use_notes", False))
    note_mode = str(config.get("model", {}).get("note_mode", "patient")).strip().lower()
    note_sources = config.get("data", {}).get("note_sources", ["discharge", "radiology"])
    note_char_per_visit = config.get("data", {}).get("note_char_per_visit", 2000)
    note_text_key = str(config.get("data", {}).get("note_text_key", "notes"))
    if config.get("data", {}).get("notes_language") == "vi_original":
        if note_text_key != "notes_vi" or not use_notes or not config["model"].get("note_encoder_name"):
            raise ValueError(
                "Vietnamese-original experiments require notes_vi, model.use_notes=true, "
                "and an explicit model.note_encoder_name."
            )
    rationale_map = load_rationale_map(resolve_rationales_path(config), enabled=rationale_enabled, logger=logger)
    encoder_name = config["model"].get("note_encoder_name") or config["model"]["clinical_longformer"]
    tokenizer = AutoTokenizer.from_pretrained(encoder_name)
    logger.info(
        f"Note input | text_key={note_text_key} | encoder={encoder_name} | "
        f"trainable_top_layers={config['model'].get('note_encoder_trainable_layers', 0)} | "
        f"max_chunks={config['training'].get('max_note_chunks', 1)} | "
        f"tokens_per_chunk={config['training'].get('max_note_tokens', 384)}"
    )

    n_folds = int(config["cv"].get("n_folds", 1))
    end_fold = n_folds if end_fold is None else int(end_fold)
    split_y = y[:, -1].astype(np.int64)
    stratified_grouped = str(config["cv"].get("strategy", "")).lower() == "stratified_grouped"
    cv_labels = y if stratified_grouped else split_y
    all_test_metrics = []

    for fold in iter_grouped_cv_splits(
        y=cv_labels,
        groups=bundle.groups,
        n_folds=n_folds,
        val_ratio=float(config["cv"].get("val_ratio", 0.1)),
        random_state=int(config["cv"]["random_state"]),
        strategy=str(config["cv"].get("strategy", "fixed_split")),
        split_path=config["cv"].get("split_path"),
        masks=y_masks if stratified_grouped else None,
        fold_manifest_path=(config["cv"].get("fold_manifest_path")
                            if n_folds > 1 and not config["data"].get("max_samples") else None),
    ):
        if fold.fold_id < int(start_fold) or fold.fold_id > end_fold:
            logger.info(f"Skipping fold {fold.fold_id}/{n_folds}")
            continue
        if config["cv"].get("fold_seed_offset") is not None:
            # Identical per-fold seeds across M2 ablations; independent of
            # which earlier folds ran in this process. Does not change splits.
            set_seed(int(config["cv"]["random_state"]) + int(config["cv"]["fold_seed_offset"]) + fold.fold_id)
        logger.info(f"\n=== FOLD {fold.fold_id}/{n_folds} ===")
        logger.info(f"Split sizes | train={len(fold.train_idx)} | val={len(fold.val_idx)} | test={len(fold.test_idx)}")
        if config["cv"].get("require_hospital_disjoint", False):
            validate_hospital_disjoint_fold(meta_df, fold)
            logger.info("Verified patient/hospital-disjoint train, validation and test partitions.")
        logger.info(
            f"Test observed={y_masks[fold.test_idx].sum(axis=0).astype(int).tolist()} | "
            f"positive={(y[fold.test_idx] * y_masks[fold.test_idx]).sum(axis=0).astype(int).tolist()}"
        )
        logger.info(f"Train pos_weight={compute_pos_weight(y[fold.train_idx], y_masks[fold.train_idx]).round(4).tolist()}")

        train_records = select_records(bundle.records, fold.train_idx)
        val_records = select_records(bundle.records, fold.val_idx)
        test_records = select_records(bundle.records, fold.test_idx)
        normalize_labs = bundle.lab_value_key != "z_value"
        lab_mean, lab_std, lab_counts = resolve_lab_stats(
            config,
            train_records,
            bundle.lab_names,
            value_key=bundle.lab_value_key,
        )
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
            note_text_key=note_text_key,
            note_mode=note_mode,
            horizon_days=resolve_horizon_values(config),
            time_unit=str(config.get("data", {}).get("time_unit", "days")),
            visit_time_key=str(config.get("data", {}).get("visit_time_key", "admit_time")),
            icd_source_prefix_size=config.get("data", {}).get("icd_source_prefix_size"),
            activate_other_for_residual_icd=bool(
                config.get("data", {}).get("activate_other_for_residual_icd", False)
            ),
            **m1_dataset_kwargs(config, train_records),
        )
        train_ds = HACEDDataset(
            records=train_records,
            labels=y[fold.train_idx],
            label_masks=y_masks[fold.train_idx],
            meta_idx=fold.train_idx,
            hard_negative_candidates=(
                meta_df["tag_hard_negative_candidate"].to_numpy(dtype=bool)[fold.train_idx]
                if "tag_hard_negative_candidate" in meta_df else None
            ),
            **common_ds,
        )
        val_ds = HACEDDataset(
            records=val_records,
            labels=y[fold.val_idx],
            label_masks=y_masks[fold.val_idx],
            meta_idx=fold.val_idx,
            **common_ds,
        )
        test_ds = HACEDDataset(
            records=test_records,
            labels=y[fold.test_idx],
            label_masks=y_masks[fold.test_idx],
            meta_idx=fold.test_idx,
            **common_ds,
        )

        if m1_mode(config) != "off":
            train_ds.m1_provenance = {
                "version": "haced_m1_v1", "mode": m1_mode(config),
                "feature_names": feature_names(m1_mode(config), bundle.lab_names),
                "vital_stats": common_ds["m1_stats"],
                "lab_names": bundle.lab_names, "lab_mean": lab_mean.tolist(), "lab_std": lab_std.tolist(),
                "icd_codes": bundle.icd_codes, "include_icd_other_bucket": bundle.include_icd_other_bucket,
                "cohort_sha256": file_sha(config["data"]["patients_jsonl"]),
                "train_idx": fold.train_idx.tolist(), "val_idx": fold.val_idx.tolist(),
                "test_idx": fold.test_idx.tolist(), "config": config,
            }
            save_json(os.path.join(output_dir, "results", f"m1_contract_fold_{fold.fold_id}.json"),
                      train_ds.m1_provenance)
            logger.info(f"M1 mode={m1_mode(config)} | feature_dim={len(train_ds.m1_feature_names)} | "
                        f"train vital counts={common_ds['m1_stats']['counts']}")

        model = build_haced_model(
            config=config,
            num_icd_codes=len(bundle.icd_codes) + int(bundle.include_icd_other_bucket),
            num_lab_items=len(bundle.lab_names),
            demo_input_dim=1 + 2 + len(CANONICAL_RACE_CATEGORIES),
            output_dim=num_horizons,
        )
        init_path = config.get("training", {}).get("init_checkpoint")
        if init_path:
            init_path = os.path.abspath(os.path.expanduser(str(init_path)))
            if not os.path.exists(init_path):
                raise FileNotFoundError(f"Initial HACED checkpoint not found: {init_path}")
            checkpoint = torch.load(init_path, map_location="cpu", weights_only=False)
            transfer_cfg = dict(config.get("training", {}).get("transfer_adapter", {}) or {})
            if transfer_cfg.get("enabled"):
                source_stats_path = os.path.abspath(
                    os.path.expanduser(str(transfer_cfg.get("source_lab_stats_json", "")))
                )
                if not os.path.exists(source_stats_path):
                    raise FileNotFoundError(
                        f"Transfer source lab-stat artifact not found: {source_stats_path}"
                    )
                with open(source_stats_path, encoding="utf-8") as handle:
                    source_stats = json.load(handle)
                expected_lab_names = [str(name) for name in bundle.lab_names]
                if [str(name) for name in source_stats.get("lab_names", [])] != expected_lab_names:
                    raise ValueError(
                        "Transfer source lab names do not match the configured target lab order."
                    )
                compatibility = load_haced_transfer_checkpoint(
                    model,
                    checkpoint,
                    source_num_icd_codes=int(transfer_cfg.get("source_num_icd_codes", 257)),
                    target_num_icd_codes=len(bundle.icd_codes) + int(bundle.include_icd_other_bucket),
                    num_lab_items=len(bundle.lab_names),
                    demo_input_dim=1 + 2 + len(CANONICAL_RACE_CATEGORIES),
                    source_lab_mean=np.asarray(source_stats["mean"], dtype=np.float32),
                    source_lab_std=np.asarray(source_stats["std"], dtype=np.float32),
                    target_lab_mean=lab_mean,
                    target_lab_std=lab_std,
                    strict=True,
                    allow_horizon_prefix=bool(
                        config.get("checkpoint_adapter", {}).get("allow_horizon_prefix", False)
                    ),
                )
            else:
                compatibility = load_haced_checkpoint(model, checkpoint, strict=True)
            logger.info(
                f"Initialized HACED weights from {init_path} | "
                f"renamed={len(compatibility['renamed'])} "
                f"ignored={len(compatibility['ignored'])} "
                f"adapted={len(compatibility.get('adapted', []))}"
            )
        log_param_counts(logger, model)
        trainer = HACEDTrainer(
            model=model,
            train_ds=train_ds,
            val_ds=val_ds,
            config=config,
            logger=logger,
            fold_id=fold.fold_id,
            output_dir=output_dir,
            tokenizer=tokenizer,
            horizon_keys=horizon_keys,
            model_name="haced",
        )
        trainer.train()
        test_loader = trainer._get_loader(test_ds, shuffle=False)
        test_metrics, _ = trainer.evaluate(test_loader)
        save_multihorizon_metrics(test_metrics, os.path.join(output_dir, "results"), prefix="test", fold_id=fold.fold_id)
        trainer.save_predictions(test_loader, meta_df)
        all_test_metrics.append(test_metrics)

    summary = save_multihorizon_summary(all_test_metrics, output_dir)
    if summary:
        logger.info("Final HACED multi-horizon summary saved.")
    if n_folds > 1 and len(all_test_metrics) == n_folds:
        oof_metrics = save_oof_summary(
            os.path.join(output_dir, "predictions"),
            output_dir,
            horizon_keys,
            n_folds,
        )
        logger.info(
            f"OOF summary saved | samples={oof_metrics['macro']['samples']} "
            f"macro_AUPRC={oof_metrics['macro']['macro_AUPRC']:.4f}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train HACED for multi-horizon clinical risk prediction.")
    parser.add_argument("--config", type=str, default="configs/haced_stroke.yaml")
    parser.add_argument("--experiment", type=str, default=None)
    parser.add_argument("--start-fold", type=int, default=1)
    parser.add_argument("--end-fold", type=int, default=None)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--cv-strategy", type=str, default=None)
    parser.add_argument(
        "--cv-profile",
        type=str,
        default=None,
        help="Named cv_profiles entry in the config, e.g. one_fold or five_fold.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Override cv.random_state. A non-default seed appends _seed<N> to the run name "
             "so replicates land in their own results directory.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from models/haced_fold_<fold>_last.pth if present, otherwise best.pth.",
    )
    parser.add_argument(
        "--resume-path",
        type=str,
        default=None,
        help="Explicit checkpoint path to resume from. Overrides --resume auto-detection.",
    )
    parser.add_argument(
        "--init-checkpoint",
        type=str,
        default=None,
        help=(
            "Load model weights before training without restoring optimizer, scheduler, "
            "epoch, or early-stopping state. Use this for HACED fine-tuning; use --resume-path "
            "only to continue an interrupted internal run."
        ),
    )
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
        cv_profile=args.cv_profile,
        resume=args.resume,
        resume_path=args.resume_path,
        init_checkpoint=args.init_checkpoint,
        seed=args.seed,
    )
