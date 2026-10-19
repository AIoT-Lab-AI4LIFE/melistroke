#!/usr/bin/env python
from __future__ import annotations

import argparse
import copy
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

"""Checkpoint-only evaluation for the repository's multi-horizon models.

The sequence benchmark imports are optional because the HACED repository can be
used without the older ``src.sequence`` tree.  HACED evaluation must therefore
not import that tree eagerly at module import time.
"""

SEQUENCE_SUPPORT_ERROR: ImportError | None = None
try:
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
except ImportError as exc:  # HACED does not depend on the legacy sequence tree.
    SEQUENCE_SUPPORT_ERROR = exc

from src.haced.benchmark import (  # noqa: E402
    CANONICAL_RACE_CATEGORIES as HACED_CANONICAL_RACE_CATEGORIES,
    HACEDDataset,
    HACEDTrainer,
    build_haced_model,
    compute_lab_stats as compute_haced_lab_stats,
    resolve_lab_stats as resolve_haced_lab_stats,
    load_haced_bundle,
    load_rationale_map as load_haced_rationale_map,
    resolve_rationales_path as resolve_haced_rationales_path,
    select_records_view,
)
from src.haced.cv import iter_grouped_cv_splits as iter_haced_cv_splits  # noqa: E402
from src.haced.clinical_features import (  # noqa: E402
    dataset_kwargs as m1_dataset_kwargs, feature_names as m1_feature_names, m1_mode, file_sha,
)
from src.haced.multihorizon import (  # noqa: E402
    compute_pos_weight as compute_haced_pos_weight,
    resolve_horizon_keys as resolve_haced_horizon_keys,
    resolve_horizon_values as resolve_haced_horizon_values,
    save_multihorizon_metrics as save_haced_multihorizon_metrics,
    save_multihorizon_summary as save_haced_multihorizon_summary,
    save_oof_summary as save_haced_oof_summary,
)
from src.haced.utils import set_seed, setup_logger  # noqa: E402
from src.haced.checkpoints import load_haced_checkpoint  # noqa: E402
from src.baselines import (  # noqa: E402
    FITTED_VIEW_BASELINES,
    build_baseline_model,
    fit_view_encoder,
)
from src.baselines.graph_builder import build_adjacency_matrix_from_sequences  # noqa: E402
from src.baselines.wrappers import dense_visit_features  # noqa: E402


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


def _deep_merge(base: dict, override: dict) -> dict:
    """Merge a baseline/experiment override without mutating the YAML object."""
    out = copy.deepcopy(base or {})
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _load_config(
    config_path: str,
    experiment: str | None,
    baseline: str | None,
    batch_size: int | None,
    cv_profile: str | None = None,
) -> tuple[dict, str]:
    with open(config_path, "r") as f:
        raw = yaml.safe_load(f)

    if "baselines" in raw:
        # This is the format consumed by run_baselines.py.  In particular, the
        # current eICU configs do not have top-level model/training sections;
        # they are defaults + baselines.<name>.
        baseline_name = baseline or experiment
        if not baseline_name:
            raise ValueError(
                "This is a baseline config. Provide --baseline (for example, --baseline carer)."
            )
        if baseline_name not in raw.get("baselines", {}):
            raise ValueError(
                f"Baseline '{baseline_name}' not found. "
                f"Available: {sorted(raw.get('baselines', {}))}"
            )
        config = {
            key: copy.deepcopy(value)
            for key, value in raw.items()
            if key not in {"baselines", "defaults"}
        }
        config = _deep_merge(config, raw.get("defaults", {}))
        config = _deep_merge(config, raw["baselines"][baseline_name])
        exp_name = str(config.pop("run_name", f"BL_{baseline_name}"))
        # Used only for resolving the default checkpoint filename.  It is kept
        # out of the YAML-facing sections and is harmless to downstream code.
        config["_baseline_name"] = str(baseline_name)
    elif "experiments" in raw:
        config = raw
        exp_name = experiment or config.get("run_experiment")
        if not exp_name:
            raise ValueError("run_experiment is not set in config and --experiment was not provided.")
        if exp_name not in config.get("experiments", {}):
            raise ValueError(f"Experiment '{exp_name}' not found in config.")

        exp_cfg = config["experiments"][exp_name]
        # Match run_haced's experiment resolution. In particular, the
        # zero-shot and fine-tune blocks intentionally select the
        # MIMIC-aligned code view while scratch uses the local-code view.
        for section in ("data", "cv", "model", "training", "loss", "rationale"):
            if section in exp_cfg:
                config[section] = _deep_merge(config.get(section, {}), exp_cfg[section])
        exp_name = str(exp_cfg.get("run_name", exp_name))
        # A checkpoint path is experiment metadata rather than a model/data
        # section. Keep it available as the default for checkpoint-only
        # evaluation, while still allowing --checkpoint to override it.
        if exp_cfg.get("checkpoint_path"):
            config["_checkpoint_path"] = str(exp_cfg["checkpoint_path"])
    else:
        # HACED disease/eICU configs define model and training at the top level
        # and use run_name (normally ``HACED``), not an experiments block.
        config = raw
        exp_name = experiment or config.get("run_name") or config.get("run_experiment")
        if not exp_name:
            raise ValueError("run_name is not set in config and --experiment was not provided.")
        if "model" not in config or "training" not in config:
            raise ValueError("A top-level config must define 'model' and 'training' sections.")

    profiles = config.get("cv_profiles") or {}
    selected_profile = cv_profile or config.get("default_cv_profile")
    if profiles:
        if selected_profile is None:
            selected_profile = next(iter(profiles))
        if selected_profile not in profiles:
            raise ValueError(
                f"CV profile '{selected_profile}' not found. Available: {sorted(profiles)}"
            )
        profile = dict(profiles[selected_profile] or {})
        profile.pop("run_suffix", None)
        config["cv"] = _deep_merge(config.get("cv", {}), profile)
        config["_cv_profile"] = str(selected_profile)
        suffix = str((profiles[selected_profile] or {}).get("run_suffix", ""))
        if suffix and not exp_name.endswith(suffix):
            exp_name = f"{exp_name}{suffix}"
    elif selected_profile:
        raise ValueError(f"CV profile '{selected_profile}' requested, but config has no cv_profiles block.")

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


def _require_sequence_support() -> None:
    if SEQUENCE_SUPPORT_ERROR is not None:
        raise RuntimeError(
            "The sequence/CARER evaluator is unavailable in this checkout. "
            "HACED evaluation is supported independently."
        ) from SEQUENCE_SUPPORT_ERROR


def _is_haced_config(config: dict) -> bool:
    model_type = str(config.get("model", {}).get("type", "")).strip().lower()
    return model_type == "haced"




def _is_carer_config(config: dict) -> bool:
    data_format = str(config.get("data", {}).get("format", "")).strip().lower()
    model_type = str(config.get("model", {}).get("type", "")).strip().lower()
    return (
        not _is_haced_config(config)
        and (
            data_format == "carer_jsonl_benchmark"
            or model_type in CARER_MODEL_TYPES
            or model_type.endswith("_carer")
        )
    )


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


def _training_dense(dataset):
    """Materialize the train-fold view used to fit baseline-specific encoders."""
    seqs, lengths, statics, times = [], [], [], []
    for i in range(len(dataset)):
        sample = dataset[i]
        seqs.append(
            dense_visit_features(
                {
                    key: value.unsqueeze(0)
                    for key, value in sample.items()
                    if key in ("icd_seq", "lab_seq", "lab_mask")
                }
            )[0].numpy()
        )
        lengths.append(int(sample["visit_mask"].sum().item()))
        statics.append(sample["demo"].numpy())
        times.append(sample["time_intervals"].squeeze(-1).numpy())
    return (
        np.stack(seqs),
        np.asarray(lengths, dtype=np.int64),
        np.stack(statics),
        np.stack(times),
    )


def align_haced_meta(meta_df, labels: np.ndarray, masks: np.ndarray, horizon_keys: list[str]):
    """Add the prediction columns expected by HACED's prediction CSV schema."""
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


def evaluate_current_baseline_fold(
    *,
    config: dict,
    exp_name: str,
    fold_id: int,
    checkpoint_path: Path | None,
    output_dir: Path,
    logger,
    save_val_from_checkpoint: bool,
) -> dict:
    """Evaluate a checkpoint produced by the current ``run_baselines.py``.

    The repository used to have a separate ``src.sequence`` CARER pipeline.
    Current baselines are deliberately run through the HACED harness instead,
    so evaluation must rebuild the same HACEDDataset and baseline wrapper before
    loading the checkpoint.  No call to ``trainer.train()`` is made here.
    """
    horizon_keys = resolve_haced_horizon_keys(config)
    num_horizons = len(horizon_keys)
    config.setdefault("task", {})["type"] = "multi_horizon"
    config["task"]["num_horizons"] = num_horizons
    config["model"]["num_classes"] = num_horizons
    config["model"]["num_horizons"] = num_horizons

    bundle = load_haced_bundle(config)
    if bundle.y_masks is None:
        raise ValueError("Baseline multi-horizon evaluation requires label masks.")

    y = bundle.y_raw.astype(np.float32)
    y_masks = bundle.y_masks.astype(np.float32)
    meta_df = align_haced_meta(bundle.meta_df, y, y_masks, horizon_keys)
    logger.info(
        f"Loaded baseline benchmark | samples={len(bundle.records)} | max_visits={bundle.max_visits} | "
        f"horizons={horizon_keys} | observed={y_masks.sum(axis=0).astype(int).tolist()} | "
        f"positives={(y * y_masks).sum(axis=0).astype(int).tolist()}"
    )
    logger.info(
        f"ICD features={len(bundle.icd_codes) + int(bundle.include_icd_other_bucket)} "
        f"(top_k={len(bundle.icd_codes)}, other={bundle.include_icd_other_bucket}, "
        f"full_vocab={bundle.full_icd_vocab_size}) | labs={len(bundle.lab_names)} | "
        f"lab_value_key={bundle.lab_value_key}"
    )

    fold, n_folds = _find_haced_fold(config, y, bundle.groups, fold_id, masks=y_masks)
    logger.info(f"Evaluating baseline fold {fold.fold_id}/{n_folds}")
    logger.info(
        f"Split sizes | train={len(fold.train_idx)} | val={len(fold.val_idx)} | "
        f"test={len(fold.test_idx)}"
    )
    logger.info(
        f"Test observed={y_masks[fold.test_idx].sum(axis=0).astype(int).tolist()} | "
        f"positive={(y[fold.test_idx] * y_masks[fold.test_idx]).sum(axis=0).astype(int).tolist()}"
    )
    logger.info(
        f"Train pos_weight={compute_haced_pos_weight(y[fold.train_idx], y_masks[fold.train_idx]).round(4).tolist()}"
    )

    # These settings intentionally mirror run_baselines.py.  In particular,
    # current baseline training uses the HACEDDataset default time_unit because
    # that runner does not pass data.time_unit into HACEDDataset.  Changing it
    # here would evaluate the old checkpoint on different temporal features.
    use_notes = bool(config["model"].get("use_notes", False))
    train_records = select_records_view(bundle.records, fold.train_idx)
    val_records = select_records_view(bundle.records, fold.val_idx)
    test_records = select_records_view(bundle.records, fold.test_idx)
    normalize_labs = bundle.lab_value_key != "z_value"
    lab_mean, lab_std, lab_counts = compute_haced_lab_stats(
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
        rationale_map={},
        max_visits=bundle.max_visits,
        use_rationale=False,
        lab_mean=lab_mean,
        lab_std=lab_std,
        lab_value_key=bundle.lab_value_key,
        normalize_labs=normalize_labs,
        use_notes=use_notes,
        note_sources=config["data"].get("note_sources", ["summary", "exam"]),
        note_char_per_visit=config["data"].get("note_char_per_visit", 700),
        note_mode=str(config["model"].get("note_mode", "visit")),
        horizon_days=resolve_haced_horizon_values(config),
        visit_time_key=str(config.get("data", {}).get("visit_time_key", "admit_time")),
    )
    train_ds = HACEDDataset(
        records=train_records,
        labels=y[fold.train_idx],
        label_masks=y_masks[fold.train_idx],
        meta_idx=fold.train_idx,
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

    # GT-BEHRT, KEDGN and ETHOS derive their input vocabulary/view from the
    # training fold. Refit that state exactly as run_baselines.py does before
    # constructing the model; otherwise GT-BEHRT cannot reproduce the checkpoint
    # (and its token ids would not match the learned embedding rows).
    baseline_name = str(config.get("_baseline_name", config["model"].get("type", "carer"))).lower()
    model_cfg = config["model"]
    view_encoder = None
    if baseline_name in FITTED_VIEW_BASELINES:
        dense, dense_lengths, dense_static, dense_times = _training_dense(train_ds)
        view_encoder, extra_cfg = fit_view_encoder(
            baseline=baseline_name,
            model_cfg=model_cfg,
            data_cfg=config["data"],
            train_dense=dense,
            train_lengths=dense_lengths,
            icd_codes=bundle.icd_codes,
            include_icd_other_bucket=bundle.include_icd_other_bucket,
            lab_names=bundle.lab_names,
            train_static=dense_static,
            train_times=dense_times,
            logger=logger,
        )
        model_cfg = {**model_cfg, **extra_cfg}

    tokenizer = AutoTokenizer.from_pretrained(config["model"]["clinical_longformer"])
    model = build_baseline_model(
        model_cfg=model_cfg,
        data_cfg=config["data"],
        num_icd_features=len(bundle.icd_codes) + int(bundle.include_icd_other_bucket),
        num_lab_items=len(bundle.lab_names),
        demo_input_dim=1 + 2 + len(HACED_CANONICAL_RACE_CATEGORIES),
        num_horizons=num_horizons,
    )
    if baseline_name == "ode_gat":
        dense, dense_lengths, _, _ = _training_dense(train_ds)
        adjacency = build_adjacency_matrix_from_sequences(
            dense,
            dense_lengths,
            threshold=float(config["model"].get("adj_threshold", 0.3)),
        )
        model.set_adj_matrix(adjacency)
    if view_encoder is not None:
        model.set_view_encoder(view_encoder)

    trainer = HACEDTrainer(
        model=model,
        train_ds=train_ds,
        val_ds=val_ds,
        config=config,
        logger=logger,
        fold_id=fold.fold_id,
        output_dir=str(output_dir),
        tokenizer=tokenizer,
        horizon_keys=horizon_keys,
        model_name=baseline_name,
    )

    if checkpoint_path is None:
        checkpoint_path = _default_checkpoint_path(output_dir, baseline_name, fold.fold_id)
    checkpoint_path = checkpoint_path.resolve()
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    checkpoint = _torch_load(checkpoint_path, map_location=trainer.device)
    trainer.model.load_state_dict(_state_dict_from_checkpoint(checkpoint), strict=True)
    logger.info(f"Loaded baseline checkpoint: {checkpoint_path}")
    if isinstance(checkpoint, dict) and "epoch" in checkpoint:
        logger.info(f"Checkpoint best epoch: {checkpoint['epoch']}")

    res_dir = output_dir / "results"
    if save_val_from_checkpoint:
        val_metrics = _checkpoint_metrics(checkpoint)
        if val_metrics:
            save_haced_multihorizon_metrics(val_metrics, str(res_dir), prefix="val", fold_id=fold.fold_id)
            logger.info("Saved validation metrics from checkpoint.")

    # Checkpoint-only path: evaluate test and write predictions; never resume or
    # enter the training loop.
    test_loader = trainer._get_loader(test_ds, shuffle=False)
    test_metrics, test_loss = trainer.evaluate(test_loader)
    save_haced_multihorizon_metrics(test_metrics, str(res_dir), prefix="test", fold_id=fold.fold_id)
    trainer.save_predictions(test_loader, meta_df)
    logger.info(
        f"Test loss={test_loss:.4f} | macro_AUPRC={test_metrics['macro']['macro_AUPRC']:.4f} | "
        f"macro_AUC={test_metrics['macro']['macro_AUC']:.4f}"
    )
    logger.info(f"Saved test metrics under: {res_dir}")
    logger.info(f"Saved test predictions under: {output_dir / 'predictions'}")
    return test_metrics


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
    _require_sequence_support()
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
        horizon_days=resolve_haced_horizon_values(config),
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


def _find_haced_fold(
    config: dict,
    y: np.ndarray,
    groups: np.ndarray,
    fold_id: int,
    masks: np.ndarray | None = None,
):
    strategy = str(config["cv"].get("strategy", "fixed_split")).lower()
    split_y = y if strategy == "stratified_grouped" else (y[:, -1].astype(np.int64) if y.ndim > 1 else y.astype(np.int64))
    n_folds = int(config["cv"].get("n_folds", 1))
    for fold in iter_haced_cv_splits(
        y=split_y,
        groups=groups,
        n_folds=n_folds,
        val_ratio=float(config["cv"].get("val_ratio", 0.1)),
        random_state=int(config["cv"]["random_state"]),
        strategy=str(config["cv"].get("strategy", "fixed_split")),
        split_path=config["cv"].get("split_path"),
        masks=masks if strategy == "stratified_grouped" else None,
        fold_manifest_path=(config["cv"].get("fold_manifest_path")
                            if n_folds > 1 and not config.get("data", {}).get("max_samples") else None),
    ):
        if fold.fold_id == int(fold_id):
            return fold, n_folds
    raise ValueError(f"Fold {fold_id} was not produced by the configured HACED CV splitter.")


def _m1_checkpoint_dataset_kwargs(config, fold, bundle, checkpoint_path, output_dir, lab_mean, lab_std):
    if m1_mode(config) == "off":
        return {}
    path = checkpoint_path or _default_checkpoint_path(output_dir, "haced", fold.fold_id)
    saved = _torch_load(Path(path), map_location="cpu").get("m1_contract")
    if not saved or saved.get("mode") != m1_mode(config):
        raise ValueError("M1 evaluation requires an M1 checkpoint with matching input contract.")
    if saved.get("cohort_sha256") != file_sha(config["data"]["patients_jsonl"]):
        raise ValueError("M1 evaluation cohort changed.")
    if saved.get("feature_names") != m1_feature_names(m1_mode(config), bundle.lab_names):
        raise ValueError("M1 evaluation feature order changed.")
    if saved.get("icd_codes") != bundle.icd_codes or saved.get("include_icd_other_bucket") != bundle.include_icd_other_bucket:
        raise ValueError("M1 evaluation ICD vocabulary/order changed.")
    for part in ("train", "val", "test"):
        if saved[f"{part}_idx"] != getattr(fold, f"{part}_idx").tolist():
            raise ValueError("M1 evaluation fold membership changed.")
    if not np.allclose(saved["lab_mean"], lab_mean) or not np.allclose(saved["lab_std"], lab_std):
        raise ValueError("M1 evaluation lab statistics changed.")
    for key in ("note_text_key", "note_sources", "time_unit", "visit_time_key", "max_visits"):
        if saved["config"]["data"].get(key) != config["data"].get(key):
            raise ValueError(f"M1 evaluation input contract changed: {key}")
    for key in ("note_encoder_name", "note_word_segmenter"):
        if saved["config"]["model"].get(key) != config["model"].get(key):
            raise ValueError(f"M1 evaluation text encoder contract changed: {key}")
    for key in ("max_note_tokens", "max_note_chunks"):
        if saved["config"]["training"].get(key) != config["training"].get(key):
            raise ValueError(f"M1 evaluation tokenization changed: {key}")
    if config.get("training", {}).get("m2r_enabled"):
        if saved["config"]["model"] != config["model"] or saved["config"]["task"] != config["task"]:
            raise ValueError("M2R evaluation architecture/time contract changed.")
    return m1_dataset_kwargs(config, [], stats=saved["vital_stats"])


def evaluate_haced_fold(
    *,
    config: dict,
    exp_name: str,
    fold_id: int,
    checkpoint_path: Path | None,
    output_dir: Path,
    logger,
    save_val_from_checkpoint: bool,
    prediction_partition: str = "test",
    prediction_output_dir: Path | None = None,
) -> dict:
    """Evaluate a trained HACED checkpoint, or export validation predictions."""
    prediction_partition = str(prediction_partition).strip().lower()
    if prediction_partition not in {"test", "val"}:
        raise ValueError("prediction_partition must be 'test' or 'val'.")
    horizon_keys = resolve_haced_horizon_keys(config)
    num_horizons = len(horizon_keys)
    config.setdefault("task", {})["type"] = "multi_horizon"
    config["task"]["num_horizons"] = num_horizons
    config["model"]["num_classes"] = num_horizons
    config["model"]["num_horizons"] = num_horizons

    bundle = load_haced_bundle(config)
    if bundle.y_masks is None:
        raise ValueError("HACED multi-horizon evaluation requires label masks.")

    y = bundle.y_raw.astype(np.float32)
    y_masks = bundle.y_masks.astype(np.float32)
    meta_df = align_haced_meta(bundle.meta_df, y, y_masks, horizon_keys)
    logger.info(
        f"Loaded HACED dataset | samples={len(bundle.records)} | max_visits={bundle.max_visits} | "
        f"horizons={horizon_keys} | observed={y_masks.sum(axis=0).astype(int).tolist()} | "
        f"positives={(y * y_masks).sum(axis=0).astype(int).tolist()}"
    )
    logger.info(
        f"ICD features={len(bundle.icd_codes) + int(bundle.include_icd_other_bucket)} "
        f"(top_k={len(bundle.icd_codes)}, other={bundle.include_icd_other_bucket}, "
        f"full_vocab={bundle.full_icd_vocab_size}) | labs={len(bundle.lab_names)} | "
        f"lab_value_key={bundle.lab_value_key}"
    )

    fold, n_folds = _find_haced_fold(config, y, bundle.groups, fold_id, masks=y_masks)
    logger.info(f"Evaluating HACED fold {fold.fold_id}/{n_folds}")
    logger.info(
        f"Split sizes | train={len(fold.train_idx)} | val={len(fold.val_idx)} | "
        f"test={len(fold.test_idx)}"
    )
    selected_idx = fold.val_idx if prediction_partition == "val" else fold.test_idx
    split_label = "Validation" if prediction_partition == "val" else "Test"
    logger.info(
        f"{split_label} observed={y_masks[selected_idx].sum(axis=0).astype(int).tolist()} | "
        f"positive={(y[selected_idx] * y_masks[selected_idx]).sum(axis=0).astype(int).tolist()}"
    )
    pos_weight = compute_haced_pos_weight(y[fold.train_idx], y_masks[fold.train_idx])
    logger.info(f"Train pos_weight={pos_weight.round(4).tolist()}")

    rationale_enabled = bool(config.get("rationale", {}).get("enabled", False))
    use_notes = bool(config.get("model", {}).get("use_notes", False))
    note_mode = str(config.get("model", {}).get("note_mode", "patient")).strip().lower()
    note_sources = config.get("data", {}).get("note_sources", ["discharge", "radiology"])
    note_char_per_visit = config.get("data", {}).get("note_char_per_visit", 2000)
    rationale_map = load_haced_rationale_map(
        resolve_haced_rationales_path(config),
        enabled=rationale_enabled,
        logger=logger,
    )
    tokenizer = AutoTokenizer.from_pretrained(
        config["model"].get("note_encoder_name") or config["model"]["clinical_longformer"]
    )

    train_records = select_records(bundle.records, fold.train_idx)
    val_records = select_records(bundle.records, fold.val_idx)
    test_records = select_records(bundle.records, fold.test_idx)
    normalize_labs = bundle.lab_value_key != "z_value"
    lab_mean, lab_std, lab_counts = resolve_haced_lab_stats(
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
        note_mode=note_mode,
        horizon_days=resolve_haced_horizon_values(config),
        time_unit=str(config.get("data", {}).get("time_unit", "days")),
        visit_time_key=str(config.get("data", {}).get("visit_time_key", "admit_time")),
        icd_source_prefix_size=config.get("data", {}).get("icd_source_prefix_size"),
        activate_other_for_residual_icd=bool(
            config.get("data", {}).get("activate_other_for_residual_icd", False)
        ),
        note_text_key=str(config.get("data", {}).get("note_text_key", "notes")),
        **_m1_checkpoint_dataset_kwargs(config, fold, bundle, checkpoint_path, output_dir, lab_mean, lab_std),
    )
    train_ds = HACEDDataset(
        records=train_records,
        labels=y[fold.train_idx],
        label_masks=y_masks[fold.train_idx],
        meta_idx=fold.train_idx,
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

    model = build_haced_model(
        config=config,
        num_icd_codes=len(bundle.icd_codes) + int(bundle.include_icd_other_bucket),
        num_lab_items=len(bundle.lab_names),
        demo_input_dim=1 + 2 + len(HACED_CANONICAL_RACE_CATEGORIES),
        output_dim=num_horizons,
    )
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

    if checkpoint_path is None:
        checkpoint_path = _default_checkpoint_path(output_dir, "haced", fold.fold_id)
    checkpoint_path = checkpoint_path.resolve()
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    checkpoint = _torch_load(checkpoint_path, map_location=trainer.device)
    if config.get("model", {}).get("prediction_head") == "event_time":
        if checkpoint.get("event_time_contract") != trainer.event_time_contract:
            raise ValueError("M2R evaluation TRAIN event-time contract changed.")
    compatibility = load_haced_checkpoint(
        trainer.model,
        checkpoint,
        strict=True,
        allow_horizon_prefix=bool(
            config.get("checkpoint_adapter", {}).get("allow_horizon_prefix", False)
        ),
    )
    logger.info(
        f"Loaded HACED checkpoint: {checkpoint_path} | "
        f"renamed={len(compatibility['renamed'])} "
        f"ignored={len(compatibility['ignored'])} "
        f"adapted={len(compatibility.get('adapted', []))}"
    )
    if isinstance(checkpoint, dict) and "epoch" in checkpoint:
        logger.info(f"Checkpoint best epoch: {checkpoint['epoch']}")

    res_dir = output_dir / "results"
    if save_val_from_checkpoint and prediction_partition == "test":
        val_metrics = _checkpoint_metrics(checkpoint)
        if val_metrics:
            save_haced_multihorizon_metrics(
                val_metrics,
                str(res_dir),
                prefix="val",
                fold_id=fold.fold_id,
            )
            logger.info("Saved validation metrics from checkpoint.")

    if prediction_output_dir is not None:
        prediction_output_dir.mkdir(parents=True, exist_ok=True)
        trainer.pred_dir = str(prediction_output_dir)
    # Validation inference is used only to select thresholds/calibration. Keep those
    # predictions separate from the untouched outer-test predictions.
    if prediction_partition == "val":
        val_loader = trainer._get_loader(val_ds, shuffle=False)
        trainer.save_predictions(val_loader, meta_df)
        logger.info(
            f"Saved validation predictions under: {trainer.pred_dir} "
            f"(fold {fold.fold_id})"
        )
        return {}

    # Deliberately call evaluate() directly; this path never calls trainer.train().
    test_loader = trainer._get_loader(test_ds, shuffle=False)
    test_metrics, test_loss = trainer.evaluate(test_loader)
    save_haced_multihorizon_metrics(
        test_metrics,
        str(res_dir),
        prefix="test",
        fold_id=fold.fold_id,
    )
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
    _require_sequence_support()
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
        description="Evaluate a saved multi-horizon checkpoint after an interrupted run."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/sequence_ami_v2_1_existing_methods_config.yaml",
        help="Path to the multi-horizon config used for training.",
    )
    parser.add_argument(
        "--experiment",
        type=str,
        default=None,
        help="Experiment name. Also accepted as the baseline name for legacy baseline configs.",
    )
    parser.add_argument(
        "--cv-profile",
        type=str,
        default=None,
        help="Named cv_profiles entry in the config, e.g. one_fold or five_fold.",
    )
    parser.add_argument(
        "--all-folds",
        action="store_true",
        help="Evaluate every configured outer fold and write fold plus pooled OOF metrics.",
    )
    parser.add_argument(
        "--prediction-partition",
        choices=("test", "val"),
        default="test",
        help=(
            "HACED only: evaluate test as usual, or export validation predictions "
            "for leakage-safe threshold selection."
        ),
    )
    parser.add_argument(
        "--prediction-output-dir",
        type=str,
        default=None,
        help=(
            "Optional separate destination for prediction CSVs. Use this with "
            "--prediction-partition val to preserve existing test predictions."
        ),
    )
    parser.add_argument(
        "--baseline",
        type=str,
        default=None,
        help="Baseline block for run_baselines.py configs, e.g. carer.",
    )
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
        "--num-workers",
        type=int,
        default=None,
        help="Override DataLoader workers for evaluation. Use 0 to reduce host-RAM pressure.",
    )
    parser.add_argument(
        "--log-every-batches",
        type=int,
        default=0,
        help="Log evaluation/prediction progress every N batches (0 disables progress logs).",
    )
    parser.add_argument(
        "--no-save-val",
        action="store_true",
        help="Do not write validation metrics stored in the checkpoint.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config, exp_name = _load_config(
        args.config,
        args.experiment,
        args.baseline,
        args.batch_size,
        cv_profile=args.cv_profile,
    )
    set_seed(int(config["cv"]["random_state"]))
    if args.log_every_batches < 0:
        raise ValueError("--log-every-batches must be >= 0")
    if args.num_workers is not None and args.num_workers < 0:
        raise ValueError("--num-workers must be >= 0")
    if args.num_workers is not None:
        config["training"]["num_workers"] = int(args.num_workers)
    config["_evaluation"] = {"log_every_batches": int(args.log_every_batches)}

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

    configured_checkpoint = config.get("_checkpoint_path")
    checkpoint_source = args.checkpoint or configured_checkpoint
    checkpoint_path = Path(checkpoint_source) if checkpoint_source else None
    if _is_haced_config(config):
        evaluator = evaluate_haced_fold
        summary_saver = save_haced_multihorizon_summary
    elif "_baseline_name" in config:
        # These are the current baselines from run_baselines.py.  They use the
        # HACED data/trainer stack, not the removed src.sequence stack. This
        # includes fitted-view baselines such as GT-BEHRT.
        evaluator = evaluate_current_baseline_fold
        summary_saver = save_haced_multihorizon_summary
    elif _is_carer_config(config):
        evaluator = evaluate_carer_fold
        summary_saver = save_multihorizon_summary
    else:
        evaluator = evaluate_fold
        summary_saver = save_multihorizon_summary
    if args.prediction_partition == "val" and evaluator is not evaluate_haced_fold:
        raise ValueError("--prediction-partition val is currently supported for HACED only.")
    prediction_output_dir = (
        Path(args.prediction_output_dir) if args.prediction_output_dir else None
    )
    if args.all_folds:
        if not _is_haced_config(config):
            raise ValueError("--all-folds is currently supported for HACED configs only.")
        n_folds = int(config["cv"].get("n_folds", 1))
        if n_folds < 2:
            raise ValueError("--all-folds requires cv.n_folds >= 2.")
        fold_metrics = []
        for fold_id in range(1, n_folds + 1):
            kwargs = dict(
                config=config,
                exp_name=exp_name,
                fold_id=fold_id,
                checkpoint_path=checkpoint_path,
                output_dir=output_dir,
                logger=logger,
                # A checkpoint's stored validation metrics belong to its
                # source run, not these internal outer folds.
                save_val_from_checkpoint=False,
            )
            if evaluator is evaluate_haced_fold:
                kwargs["prediction_partition"] = args.prediction_partition
                kwargs["prediction_output_dir"] = prediction_output_dir
            fold_metrics.append(evaluator(**kwargs))
        if args.prediction_partition == "test":
            summary_saver(fold_metrics, str(output_dir))
            oof_metrics = save_haced_oof_summary(
                str(output_dir / "predictions"),
                str(output_dir),
                resolve_haced_horizon_keys(config),
                n_folds,
            )
            logger.info(
                f"OOF summary saved | samples={oof_metrics['macro']['samples']} "
                f"macro_AUPRC={oof_metrics['macro']['macro_AUPRC']:.4f}"
            )
    else:
        kwargs = dict(
            config=config,
            exp_name=exp_name,
            fold_id=args.fold,
            checkpoint_path=checkpoint_path,
            output_dir=output_dir,
            logger=logger,
            save_val_from_checkpoint=not args.no_save_val,
        )
        if evaluator is evaluate_haced_fold:
            kwargs["prediction_partition"] = args.prediction_partition
            kwargs["prediction_output_dir"] = prediction_output_dir
        test_metrics = evaluator(**kwargs)
        if args.prediction_partition == "test":
            summary_saver([test_metrics], str(output_dir))
    if args.prediction_partition == "test":
        logger.info("Final multi-horizon summary saved.")
    else:
        logger.info("Validation prediction export completed.")


if __name__ == "__main__":
    main()
