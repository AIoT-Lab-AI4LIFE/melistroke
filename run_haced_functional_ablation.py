"""Inference-only functional ablation for a trained HACED checkpoint.

This runner does not call ``train()``, create an optimizer, or update checkpoint
weights.  For each requested variant it evaluates the same exp21 checkpoint on the
fixed test split after removing a stream from both (1) its gated ``z_interval``
contribution and (2) the direct stream-to-head skip connection.

Example
-------
python run_haced_functional_ablation.py \\
  --config configs/sequence_stroke_v2_1_haced_rank_config.yaml \\
  --experiment exp21_haced_rank_no_historical
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from src.sequence.benchmark_cv import iter_grouped_cv_splits
from src.sequence.carer_benchmark import (
    CANONICAL_RACE_CATEGORIES,
    CARERBenchmarkDataset,
    build_carer_model,
    compute_lab_stats,
    load_carer_benchmark_bundle,
    load_rationale_map,
    make_collate,
    resolve_rationales_path,
)
from src.sequence.multihorizon import (
    build_prediction_frame,
    compute_multihorizon_metrics,
    resolve_horizon_keys,
    save_multihorizon_metrics,
)
from src.utils import set_seed, setup_logger


DEFAULT_VARIANTS = ("full", "zero_acute", "zero_chronic")


def align_meta(meta_df: pd.DataFrame, labels: np.ndarray, masks: np.ndarray, horizon_keys: list[str]) -> pd.DataFrame:
    meta = meta_df.copy()
    meta.sort_values("idx", inplace=True)
    meta.reset_index(drop=True, inplace=True)
    idx_array = meta["idx"].to_numpy(dtype=np.int64)
    for h, key in enumerate(horizon_keys):
        label_values = labels[idx_array, h].astype(np.int64)
        mask_values = masks[idx_array, h].astype(np.int64)
        meta[f"label_{key}"] = label_values
        meta[f"mask_{key}"] = mask_values
        # Kept for compatibility with the existing prediction CSV schema.
        meta[f"stroke_label_{key}"] = label_values
        meta[f"stroke_mask_{key}"] = mask_values
    return meta


def select_records(records: list[dict], indices: np.ndarray) -> list[dict]:
    return [records[int(index)] for index in np.asarray(indices, dtype=np.int64)]


def merge_experiment_config(config: dict, experiment: str) -> dict:
    if experiment not in config.get("experiments", {}):
        raise ValueError(f"Experiment '{experiment}' not found in config.")
    exp_cfg = config["experiments"][experiment]
    merged = dict(config)
    merged["model"] = dict(exp_cfg["model"])
    merged["training"] = dict(exp_cfg["training"])
    merged["loss"] = dict(exp_cfg.get("loss", {}))
    merged["rationale"] = {**config.get("rationale", {}), **exp_cfg.get("rationale", {})}
    return merged


def sha256sum(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_ablation_protocol(path: str | None) -> dict:
    if path is None:
        return {}
    protocol_path = Path(path)
    if not protocol_path.exists():
        raise FileNotFoundError(f"Functional-ablation protocol not found: {protocol_path}")
    with protocol_path.open() as handle:
        protocol = yaml.safe_load(handle) or {}
    if not isinstance(protocol, dict):
        raise ValueError(f"Functional-ablation protocol must be a mapping: {protocol_path}")
    protocol["_path"] = str(protocol_path)
    return protocol


def move_batch(batch: dict, device: torch.device) -> dict:
    return {key: value.to(device) if isinstance(value, torch.Tensor) else value for key, value in batch.items()}


@torch.no_grad()
def predict(model, loader, device: torch.device, horizon_keys: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    all_scores, all_labels, all_masks, all_idxs, all_hazards, all_gates = [], [], [], [], [], []
    for batch in loader:
        batch = move_batch(batch, device)
        out = model(batch)
        probabilities = out.get("probabilities")
        if probabilities is None:
            probabilities = torch.sigmoid(out["logits"])
        all_scores.append(probabilities.cpu().numpy())
        all_labels.append(batch["targets"].cpu().numpy())
        all_masks.append(batch["target_masks"].cpu().numpy())
        all_idxs.append(batch["idx"].cpu().numpy().astype(np.int64))
        all_hazards.append(out["interval_hazard"].cpu().numpy())
        all_gates.append(out["stream_gate"].cpu().numpy())

    if not all_scores:
        empty = np.zeros((0, len(horizon_keys)), dtype=np.float32)
        return empty, empty, empty, np.zeros((0,), dtype=np.int64), empty, np.zeros((0, len(horizon_keys), 3), dtype=np.float32)
    return (
        np.vstack(all_scores),
        np.vstack(all_labels),
        np.vstack(all_masks),
        np.concatenate(all_idxs),
        np.vstack(all_hazards),
        np.vstack(all_gates),
    )


def save_variant_outputs(
    variant_dir: Path,
    fold_id: int,
    labels: np.ndarray,
    masks: np.ndarray,
    scores: np.ndarray,
    idxs: np.ndarray,
    hazards: np.ndarray,
    gates: np.ndarray,
    horizon_keys: list[str],
    meta_df: pd.DataFrame,
    threshold: float,
) -> dict:
    results_dir = variant_dir / "results"
    predictions_dir = variant_dir / "predictions"
    results_dir.mkdir(parents=True, exist_ok=True)
    predictions_dir.mkdir(parents=True, exist_ok=True)
    metrics = compute_multihorizon_metrics(labels, masks, scores, horizon_keys, threshold=threshold)
    save_multihorizon_metrics(metrics, str(results_dir), prefix="test", fold_id=fold_id)

    frame = build_prediction_frame(
        idxs=idxs,
        labels=labels,
        masks=masks,
        scores=scores,
        horizon_keys=horizon_keys,
        meta_df=meta_df,
        threshold=threshold,
    )
    for h, key in enumerate(horizon_keys):
        frame[f"hazard_{key}"] = hazards[:, h].astype(np.float32)
        frame[f"gate_chronic_{key}"] = gates[:, h, 0].astype(np.float32)
        frame[f"gate_acute_{key}"] = gates[:, h, 1].astype(np.float32)
        frame[f"gate_historical_{key}"] = gates[:, h, 2].astype(np.float32)
    frame.to_csv(predictions_dir / f"preds_fold_{fold_id}.csv", index=False)
    return metrics


def compare_reference(full_predictions: Path, reference_predictions: Path, horizon_keys: list[str], tolerance: float) -> dict:
    if not reference_predictions.exists():
        raise FileNotFoundError(f"Reference exp21 predictions are missing: {reference_predictions}")
    full = pd.read_csv(full_predictions).sort_values("idx").reset_index(drop=True)
    reference = pd.read_csv(reference_predictions).sort_values("idx").reset_index(drop=True)
    if not np.array_equal(full["idx"].to_numpy(), reference["idx"].to_numpy()):
        raise RuntimeError("Full functional-ablation run and original exp21 use different test idx values.")
    per_horizon = {}
    maximum = 0.0
    for key in horizon_keys:
        column = f"prob_{key}"
        if column not in reference:
            raise KeyError(f"Reference prediction file lacks '{column}'.")
        difference = np.abs(full[column].to_numpy(dtype=float) - reference[column].to_numpy(dtype=float))
        error = float(difference.max(initial=0.0))
        per_horizon[key] = error
        maximum = max(maximum, error)
    report = {
        "reference_predictions": str(reference_predictions),
        "full_predictions": str(full_predictions),
        "tolerance": float(tolerance),
        "max_abs_difference": maximum,
        "max_abs_difference_by_horizon": per_horizon,
        "passed": bool(maximum <= tolerance),
    }
    if not report["passed"]:
        raise RuntimeError(
            f"Full prediction reproduction failed: max |Δp|={maximum:.3e} exceeds tolerance={tolerance:.3e}. "
            "Do not interpret the ablation results."
        )
    return report


def main(
    config_path: str,
    experiment: str,
    variants: list[str],
    checkpoint_path: str | None,
    output_dir_arg: str | None,
    start_fold: int,
    end_fold: int | None,
    reference_tolerance: float,
    skip_reference_check: bool,
    protocol: dict,
) -> None:
    with open(config_path) as handle:
        base_config = yaml.safe_load(handle)
    config = merge_experiment_config(base_config, experiment)
    horizon_keys = resolve_horizon_keys(config)
    config.setdefault("task", {})["type"] = "multi_horizon"
    config["task"]["num_horizons"] = len(horizon_keys)
    config["model"]["num_classes"] = len(horizon_keys)
    config["model"]["num_horizons"] = len(horizon_keys)

    _fa_model_type = str(config["model"].get("type", "")).lower()
    if _fa_model_type not in {"haced_surv_carer", "haced_rank_carer", "nest_surv_carer", "nest_carer"}:
        raise ValueError("Functional ablation currently supports HACED / NEST models only.")
    if _fa_model_type in {"haced_surv_carer", "haced_rank_carer"} and not bool(
        config["model"].get("use_evidence_decomposition", True)
    ):
        raise ValueError("Functional ablation requires an evidence-decomposition checkpoint, not exp28 single-stream.")
    if "full" not in variants:
        raise ValueError("Include the 'full' variant so the runner can verify exp21 reproduction.")

    set_seed(int(config["cv"]["random_state"]))
    source_output_dir = Path(config["paths"]["root_output_dir"]) / experiment
    analysis_dir = Path(output_dir_arg) if output_dir_arg else source_output_dir / "functional_ablation"
    analysis_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(str(analysis_dir / "logs"), f"functional_ablation_{experiment}")
    logger.info("Functional ablation: evaluation only; no optimizer, backward pass, or training will be run.")
    logger.info("Variants=%s", variants)

    bundle = load_carer_benchmark_bundle(config)
    if bundle.y_masks is None:
        raise ValueError("Functional ablation requires multi-horizon label masks.")
    y = bundle.y_raw.astype(np.float32)
    y_masks = bundle.y_masks.astype(np.float32)
    meta_df = align_meta(bundle.meta_df, y, y_masks, horizon_keys)
    rationale_enabled = bool(config.get("rationale", {}).get("enabled", False))
    rationale_map = load_rationale_map(resolve_rationales_path(config), enabled=rationale_enabled, logger=logger)
    tokenizer = AutoTokenizer.from_pretrained(config["model"]["clinical_longformer"])
    use_notes = bool(config["model"].get("use_notes", False))
    note_mode = str(config["model"].get("note_mode", "patient")).strip().lower()
    n_folds = int(config["cv"].get("n_folds", 1))
    end_fold = n_folds if end_fold is None else int(end_fold)
    all_summary_rows = []
    all_manifest_folds = []

    for fold in iter_grouped_cv_splits(
        y=y[:, -1].astype(np.int64),
        groups=bundle.groups,
        n_folds=n_folds,
        val_ratio=float(config["cv"].get("val_ratio", 0.1)),
        random_state=int(config["cv"]["random_state"]),
        strategy=str(config["cv"].get("strategy", "fixed_split")),
        split_path=config["cv"].get("split_path"),
    ):
        if fold.fold_id < start_fold or fold.fold_id > end_fold:
            continue
        train_records = select_records(bundle.records, fold.train_idx)
        test_records = select_records(bundle.records, fold.test_idx)
        normalize_labs = bundle.lab_value_key != "z_value"
        lab_mean, lab_std, _ = compute_lab_stats(train_records, bundle.lab_names, value_key=bundle.lab_value_key)
        test_ds = CARERBenchmarkDataset(
            records=test_records,
            labels=y[fold.test_idx],
            label_masks=y_masks[fold.test_idx],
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
            note_sources=config.get("data", {}).get("note_sources", ["discharge", "radiology"]),
            note_char_per_visit=config.get("data", {}).get("note_char_per_visit", 2000),
            note_mode=note_mode,
            horizon_days=list(config.get("task", {}).get("horizons_days", [7, 30, 90, 180, 365])),
        )
        collate = make_collate(
            tokenizer,
            max_reason_len=int(config["training"].get("max_reason_tokens", 8)),
            use_notes=use_notes,
            max_note_len=int(config["training"].get("max_note_tokens", 384)),
            note_mode=note_mode,
        )
        loader = DataLoader(
            test_ds,
            batch_size=int(config["training"]["batch_size"]),
            shuffle=False,
            num_workers=int(config["training"].get("num_workers", 0)),
            pin_memory=torch.cuda.is_available(),
            collate_fn=collate,
        )
        model = build_carer_model(
            config=config,
            num_icd_codes=len(bundle.icd_codes) + int(bundle.include_icd_other_bucket),
            num_lab_items=len(bundle.lab_names),
            demo_input_dim=1 + 2 + len(CANONICAL_RACE_CATEGORIES),
            output_dim=len(horizon_keys),
        )
        device = torch.device("cuda" if str(config["training"].get("device", "cuda")).lower() == "cuda" and torch.cuda.is_available() else "cpu")
        model.to(device)
        default_checkpoint = source_output_dir / "models" / f"carer_fold_{fold.fold_id}_best.pth"
        current_checkpoint = Path(checkpoint_path) if checkpoint_path else default_checkpoint
        if not current_checkpoint.exists():
            raise FileNotFoundError(f"Checkpoint not found: {current_checkpoint}")
        checkpoint = torch.load(current_checkpoint, map_location=device, weights_only=False)
        if not isinstance(checkpoint, dict) or "model" not in checkpoint:
            raise ValueError(f"Checkpoint has no 'model' state dict: {current_checkpoint}")
        model.load_state_dict(checkpoint["model"], strict=True)
        logger.info("Fold %s | checkpoint=%s | sha256=%s", fold.fold_id, current_checkpoint, sha256sum(current_checkpoint))

        metrics_by_variant = {}
        for variant in variants:
            model.set_functional_ablation(variant)
            scores, labels, masks, idxs, hazards, gates = predict(model, loader, device, horizon_keys)
            variant_dir = analysis_dir / f"fold_{fold.fold_id}" / variant
            metrics = save_variant_outputs(
                variant_dir=variant_dir,
                fold_id=fold.fold_id,
                labels=labels,
                masks=masks,
                scores=scores,
                idxs=idxs,
                hazards=hazards,
                gates=gates,
                horizon_keys=horizon_keys,
                meta_df=meta_df,
                threshold=float(config["training"].get("threshold", 0.5)),
            )
            metrics_by_variant[variant] = metrics
            macro = metrics["macro"]
            all_summary_rows.append({"fold": fold.fold_id, "variant": variant, **macro})
            logger.info(
                "Fold %s | %s | macro_AUPRC=%.6f | macro_AUC=%.6f | Recall@FPR10=%.6f",
                fold.fold_id,
                variant,
                macro["macro_AUPRC"],
                macro["macro_AUC"],
                macro["macro_Recall_at_FPR_10"],
            )

        reference_report = None
        if not skip_reference_check:
            reference_report = compare_reference(
                full_predictions=analysis_dir / f"fold_{fold.fold_id}" / "full" / "predictions" / f"preds_fold_{fold.fold_id}.csv",
                reference_predictions=source_output_dir / "predictions" / f"preds_fold_{fold.fold_id}.csv",
                horizon_keys=horizon_keys,
                tolerance=reference_tolerance,
            )
            with (analysis_dir / f"fold_{fold.fold_id}" / "reproduction_check.json").open("w") as handle:
                json.dump(reference_report, handle, indent=2)
            logger.info("Fold %s | full reproduction passed | max |Δp|=%.3e", fold.fold_id, reference_report["max_abs_difference"])
        all_manifest_folds.append(
            {
                "fold_id": fold.fold_id,
                "checkpoint_path": str(current_checkpoint),
                "checkpoint_sha256": sha256sum(current_checkpoint),
                "test_samples": int(len(test_ds)),
                "metrics_by_variant": {name: value["macro"] for name, value in metrics_by_variant.items()},
                "reproduction_check": reference_report,
            }
        )

    summary = pd.DataFrame(all_summary_rows)
    if summary.empty:
        raise RuntimeError("No folds were evaluated. Check --start-fold/--end-fold.")
    full_summary_path = analysis_dir / "functional_ablation_summary.csv"
    summary.to_csv(full_summary_path, index=False)
    metric_columns = [column for column in summary if column.startswith("macro_")]
    comparison = summary.pivot(index="fold", columns="variant", values=metric_columns)
    comparison.to_csv(analysis_dir / "functional_ablation_by_fold.csv")
    manifest = {
        "method": "inference-only functional ablation",
        "source_config": str(config_path),
        "source_experiment": experiment,
        "protocol_path": protocol.get("_path"),
        "variants": variants,
        "intervention": "zeroed stream in z_interval and direct prediction-head skip connection; learned gate held fixed",
        "no_retraining": True,
        "folds": all_manifest_folds,
    }
    with (analysis_dir / "manifest.json").open("w") as handle:
        json.dump(manifest, handle, indent=2)
    with (analysis_dir / "resolved_config.yaml").open("w") as handle:
        yaml.safe_dump(config, handle, sort_keys=False)
    logger.info("Completed functional ablation. Summary: %s", full_summary_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate a trained exp21 HACED checkpoint under functional stream ablations.")
    parser.add_argument("--config", required=True, help="Disease-specific HACED config used to train exp21.")
    parser.add_argument("--experiment", default="exp21_haced_rank_no_historical")
    parser.add_argument(
        "--variants",
        default=None,
        help="Comma-separated variants overriding the protocol. Required baseline: full. Supported: full, zero_acute, zero_chronic, zero_historical.",
    )
    parser.add_argument(
        "--ablation-config",
        default="configs/haced_exp21_functional_ablation.yaml",
        help="YAML protocol defining variants and reproduction-check policy.",
    )
    parser.add_argument("--checkpoint-path", default=None, help="Optional explicit best checkpoint path. Default resolves from exp21 output.")
    parser.add_argument("--output-dir", default=None, help="Optional output directory. Default: <exp21>/functional_ablation.")
    parser.add_argument("--start-fold", type=int, default=1)
    parser.add_argument("--end-fold", type=int, default=None)
    parser.add_argument("--reference-tolerance", type=float, default=1e-6)
    parser.add_argument("--skip-reference-check", action="store_true", help="Only use when original exp21 predictions are unavailable.")
    args = parser.parse_args()
    ablation_protocol = load_ablation_protocol(args.ablation_config)
    protocol_experiment = ablation_protocol.get("source_experiment")
    if protocol_experiment and args.experiment == parser.get_default("experiment"):
        args.experiment = str(protocol_experiment)
    variants_value = args.variants or ablation_protocol.get("variants", DEFAULT_VARIANTS)
    if isinstance(variants_value, str):
        parsed_variants = [item.strip().lower() for item in variants_value.split(",") if item.strip()]
    else:
        parsed_variants = [str(item).strip().lower() for item in variants_value if str(item).strip()]
    if len(parsed_variants) != len(set(parsed_variants)):
        raise ValueError("--variants contains duplicates.")
    tolerance = float(ablation_protocol.get("reference_tolerance", args.reference_tolerance))
    if args.reference_tolerance != parser.get_default("reference_tolerance"):
        tolerance = float(args.reference_tolerance)
    require_reproduction = bool(ablation_protocol.get("require_reproduction_check", True))
    skip_reference = bool(args.skip_reference_check) or not require_reproduction
    main(
        config_path=args.config,
        experiment=args.experiment,
        variants=parsed_variants,
        checkpoint_path=args.checkpoint_path,
        output_dir_arg=args.output_dir,
        start_fold=int(args.start_fold),
        end_fold=args.end_fold,
        reference_tolerance=tolerance,
        skip_reference_check=skip_reference,
        protocol=ablation_protocol,
    )
