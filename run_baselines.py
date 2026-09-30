#!/usr/bin/env python
"""Run the paper baselines through the same harness as HACED.

One config holds every baseline. Each block
inherits a shared `defaults` section and overrides only its own model settings,
so the cohort, folds, masking, loss and metrics are provably identical to a
HACED run -- the architecture is the only thing that changes.

    python run_baselines.py --config configs/baselines_stroke_internal_admission_v3.yaml --baseline hitanet
    python run_baselines.py --config configs/baselines_stroke_internal_admission_v3.yaml --list
"""

from __future__ import annotations

import argparse
import copy
import os
from pathlib import Path

import numpy as np
import torch
import yaml
from transformers import AutoTokenizer

from src.baselines import (
    BASELINE_TYPES,
    FITTED_VIEW_BASELINES,
    MULTIMODAL_BASELINES,
    PRETRAIN_BASELINES,
    build_baseline_model,
    fit_view_encoder,
)
from src.baselines.graph_builder import build_adjacency_matrix_from_batches
from src.baselines.wrappers import chronological_times, dense_visit_features
from src.haced.benchmark import (
    CANONICAL_RACE_CATEGORIES,
    HACEDDataset,
    HACEDTrainer,
    load_haced_bundle,
)
from src.haced.cv import iter_grouped_cv_splits, validate_hospital_disjoint_fold
from src.haced.multihorizon import (
    compute_pos_weight,
    resolve_horizon_keys,
    resolve_horizon_values,
    save_multihorizon_metrics,
    save_oof_summary,
    save_multihorizon_summary,
)
from src.haced.utils import set_seed, setup_logger
from run_haced import align_meta, log_param_counts, resolve_lab_stats, select_records


def _deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _load_yaml_config(path: str, _seen: set[Path] | None = None) -> dict:
    """Load a config with an optional relative ``extends`` parent config."""
    config_path = Path(path).resolve()
    seen = set() if _seen is None else set(_seen)
    if config_path in seen:
        raise ValueError(f"Config inheritance cycle detected at {config_path}")
    seen.add(config_path)
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    parent_name = raw.pop("extends", None)
    if not parent_name:
        return raw
    parent_path = Path(str(parent_name))
    if not parent_path.is_absolute():
        parent_path = config_path.parent / parent_path
    return _deep_merge(_load_yaml_config(str(parent_path), seen), raw)


def resolve_baseline_config(raw: dict, baseline: str) -> tuple[dict, str]:
    """Flatten `defaults` + `baselines.<name>` into a normal HACED-shaped config."""
    blocks = raw.get("baselines") or {}
    if baseline not in blocks:
        raise SystemExit(f"Baseline '{baseline}' not in config. Available: {sorted(blocks)}")
    config = {k: copy.deepcopy(v) for k, v in raw.items() if k not in ("baselines", "defaults")}
    config = _deep_merge(config, raw.get("defaults", {}))
    config = _deep_merge(config, blocks[baseline])
    run_name = str(config.pop("run_name", f"BL_{baseline}"))
    if str(config.get("model", {}).get("type", "")).lower() not in BASELINE_TYPES:
        raise SystemExit(f"model.type for '{baseline}' must be one of {BASELINE_TYPES}")
    return config, run_name


def _training_adjacency(train_ds: HACEDDataset, threshold: float, logger) -> torch.Tensor:
    """ODE-GAT needs a feature-correlation graph estimated on training data only."""
    def batches():
        parts, count = [], 0
        for i in range(len(train_ds)):
            sample = train_ds[i]
            n = int(sample["visit_mask"].sum())
            x = dense_visit_features({k: sample[k].unsqueeze(0)
                                      for k in ("icd_seq", "lab_seq", "lab_mask")})[0].numpy()
            parts.append(x[:n])
            count += n
            if count >= 4096:
                yield np.concatenate(parts)
                parts, count = [], 0
        if parts:
            yield np.concatenate(parts)
    n_features = train_ds.num_codes + 2 * len(train_ds.lab_name2idx)
    adj = build_adjacency_matrix_from_batches(batches(), n_features, threshold=threshold)
    logger.info(f"ODE-GAT adjacency: {tuple(adj.shape)} | density={float(adj.mean()):.4f}")
    return adj


def _training_dense(train_ds: HACEDDataset):
    """Materialise the training fold as one (N, T, F) matrix plus visit counts.

    GT-BEHRT's quantile bins and KEDGN's normalisation statistics are fitted from
    this. Both are train-fold-only quantities, so the matrix is built from the
    training dataset alone -- never from the bundle.
    """
    n = len(train_ds)
    seqs = np.empty((n, train_ds.max_visits, train_ds.num_codes + 2 * len(train_ds.lab_name2idx)), dtype=np.float32)
    lengths = np.empty(n, dtype=np.int64)
    statics = np.empty((n, train_ds.demo_dim), dtype=np.float32)
    times = np.empty((n, train_ds.max_visits), dtype=np.float32)
    for i in range(len(train_ds)):
        sample = train_ds[i]
        seqs[i] = (
            dense_visit_features(
                {k: v.unsqueeze(0) for k, v in sample.items()
                 if k in ("icd_seq", "lab_seq", "lab_mask")}
            )[0].numpy()
        )
        lengths[i] = int(sample["visit_mask"].sum().item())
        statics[i] = sample["demo"].numpy()
        times[i] = chronological_times({k: sample[k].unsqueeze(0)
                                      for k in ("elapsed_time", "visit_mask")})[0].numpy()
    return seqs, lengths, statics, times


def main(config_path: str, baseline: str, seed: int | None, start_fold: int,
         end_fold: int | None, max_samples: int | None, epochs: int | None,
         batch_size: int | None, pretrain_epochs: int | None) -> None:
    raw = _load_yaml_config(config_path)
    config, run_name = resolve_baseline_config(raw, baseline)

    if max_samples is not None:
        config.setdefault("data", {})["max_samples"] = int(max_samples)
    if epochs is not None:
        config["training"]["epochs"] = int(epochs)
    if batch_size is not None:
        config["training"]["batch_size"] = int(batch_size)
    if pretrain_epochs is not None:
        config["training"]["pretrain_epochs"] = int(pretrain_epochs)
    if seed is not None:
        config["cv"]["random_state"] = int(seed)
        run_name = f"{run_name}_s{seed}" if int(seed) != 42 else run_name

    horizon_keys = resolve_horizon_keys(config)
    num_horizons = len(horizon_keys)
    config.setdefault("task", {})["type"] = "multi_horizon"
    config["task"]["num_horizons"] = num_horizons
    config["model"]["num_classes"] = num_horizons
    config["model"]["num_horizons"] = num_horizons

    # --max-samples means a smoke test. Divert it to its own directory so a quick
    # check can never be mistaken for, or overwrite, a real run.
    if config.get("data", {}).get("max_samples"):
        run_name = f"{run_name}_smoke"

    set_seed(int(config["cv"]["random_state"]))
    output_dir = os.path.join(config["paths"]["root_output_dir"], run_name)
    log_dir = os.path.join(output_dir, "logs")
    os.makedirs(log_dir, exist_ok=True)
    logger = setup_logger(log_dir, f"baseline_{baseline}")
    logger.info(f"Baseline={baseline} | run_name={run_name} | seed={config['cv']['random_state']}")
    logger.info(f"Uses clinical notes: {baseline in MULTIMODAL_BASELINES}")
    time_unit = str(config.get("data", {}).get("time_unit", "days")).strip().lower()
    logger.info(f"Temporal feature time_unit={time_unit}")

    bundle = load_haced_bundle(config)
    if bundle.y_masks is None:
        raise SystemExit("Baselines require multi-horizon label masks.")
    y = bundle.y_raw.astype(np.float32)
    y_masks = bundle.y_masks.astype(np.float32)
    meta_df = align_meta(bundle.meta_df, y, y_masks, horizon_keys)
    logger.info(
        f"samples={len(bundle.records)} | observed={y_masks.sum(axis=0).astype(int).tolist()} | "
        f"positives={(y * y_masks).sum(axis=0).astype(int).tolist()}"
    )

    use_notes = bool(config["model"].get("use_notes", False))
    # Always built: make_collate tokenizes the (dummy) rationale string on every
    # batch, so a None tokenizer breaks structured-only baselines too.
    tokenizer = AutoTokenizer.from_pretrained(config["model"]["clinical_longformer"])

    n_folds = int(config["cv"].get("n_folds", 1))
    end_fold = n_folds if end_fold is None else int(end_fold)
    stratified_grouped = str(config["cv"].get("strategy", "")).lower() == "stratified_grouped"
    cv_labels = y if stratified_grouped else y[:, -1].astype(np.int64)
    all_test_metrics = []

    for fold in iter_grouped_cv_splits(
        y=cv_labels,
        groups=bundle.groups,
        n_folds=n_folds,
        val_ratio=float(config["cv"].get("val_ratio", 0.1)),
        random_state=int(config["cv"]["random_state"]),
        strategy=str(config["cv"].get("strategy", "grouped")),
        split_path=config["cv"].get("split_path"),
        masks=y_masks if stratified_grouped else None,
    ):
        if fold.fold_id < int(start_fold) or fold.fold_id > end_fold:
            continue
        logger.info(f"\n=== FOLD {fold.fold_id}/{n_folds} ===")
        logger.info(f"train={len(fold.train_idx)} val={len(fold.val_idx)} test={len(fold.test_idx)}")
        if config["cv"].get("require_hospital_disjoint", False):
            validate_hospital_disjoint_fold(meta_df, fold)
            logger.info("Verified patient/hospital-disjoint train, validation and test partitions.")
        logger.info(f"Train pos_weight={compute_pos_weight(y[fold.train_idx], y_masks[fold.train_idx]).round(4).tolist()}")

        train_records = select_records(bundle.records, fold.train_idx)
        normalize_labs = bundle.lab_value_key != "z_value"
        lab_mean, lab_std, _ = resolve_lab_stats(
            config,
            train_records,
            bundle.lab_names,
            value_key=bundle.lab_value_key,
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
            horizon_days=resolve_horizon_values(config),
            time_unit=time_unit,
            visit_time_key=str(config.get("data", {}).get("visit_time_key", "admit_time")),
            icd_source_prefix_size=config.get("data", {}).get("icd_source_prefix_size"),
            activate_other_for_residual_icd=bool(
                config.get("data", {}).get("activate_other_for_residual_icd", False)
            ),
        )
        datasets = {}
        for split, idx in (("train", fold.train_idx), ("val", fold.val_idx), ("test", fold.test_idx)):
            datasets[split] = HACEDDataset(
                records=select_records(bundle.records, idx),
                labels=y[idx], label_masks=y_masks[idx], meta_idx=idx, **common_ds,
            )

        # Fitted input views (GT-BEHRT, KEDGN) must be built before the model:
        # the encoder decides the token-vocabulary / variable-count that the
        # constructor needs, and it may only see training data.
        view_encoder = None
        model_cfg = config["model"]
        if str(model_cfg["type"]).lower() in FITTED_VIEW_BASELINES:
            dense, dense_lengths, dense_static, dense_times = _training_dense(datasets["train"])
            view_encoder, extra_cfg = fit_view_encoder(
                baseline=str(model_cfg["type"]).lower(),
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
            del dense, dense_lengths, dense_static, dense_times

        model = build_baseline_model(
            model_cfg=model_cfg,
            data_cfg=config["data"],
            num_icd_features=len(bundle.icd_codes) + int(bundle.include_icd_other_bucket),
            num_lab_items=len(bundle.lab_names),
            demo_input_dim=1 + 2 + len(CANONICAL_RACE_CATEGORIES),
            num_horizons=num_horizons,
        )
        if str(config["model"]["type"]).lower() == "ode_gat":
            logger.info(
                f"ODE-GAT integration | input_unit={time_unit} | "
                f"time_scale={model.core.ode.time_scale} | step_size={model.core.ode.step_size} | "
                f"graph_readout={'last_valid_window' if model.last_step_only else 'all_windows'}"
            )
            model.set_adj_matrix(_training_adjacency(
                datasets["train"], float(config["model"].get("adj_threshold", 0.3)), logger))
        if view_encoder is not None:
            model.set_view_encoder(view_encoder)
        log_param_counts(logger, model)

        trainer = HACEDTrainer(
            model=model,
            train_ds=datasets["train"],
            val_ds=datasets["val"],
            config=config,
            logger=logger,
            fold_id=fold.fold_id,
            output_dir=output_dir,
            tokenizer=tokenizer,
            horizon_keys=horizon_keys,
            model_name=baseline,
        )
        # ETHOS stage 1: prefix-LM pre-training over the training fold, before
        # any supervised step. Reproduces MultiHorizonEthosTrainer on `main`;
        # dropping it would leave a model that is no longer the paper's ETHOS.
        if str(config["model"]["type"]).lower() in PRETRAIN_BASELINES:
            tcfg = config["training"]
            pretrain_epochs = int(tcfg.get("pretrain_epochs", 0))
            if pretrain_epochs > 0:
                logger.info(f"Fold {fold.fold_id} | ETHOS prefix-LM pretrain epochs={pretrain_epochs}")
                model.pretrain(
                    loader=trainer._get_loader(datasets["train"], shuffle=True),
                    epochs=pretrain_epochs,
                    lr=float(tcfg.get("pretrain_learning_rate", tcfg["learning_rate"])),
                    weight_decay=float(tcfg.get("pretrain_weight_decay", tcfg.get("weight_decay", 1e-5))),
                    grad_clip=float(tcfg.get("grad_clip", 1.0)),
                    device=trainer.device,
                    patience=int(tcfg.get("pretrain_patience", 0)),
                    logger=logger,
                )

        trainer.train()
        test_loader = trainer._get_loader(datasets["test"], shuffle=False)
        test_metrics, _ = trainer.evaluate(test_loader)
        save_multihorizon_metrics(test_metrics, os.path.join(output_dir, "results"),
                                  prefix="test", fold_id=fold.fold_id)
        trainer.save_predictions(test_loader, meta_df)
        all_test_metrics.append(test_metrics)

    if save_multihorizon_summary(all_test_metrics, output_dir):
        logger.info(f"Summary written under {output_dir}")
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
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="configs/baselines_stroke_internal_admission_v3.yaml")
    p.add_argument("--baseline", default=None)
    p.add_argument("--list", action="store_true", help="print the baselines defined in the config")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--start-fold", type=int, default=1)
    p.add_argument("--end-fold", type=int, default=None)
    p.add_argument("--max-samples", type=int, default=None)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--pretrain-epochs", type=int, default=None,
                   help="override ETHOS stage-1 epochs (mainly for smoke tests)")
    a = p.parse_args()
    if a.list:
        blocks = _load_yaml_config(a.config).get("baselines") or {}
        for name, blk in blocks.items():
            print(f"  {name:<12} run_name={blk.get('run_name', 'BL_' + name):<14} "
                  f"type={blk.get('model', {}).get('type')}  "
                  f"notes={'yes' if name in MULTIMODAL_BASELINES else 'no'}")
        raise SystemExit(0)
    if not a.baseline:
        raise SystemExit("--baseline is required (or use --list)")
    main(
        a.config, a.baseline, a.seed, a.start_fold, a.end_fold,
        a.max_samples, a.epochs, a.batch_size, a.pretrain_epochs,
    )
