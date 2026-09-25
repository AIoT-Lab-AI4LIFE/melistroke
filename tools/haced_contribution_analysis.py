"""Held-out gate summaries and HACED input-modality ablation for the BN3 run."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def compute_modality_ablation_by_fold(
    repo_root: str | Path,
    *,
    scratch_run: str = "HACED_Internal_Admission_Scratch_5Fold",
    batch_size: int = 4,
    verify_tolerance: float = 2e-3,
    fold_ids: list[int] | None = None,
) -> pd.DataFrame:
    """Compute held-out modality sensitivity using each fold's best checkpoint.

    Reports fold/horizon aggregates only (no patient-level identifiers). The two
    interventions remove (1) the structured pathway including ICD-derived flags,
    or (2) note text, note presence, and note-derived flags. Values are absolute
    changes in predicted risk, not causal feature attributions.
    """
    import torch
    import yaml
    from torch.utils.data import DataLoader
    from transformers import AutoTokenizer

    from src.haced.benchmark import (
        CANONICAL_RACE_CATEGORIES,
        HACEDDataset,
        build_haced_model,
        compute_lab_stats,
        load_haced_bundle,
        make_collate,
        select_records_view,
    )
    from src.haced.cv import iter_grouped_cv_splits
    from src.haced.multihorizon import resolve_horizon_keys

    root = Path(repo_root).resolve()
    cfg_path = root / "configs/haced_stroke_internal_admission.yaml"
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    scratch_cfg = cfg["experiments"]["scratch"]
    cfg["training"] = {**cfg["training"], **scratch_cfg.get("training", {})}
    cfg["model"].setdefault("pretrained_kwargs", {})["local_files_only"] = True
    cfg["rationale"] = {"enabled": False}

    bundle = load_haced_bundle(cfg)
    horizon_keys = resolve_horizon_keys(cfg)
    horizon_days = [7, 30, 90]
    required_keys = [f"stroke_{days}d" for days in horizon_days]
    if horizon_keys[:3] != required_keys:
        raise ValueError(f"Unexpected primary horizon order: {horizon_keys}")
    y = bundle.y_raw.astype(np.float32)
    masks = bundle.y_masks.astype(np.float32)
    stratified_grouped = str(cfg["cv"].get("strategy", "")).lower() == "stratified_grouped"
    cv_labels = y if stratified_grouped else y[:, -1].astype(np.int64)
    fold_splits = list(
        iter_grouped_cv_splits(
            y=cv_labels,
            groups=bundle.groups,
            n_folds=int(cfg["cv"]["n_folds"]),
            val_ratio=float(cfg["cv"].get("val_ratio", 0.1)),
            random_state=int(cfg["cv"]["random_state"]),
            strategy=str(cfg["cv"].get("strategy", "grouped")),
            split_path=cfg["cv"].get("split_path"),
            masks=masks if stratified_grouped else None,
        )
    )
    splits_by_id = {int(split.fold_id): split for split in fold_splits}
    tokenizer = AutoTokenizer.from_pretrained(
        cfg["model"]["clinical_longformer"], local_files_only=True
    )
    use_notes = bool(cfg["model"].get("use_notes", False))
    note_mode = str(cfg["model"].get("note_mode", "patient")).lower()
    if not use_notes:
        raise ValueError("This ablation setup expects the internal scratch run to use text notes.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    scratch_root = Path(cfg["paths"]["root_output_dir"]) / scratch_run
    rows: list[dict] = []

    def move_batch(batch: dict) -> dict:
        return {
            key: value.to(device) if isinstance(value, torch.Tensor) else value
            for key, value in batch.items()
        }

    def probabilities(model, batch: dict) -> np.ndarray:
        out = model(batch, return_explanations=False)
        scores = out.get("probabilities")
        if scores is None:
            scores = torch.sigmoid(out["logits"])
        return scores.detach().float().cpu().numpy()

    folds_to_run = fold_ids or list(range(1, int(cfg["cv"]["n_folds"]) + 1))
    for fold in folds_to_run:
        split = splits_by_id[fold]
        train_records = select_records_view(bundle.records, split.train_idx)
        test_records = select_records_view(bundle.records, split.test_idx)
        lab_mean, lab_std, _ = compute_lab_stats(
            train_records, bundle.lab_names, value_key=bundle.lab_value_key
        )
        test_ds = HACEDDataset(
            records=test_records,
            labels=y[split.test_idx],
            label_masks=masks[split.test_idx],
            meta_idx=split.test_idx,
            icd_codes=bundle.icd_codes,
            include_icd_other_bucket=bundle.include_icd_other_bucket,
            lab_names=bundle.lab_names,
            rationale_map={},
            max_visits=bundle.max_visits,
            use_rationale=False,
            lab_mean=lab_mean,
            lab_std=lab_std,
            lab_value_key=bundle.lab_value_key,
            normalize_labs=bundle.lab_value_key != "z_value",
            use_notes=use_notes,
            note_sources=cfg["data"].get("note_sources", ["discharge", "radiology"]),
            note_char_per_visit=cfg["data"].get("note_char_per_visit"),
            note_mode=note_mode,
            horizon_days=cfg["task"].get("horizons_days", [7, 30, 90, 180, 365]),
            time_unit=cfg["data"].get("time_unit", "days"),
            visit_time_key=cfg["data"].get("visit_time_key", "admit_time"),
            icd_source_prefix_size=cfg["data"].get("icd_source_prefix_size"),
            activate_other_for_residual_icd=cfg["data"].get(
                "activate_other_for_residual_icd", False
            ),
        )
        collate = make_collate(
            tokenizer,
            max_reason_len=int(cfg["training"].get("max_reason_tokens", 8)),
            use_notes=use_notes,
            max_note_len=int(cfg["training"].get("max_note_tokens", 384)),
            note_mode=note_mode,
        )
        loader = DataLoader(
            test_ds,
            batch_size=max(1, int(batch_size)),
            shuffle=False,
            num_workers=0,
            collate_fn=collate,
        )
        model = build_haced_model(
            cfg,
            num_icd_codes=len(bundle.icd_codes) + int(bundle.include_icd_other_bucket),
            num_lab_items=len(bundle.lab_names),
            demo_input_dim=1 + 2 + len(CANONICAL_RACE_CATEGORIES),
            output_dim=len(horizon_keys),
        )
        checkpoint_path = scratch_root / "models" / f"haced_fold_{fold}_best.pth"
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        model.load_state_dict(checkpoint["model"])
        model.to(device).eval()

        saved = pd.read_csv(
            scratch_root / "predictions" / f"preds_fold_{fold}.csv"
        ).set_index("idx")
        fold_values = {days: {"structured": [], "text": []} for days in horizon_days}
        verified_checkpoint = False
        with torch.inference_mode():
            for batch in loader:
                ids = batch["idx"].cpu().numpy().astype(int)
                batch = move_batch(batch)
                full_saved = np.stack(
                    [
                        [float(saved.loc[idx, f"prob_stroke_{days}d"]) for days in horizon_days]
                        for idx in ids
                    ]
                )
                if not verified_checkpoint:
                    full_model = probabilities(model, batch)
                    max_diff = float(
                        np.max(np.abs(full_model[:, : len(horizon_days)] - full_saved))
                    )
                    if max_diff > float(verify_tolerance):
                        raise RuntimeError(
                            f"Fold {fold}: checkpoint and saved full predictions differ "
                            f"(max |Δ|={max_diff:.5g})."
                        )
                    verified_checkpoint = True

                valid_masks = (
                    batch["target_masks"].detach().cpu().numpy()[:, : len(horizon_days)] > 0
                )
                structured = {
                    key: value.clone() if isinstance(value, torch.Tensor) else value
                    for key, value in batch.items()
                }
                for key in (
                    "icd_seq",
                    "lab_seq",
                    "lab_mask",
                    "demo",
                    "time_intervals",
                    "elapsed_time",
                ):
                    structured[key].zero_()
                structured["target_like_features"][..., :3].zero_()

                text = {
                    key: value.clone() if isinstance(value, torch.Tensor) else value
                    for key, value in batch.items()
                }
                text["note_mask"].zero_()
                text["has_any_note"].zero_()
                text["target_like_features"][..., 3:].zero_()

                p_structured = probabilities(model, structured)[:, : len(horizon_days)]
                p_text = probabilities(model, text)[:, : len(horizon_days)]
                abs_structured = np.abs(full_saved - p_structured)
                abs_text = np.abs(full_saved - p_text)
                signed_structured = full_saved - p_structured
                signed_text = full_saved - p_text

                for index, days in enumerate(horizon_days):
                    valid = valid_masks[:, index]
                    if valid.any():
                        fold_values[days]["structured"].extend(abs_structured[valid, index].tolist())
                        fold_values[days]["text"].extend(abs_text[valid, index].tolist())
                        fold_values[days].setdefault("signed_structured", []).extend(
                            signed_structured[valid, index].tolist()
                        )
                        fold_values[days].setdefault("signed_text", []).extend(
                            signed_text[valid, index].tolist()
                        )

        for days in horizon_days:
            for modality in ("structured", "text"):
                absolute = np.asarray(fold_values[days][modality], dtype=float)
                signed = np.asarray(fold_values[days][f"signed_{modality}"], dtype=float)
                rows.append(
                    {
                        "fold": fold,
                        "horizon_days": days,
                        "modality": modality,
                        "n": int(absolute.size),
                        "mean_abs_delta": float(absolute.mean()),
                        "sd_sample_abs_delta": float(absolute.std(ddof=1)) if absolute.size > 1 else 0.0,
                        "mean_signed_delta": float(signed.mean()),
                    }
                )
        del model, loader, test_ds
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(f"Modality ablation complete: fold {fold}/5")

    return pd.DataFrame(rows)
