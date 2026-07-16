from __future__ import annotations

import json
import os
import re
from collections import Counter, defaultdict
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml

from src.sequence.benchmark_cv import iter_grouped_cv_splits
from src.sequence.carer_benchmark import (
    CANONICAL_RACE_CATEGORIES,
    CARERBenchmarkDataset,
    HARD_NEGATIVE_TAG_NAMES,
    build_carer_model,
    compute_lab_stats,
    load_carer_benchmark_bundle,
    load_rationale_map,
    make_collate,
    resolve_rationales_path,
)
from src.sequence.classification_utils import (
    remap_stroke_labels,
    resolve_positive_labels,
    resolve_task_num_classes,
)
from src.sequence.multihorizon import is_multihorizon_config, resolve_horizon_keys
from src.utils import set_seed, setup_logger


DUMMY_RATIONALE = "No clinical reasoning available."


@dataclass(frozen=True)
class XAISelection:
    selection: str
    max_samples: int
    enable_visit_ablation: bool
    top_k_tokens: int
    prefer_local_hf_cache: bool
    threshold_strategy: str
    decision_threshold: float | None
    target_fpr: float
    top_risk_fraction: float
    output_tag: str | None
    sample_idx: int | None
    patient_id: int | None
    horizon_key: str | None
    horizon_index: int | None


@dataclass(frozen=True)
class FoldXAIResult:
    fold_id: int
    xai_dir: Path
    checkpoint_path: str
    local_reports: list[dict]
    summary: dict


@dataclass(frozen=True)
class CandidateSelectionResult:
    local_indices: list[int]
    selected_cases: pd.DataFrame
    operating_context: dict


def run_carer_xai(
    config_path: str,
    experiment: str,
    fold_id: int | str,
    selection: str = "all",
    max_samples: int = 25,
    enable_visit_ablation: bool = True,
    top_k_tokens: int = 12,
    prefer_local_hf_cache: bool = True,
    threshold_strategy: str = "fixed",
    decision_threshold: float | None = None,
    target_fpr: float = 0.10,
    top_risk_fraction: float = 0.05,
    output_tag: str | None = None,
    sample_idx: int | None = None,
    patient_id: int | None = None,
    horizon: str = "auto",
) -> dict:
    with open(config_path, "r") as handle:
        config = yaml.safe_load(handle)

    if experiment not in config.get("experiments", {}):
        raise ValueError(f"Experiment '{experiment}' not found in config.")

    exp_cfg = config["experiments"][experiment]
    config["model"] = exp_cfg["model"]
    config["training"] = exp_cfg["training"]
    config["rationale"] = {
        **config.get("rationale", {}),
        **exp_cfg.get("rationale", {}),
    }
    multihorizon = is_multihorizon_config(config)
    horizon_keys = resolve_horizon_keys(config) if multihorizon else []
    if multihorizon:
        config["model"]["num_classes"] = len(horizon_keys)
        config["model"]["num_horizons"] = len(horizon_keys)
    else:
        task_num_classes = resolve_task_num_classes(
            config, fallback=int(config["model"].get("num_classes", 2))
        )
        if task_num_classes != 2:
            raise ValueError("CARER XAI currently supports binary classification or multi-horizon binary tasks.")

    set_seed(int(config["cv"]["random_state"]))

    if prefer_local_hf_cache:
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        os.environ["HF_HUB_OFFLINE"] = "1"
        config.setdefault("model", {})
        model_pretrained_kwargs = dict(config["model"].get("pretrained_kwargs", {}) or {})
        model_pretrained_kwargs.setdefault("local_files_only", True)
        config["model"]["pretrained_kwargs"] = model_pretrained_kwargs

    base_selection = {
        "selection": str(selection).lower().strip(),
        "max_samples": int(max_samples),
        "enable_visit_ablation": bool(enable_visit_ablation),
        "top_k_tokens": int(top_k_tokens),
        "prefer_local_hf_cache": bool(prefer_local_hf_cache),
        "threshold_strategy": str(threshold_strategy).lower().strip(),
        "decision_threshold": None if decision_threshold is None else float(decision_threshold),
        "target_fpr": float(target_fpr),
        "top_risk_fraction": float(top_risk_fraction),
        "output_tag": _normalize_output_tag(output_tag),
        "sample_idx": None if sample_idx is None else int(sample_idx),
        "patient_id": None if patient_id is None else int(patient_id),
    }
    requested_horizons = _resolve_requested_horizons(
        horizon=horizon,
        horizon_keys=horizon_keys,
        multihorizon=multihorizon,
    )
    fold_token = str(fold_id).strip().lower()
    summaries: dict[str, dict] = {}
    for horizon_key, horizon_index in requested_horizons:
        selection_cfg = XAISelection(
            **base_selection,
            horizon_key=horizon_key,
            horizon_index=horizon_index,
        )
        if fold_token == "all":
            summary = _run_all_folds_xai(
                config=config,
                config_path=config_path,
                experiment=experiment,
                selection=selection_cfg,
            )
        else:
            result = _run_single_fold_xai(
                config=config,
                config_path=config_path,
                experiment=experiment,
                fold_id=int(fold_id),
                selection=selection_cfg,
            )
            summary = result.summary
        summaries[horizon_key or "binary"] = summary

    if len(summaries) == 1:
        return next(iter(summaries.values()))
    aggregate = {
        "experiment": experiment,
        "fold": fold_token,
        "selection": base_selection["selection"],
        "output_tag": base_selection["output_tag"],
        "num_horizons": len(summaries),
        "horizons": summaries,
    }
    _write_horizon_bundle_summary(
        config=config,
        experiment=experiment,
        fold_token=fold_token,
        output_tag=base_selection["output_tag"],
        summary=aggregate,
    )
    return aggregate


def _resolve_requested_horizons(
    horizon: str,
    horizon_keys: list[str],
    multihorizon: bool,
) -> list[tuple[str | None, int | None]]:
    if not multihorizon:
        return [(None, None)]
    if not horizon_keys:
        raise ValueError("Multi-horizon XAI requires non-empty horizon keys.")
    raw = str(horizon or "auto").strip().lower()
    if raw in {"all", "*"}:
        return [(key, idx) for idx, key in enumerate(horizon_keys)]
    if raw in {"auto", "default"}:
        preferred = "stroke_30d"
        if preferred in horizon_keys:
            return [(preferred, horizon_keys.index(preferred))]
        for idx, key in enumerate(horizon_keys):
            if key.lower().endswith("_30d") or key.lower() == "30d":
                return [(key, idx)]
        return [(horizon_keys[0], 0)]

    aliases = {key.lower(): key for key in horizon_keys}
    for key in horizon_keys:
        suffix = key.lower().rsplit("_", 1)[-1] if "_" in key else key.lower().replace("stroke_", "")
        aliases[suffix] = key
        aliases[suffix.replace("d", "")] = key
    if raw not in aliases:
        raise ValueError(
            f"Unsupported horizon='{horizon}'. Choose one of {horizon_keys}, "
            "short aliases like 30d, or all."
        )
    key = aliases[raw]
    return [(key, horizon_keys.index(key))]


def _write_horizon_bundle_summary(
    config: dict,
    experiment: str,
    fold_token: str,
    output_tag: str | None,
    summary: dict,
) -> None:
    output_dir = Path(config["paths"]["root_output_dir"]) / experiment
    scope = "all_folds" if str(fold_token).lower() == "all" else f"fold_{int(fold_token)}"
    out_dir = output_dir / "xai" / scope / "all_horizons"
    if output_tag:
        out_dir = out_dir / output_tag
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_json(out_dir / "summary.json", summary)
    rows = []
    for horizon_key, payload in (summary.get("horizons") or {}).items():
        operating = payload.get("operating_context", {}) if isinstance(payload, dict) else {}
        score = payload.get("score_summary", {}) if isinstance(payload, dict) else {}
        rows.append({
            "horizon_key": horizon_key,
            "num_samples": payload.get("num_samples") if isinstance(payload, dict) else None,
            "threshold": operating.get("threshold"),
            "prevalence": operating.get("prevalence"),
            "positive_precision": operating.get("positive_precision"),
            "positive_recall": operating.get("positive_recall"),
            "false_positive_rate": operating.get("false_positive_rate"),
            "score_median": score.get("median"),
            "score_p75": score.get("p75"),
            "score_max": score.get("max"),
        })
    _write_dataframe(out_dir / "horizon_summary.csv", pd.DataFrame(rows))

def _run_all_folds_xai(
    config: dict,
    config_path: str,
    experiment: str,
    selection: XAISelection,
) -> dict:
    output_dir = Path(config["paths"]["root_output_dir"]) / experiment
    aggregate_dir = output_dir / "xai" / "all_folds"
    if selection.horizon_key:
        aggregate_dir = aggregate_dir / selection.horizon_key
    if selection.output_tag:
        aggregate_dir = aggregate_dir / selection.output_tag
    aggregate_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(
        str(aggregate_dir / "logs"),
        f"carer_xai_{experiment}_all_folds",
    )
    logger.info("Loaded config: %s", config_path)
    logger.info(
        "Running aggregate XAI for experiment=%s horizon=%s across all folds",
        experiment,
        selection.horizon_key or "binary",
    )

    completed: list[FoldXAIResult] = []
    total_folds = int(config["cv"]["n_folds"])
    for current_fold in range(1, total_folds + 1):
        checkpoint_path = output_dir / "models" / f"carer_fold_{current_fold}_best.pth"
        if not checkpoint_path.exists():
            logger.warning("Skipping fold %s because checkpoint is missing: %s", current_fold, checkpoint_path)
            continue
        result = _run_single_fold_xai(
            config=config,
            config_path=config_path,
            experiment=experiment,
            fold_id=current_fold,
            selection=selection,
        )
        completed.append(result)

    if not completed:
        raise FileNotFoundError(f"No completed folds with checkpoints found for experiment '{experiment}'.")

    aggregate_reports: list[dict] = []
    for result in completed:
        for row in result.local_reports:
            aggregate_reports.append({"fold_id": int(result.fold_id), **row})

    summary = _build_summary(aggregate_reports)
    _write_xai_outputs(
        xai_dir=aggregate_dir,
        local_reports=aggregate_reports,
        summary=summary,
    )
    _write_dataframe(aggregate_dir / "fold_summary.csv", _build_fold_summary_frame(completed))
    _write_aggregate_manifest(
        path=aggregate_dir / "xai_manifest.json",
        experiment=experiment,
        selection=selection,
        fold_results=completed,
    )
    logger.info("Saved aggregate XAI outputs to %s", aggregate_dir)
    return summary


def _run_single_fold_xai(
    config: dict,
    config_path: str,
    experiment: str,
    fold_id: int,
    selection: XAISelection,
) -> FoldXAIResult:
    output_dir = Path(config["paths"]["root_output_dir"]) / experiment
    xai_dir = output_dir / "xai" / f"fold_{int(fold_id)}"
    if selection.horizon_key:
        xai_dir = xai_dir / selection.horizon_key
    if selection.output_tag:
        xai_dir = xai_dir / selection.output_tag
    xai_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(str(xai_dir / "logs"), f"carer_xai_{experiment}_fold_{fold_id}")
    logger.info("Loaded config: %s", config_path)
    logger.info(
        "Running XAI for experiment=%s fold=%s horizon=%s",
        experiment,
        fold_id,
        selection.horizon_key or "binary",
    )

    bundle = load_carer_benchmark_bundle(config)
    multihorizon = is_multihorizon_config(config)
    horizon_keys = resolve_horizon_keys(config) if multihorizon else []
    if multihorizon:
        if bundle.y_masks is None:
            raise ValueError("Multi-horizon CARER XAI requires bundle.y_masks.")
        y = bundle.y_raw.astype(np.float32)
        y_masks = bundle.y_masks.astype(np.float32)
        split_y = y[:, -1].astype(np.int64)
    else:
        positive_labels = resolve_positive_labels(config)
        y = remap_stroke_labels(
            bundle.y_raw,
            resolve_task_num_classes(config, fallback=int(config["model"].get("num_classes", 2))),
            positive_labels=positive_labels,
        )
        y_masks = None
        split_y = y
        _ = _align_meta_with_task_labels(bundle.meta_df, bundle.y_raw, y)

    split = _resolve_fold_split(config, split_y, bundle.groups, fold_id=int(fold_id))
    train_records = _select_records(bundle.records, split.train_idx)
    test_records = _select_records(bundle.records, split.test_idx)

    lab_mean, lab_std, _ = compute_lab_stats(
        train_records,
        bundle.lab_names,
        value_key=bundle.lab_value_key,
    )
    normalize_labs = bundle.lab_value_key != "z_value"

    rationale_map = load_rationale_map(
        resolve_rationales_path(config),
        enabled=bool(config.get("rationale", {}).get("enabled", True)),
        logger=logger,
    )
    from transformers import AutoTokenizer

    tokenizer_kwargs = {}
    if selection.prefer_local_hf_cache:
        tokenizer_kwargs["local_files_only"] = True
    tokenizer = AutoTokenizer.from_pretrained(
        config["model"]["clinical_longformer"],
        **tokenizer_kwargs,
    )
    use_notes = bool(config["model"].get("use_notes", False))
    note_sources = config.get("data", {}).get("note_sources", ["discharge", "radiology"])
    note_char_per_visit = config.get("data", {}).get("note_char_per_visit", 2000)
    note_mode = str(config["model"].get("note_mode", "patient")).strip().lower()

    test_ds = CARERBenchmarkDataset(
        records=test_records,
        labels=y[split.test_idx],
        label_masks=None if y_masks is None else y_masks[split.test_idx],
        meta_idx=split.test_idx,
        icd_codes=bundle.icd_codes,
        include_icd_other_bucket=bundle.include_icd_other_bucket,
        lab_names=bundle.lab_names,
        rationale_map=rationale_map,
        max_visits=bundle.max_visits,
        use_rationale=bool(config.get("rationale", {}).get("enabled", True)),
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
    collate_fn = make_collate(
        tokenizer,
        max_reason_len=int(config["training"].get("max_reason_tokens", 2048)),
        use_notes=use_notes,
        max_note_len=int(config["training"].get("max_note_tokens", 1536)),
        note_mode=note_mode,
    )

    model = build_carer_model(
        config=config,
        num_icd_codes=len(bundle.icd_codes) + int(bundle.include_icd_other_bucket),
        num_lab_items=len(bundle.lab_names),
        demo_input_dim=1 + 2 + len(CANONICAL_RACE_CATEGORIES),
        output_dim=len(horizon_keys) if multihorizon else None,
    )
    checkpoint_path = output_dir / "models" / f"carer_fold_{int(fold_id)}_best.pth"
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model"])

    pred_path = output_dir / "predictions" / f"preds_fold_{int(fold_id)}.csv"
    pred_df = pd.read_csv(pred_path) if pred_path.exists() else None
    candidate_selection = _select_candidate_indices(
        dataset=test_ds,
        pred_df=pred_df,
        selection=selection,
    )
    operating_context = candidate_selection.operating_context
    logger.info(
        "XAI threshold strategy=%s threshold=%.8f | selected %s sample(s).",
        operating_context.get("strategy"),
        float(operating_context.get("threshold", 0.5)),
        len(candidate_selection.local_indices),
    )

    analyzer = CARERXAIAnalyzer(
        model=model,
        tokenizer=tokenizer,
        config=config,
        note_mode=note_mode,
        selection=selection,
        logger=logger,
        decision_threshold=float(operating_context.get("threshold", 0.5)),
        operating_context=operating_context,
    )

    local_reports = []
    for local_idx in candidate_selection.local_indices:
        sample = test_ds[int(local_idx)]
        batch = collate_fn([sample])
        record = test_ds.records[int(local_idx)]
        report = analyzer.explain_sample(batch=batch, record=record, meta_idx=int(sample["idx"].item()))
        local_reports.append(report)

    summary = _build_summary(local_reports, operating_context=operating_context)
    _write_xai_outputs(
        xai_dir=xai_dir,
        local_reports=local_reports,
        summary=summary,
        selected_cases=candidate_selection.selected_cases,
    )
    _write_manifest(
        path=xai_dir / "xai_manifest.json",
        experiment=experiment,
        fold_id=int(fold_id),
        selection=selection,
        checkpoint_path=str(checkpoint_path),
    )
    logger.info("Saved XAI outputs to %s", xai_dir)
    return FoldXAIResult(
        fold_id=int(fold_id),
        xai_dir=xai_dir,
        checkpoint_path=str(checkpoint_path),
        local_reports=local_reports,
        summary=summary,
    )


class CARERXAIAnalyzer:
    def __init__(
        self,
        model,
        tokenizer,
        config: dict,
        note_mode: str,
        selection: XAISelection,
        logger,
        decision_threshold: float = 0.5,
        operating_context: dict | None = None,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.config = config
        self.note_mode = note_mode
        self.selection = selection
        self.logger = logger
        self.decision_threshold = float(decision_threshold)
        self.operating_context = dict(operating_context or {})
        self.model_type = str(config.get("model", {}).get("type", "carer")).strip().lower()
        self.use_rationale = bool(config.get("rationale", {}).get("enabled", True))
        self.multihorizon = is_multihorizon_config(config)
        self.horizon_keys = resolve_horizon_keys(config) if self.multihorizon else []
        self.horizon_key = selection.horizon_key
        self.horizon_index = selection.horizon_index
        requested_device = str(config["training"].get("device", "cuda")).lower()
        if requested_device == "cuda" and torch.cuda.is_available():
            self.device = torch.device("cuda")
        else:
            self.device = torch.device("cpu")
        self.model.to(self.device)
        self.model.eval()
        self.dummy_reason = tokenizer(
            [DUMMY_RATIONALE],
            padding=True,
            truncation=True,
            max_length=int(config["training"].get("max_reason_tokens", 2048)),
            return_tensors="pt",
        )

    @torch.no_grad()
    def explain_sample(self, batch: dict, record: dict, meta_idx: int) -> dict:
        batch = self._move_batch(batch)
        full_prob, full_out = self._forward_prob(batch, return_explanations=True)
        y_true, target_mask = self._target_for_horizon(batch)
        y_pred = int(full_prob >= self.decision_threshold)
        y_pred_at_0_5 = int(full_prob >= 0.5)

        modality = self._compute_modality_ablation(batch, full_prob)
        structured_groups = self._compute_structured_group_ablation(batch, full_prob)
        visit_ablation = (
            self._compute_visit_ablation(batch, full_prob)
            if self.selection.enable_visit_ablation
            else []
        )

        explanation = {
            "idx": int(meta_idx),
            "patient_id": int(record["patient_id"]),
            "label_visit_id": int(record.get("label_visit", {}).get("visit_id", -1) or -1),
            "y_true": y_true,
            "y_pred": y_pred,
            "y_pred_at_0_5": y_pred_at_0_5,
            "decision_threshold": float(self.decision_threshold),
            "prediction_bucket": _prediction_bucket(y_true, y_pred),
            "target_mask": int(target_mask),
            "horizon_key": self.horizon_key or "binary",
            "horizon_index": None if self.horizon_index is None else int(self.horizon_index),
            "pred_prob_stroke": float(full_prob),
            "pred_prob_horizon": float(full_prob),
            "risk_by_horizon": self._risk_by_horizon(full_out),
            "hard_negative_tags": self._extract_hard_negative_tags(batch, record),
            "history_length": int(len(record.get("__input_visits_truncated__", record.get("input_visits", [])))),
            "modality_ablation": modality,
            "structured_group_ablation": structured_groups,
            "visit_ablation": visit_ablation,
            "visit_attention": self._extract_visit_attention(full_out, batch),
            "top_note_tokens": self._extract_top_note_tokens(full_out, batch),
            "top_reason_tokens": self._extract_top_reason_tokens(full_out, batch),
            "model_extras": self._extract_model_extras(full_out, batch),
            "visit_summaries": self._build_visit_summaries(record, full_out, visit_ablation),
        }
        return explanation

    def _move_batch(self, batch: dict) -> dict:
        return {
            key: value.to(self.device) if isinstance(value, torch.Tensor) else value
            for key, value in batch.items()
        }

    def _clone_batch(self, batch: dict) -> dict:
        out = {}
        for key, value in batch.items():
            if isinstance(value, torch.Tensor):
                out[key] = value.clone()
            else:
                out[key] = deepcopy(value)
        return out

    @torch.no_grad()
    def _forward_prob(self, batch: dict, return_explanations: bool = False) -> tuple[float, dict]:
        out = self.model(batch, return_explanations=return_explanations)
        scores = out.get("probabilities")
        if scores is None:
            scores = torch.sigmoid(out["logits"])
        prob = self._score_for_horizon(scores)
        return prob, out

    def _score_for_horizon(self, scores: torch.Tensor) -> float:
        scores = scores.detach()
        if scores.dim() == 0:
            return float(scores.item())
        row = scores[0]
        if row.dim() == 0:
            return float(row.item())
        if self.horizon_index is not None:
            return float(row[int(self.horizon_index)].item())
        if row.numel() == 2 and not self.multihorizon:
            return float(row[1].item())
        return float(row.reshape(-1)[0].item())

    def _target_for_horizon(self, batch: dict) -> tuple[int, int]:
        targets = batch["targets"]
        masks = batch.get("target_masks")
        if self.horizon_index is not None and targets.dim() >= 2:
            h = int(self.horizon_index)
            y_true = int(targets[0, h].item())
            target_mask = int(masks[0, h].item()) if masks is not None and masks.dim() >= 2 else 1
            return y_true, target_mask
        y_true = int(targets.view(-1)[0].item())
        target_mask = int(masks.view(-1)[0].item()) if masks is not None else 1
        return y_true, target_mask

    def _risk_by_horizon(self, out: dict) -> dict[str, float]:
        if not self.multihorizon:
            return {}
        scores = out.get("probabilities")
        if scores is None:
            scores = torch.sigmoid(out["logits"])
        if scores.dim() < 2:
            return {}
        row = scores[0].detach().cpu().view(-1).numpy().astype(float)
        return {key: float(row[i]) for i, key in enumerate(self.horizon_keys[: len(row)])}

    def _extract_hard_negative_tags(self, batch: dict, record: dict) -> dict[str, bool]:
        tags = record.get("hard_negative_tags", {}) or {}
        out = {name: bool(tags.get(name, False)) for name in HARD_NEGATIVE_TAG_NAMES}
        tensor = batch.get("hard_negative_tags")
        if tensor is not None and tensor.numel() >= len(HARD_NEGATIVE_TAG_NAMES):
            values = tensor[0].detach().cpu().view(-1).tolist()
            out.update({name: bool(values[i] >= 0.5) for i, name in enumerate(HARD_NEGATIVE_TAG_NAMES)})
        return out

    def _compute_modality_ablation(self, batch: dict, full_prob: float) -> dict:
        ablations = {}
        for name in ("structured", "notes", "rationale"):
            ablated = self._ablate_batch(batch, name)
            if ablated is None:
                continue
            prob, _ = self._forward_prob(ablated, return_explanations=False)
            delta = full_prob - prob
            ablations[name] = {
                "ablate_prob": float(prob),
                "delta": float(delta),
            }
        shares = _normalize_abs_shares({k: v["delta"] for k, v in ablations.items()})
        for key, share in shares.items():
            ablations[key]["abs_share"] = float(share)
        return ablations

    def _compute_structured_group_ablation(self, batch: dict, full_prob: float) -> dict:
        ablations = {}
        for name in ("icd", "labs", "demo", "time"):
            ablated = self._ablate_batch(batch, name)
            prob, _ = self._forward_prob(ablated, return_explanations=False)
            delta = full_prob - prob
            ablations[name] = {
                "ablate_prob": float(prob),
                "delta": float(delta),
            }
        shares = _normalize_abs_shares({k: v["delta"] for k, v in ablations.items()})
        for key, share in shares.items():
            ablations[key]["abs_share"] = float(share)
        return ablations

    def _compute_visit_ablation(self, batch: dict, full_prob: float) -> list[dict]:
        visit_mask = batch["visit_mask"][0].bool()
        num_visits = int(visit_mask.sum().item())
        deltas = []
        for visit_idx in range(num_visits):
            ablated = self._clone_batch(batch)
            # Keep the visit slot active and blank its contents instead of masking it out.
            # This avoids an all-masked sequence for single-visit histories, which breaks
            # the Transformer encoder used by CARER/HiTANet-style backbones.
            ablated["icd_seq"][:, visit_idx, :] = 0.0
            ablated["lab_seq"][:, visit_idx, :] = 0.0
            ablated["lab_mask"][:, visit_idx, :] = 0.0
            ablated["time_intervals"][:, visit_idx, :] = 0.0
            ablated["elapsed_time"][:, visit_idx, :] = 0.0
            if "note_mask" in ablated and ablated["note_mask"].dim() == 3:
                ablated["note_mask"][:, visit_idx, :] = 0
            prob, _ = self._forward_prob(ablated, return_explanations=False)
            deltas.append(
                {
                    "visit_index": int(visit_idx + 1),
                    "ablate_prob": float(prob),
                    "delta": float(full_prob - prob),
                }
            )
        shares = _normalize_abs_shares({str(item["visit_index"]): item["delta"] for item in deltas})
        for item in deltas:
            item["abs_share"] = float(shares.get(str(item["visit_index"]), 0.0))
        return deltas

    def _ablate_batch(self, batch: dict, name: str) -> dict | None:
        ablated = self._clone_batch(batch)
        if name == "structured":
            ablated["icd_seq"].zero_()
            ablated["lab_seq"].zero_()
            ablated["lab_mask"].zero_()
            ablated["demo"].zero_()
            ablated["time_intervals"].zero_()
            ablated["elapsed_time"].zero_()
            return ablated
        if name == "notes":
            if "note_mask" not in ablated:
                return None
            ablated["note_mask"].zero_()
            return ablated
        if name == "rationale":
            if not self.use_rationale or "reason_ids" not in ablated:
                return None
            batch_size = int(ablated["reason_ids"].shape[0])
            ablated["reason_ids"] = self.dummy_reason["input_ids"].to(self.device).repeat(batch_size, 1)
            ablated["reason_mask"] = self.dummy_reason["attention_mask"].to(self.device).repeat(batch_size, 1)
            return ablated
        if name == "icd":
            ablated["icd_seq"].zero_()
            return ablated
        if name == "labs":
            ablated["lab_seq"].zero_()
            ablated["lab_mask"].zero_()
            return ablated
        if name == "demo":
            ablated["demo"].zero_()
            return ablated
        if name == "time":
            ablated["time_intervals"].zero_()
            ablated["elapsed_time"].zero_()
            return ablated
        raise ValueError(f"Unsupported ablation target: {name}")

    def _slice_visit_values(self, value: torch.Tensor, num_visits: int) -> np.ndarray:
        row = value[0].detach()
        if row.dim() == 2:
            if self.horizon_index is not None and int(self.horizon_index) < row.size(0):
                row = row[int(self.horizon_index)]
            else:
                row = row.mean(dim=0)
        elif row.dim() > 2:
            row = row.reshape(-1, row.size(-1))[0]
        return row[:num_visits].detach().cpu().numpy().astype(float)

    def _slice_gate_values(self, value: torch.Tensor) -> list[float]:
        row = value[0].detach()
        if row.dim() == 2:
            if self.horizon_index is not None and int(self.horizon_index) < row.size(0):
                row = row[int(self.horizon_index)]
            else:
                row = row.mean(dim=0)
        elif row.dim() > 2:
            row = row.reshape(-1, row.size(-1))[0]
        return [float(v) for v in row.detach().cpu().view(-1).tolist()]

    def _scalar_horizon_value(self, value: torch.Tensor) -> float:
        row = value[0].detach().view(-1)
        if self.horizon_index is not None and int(self.horizon_index) < row.numel():
            return float(row[int(self.horizon_index)].item())
        return float(row[0].item())

    def _visit_weights(self, out: dict, num_visits: int) -> np.ndarray:
        fused = out.get("visit_attention_fused")
        if fused is not None:
            return self._slice_visit_values(fused, num_visits)
        return np.ones((num_visits,), dtype=np.float32) / max(num_visits, 1)

    def _extract_visit_attention(self, out: dict, batch: dict) -> dict | None:
        if not any(name in out for name in ("visit_attention_fused", "visit_attention_local", "visit_attention_global")):
            return None
        visit_mask = batch["visit_mask"][0].bool().cpu().numpy()
        num_visits = int(visit_mask.sum())
        result: dict[str, object] = {}
        tensor_map = {
            "local": out.get("visit_attention_local"),
            "global": out.get("visit_attention_global"),
            "fused": out.get("visit_attention_fused"),
        }
        for key, value in tensor_map.items():
            if value is not None:
                result[key] = self._slice_visit_values(value, num_visits).tolist()

        stream_gate = out.get("stream_gate")
        if stream_gate is not None:
            gate_values = self._slice_gate_values(stream_gate)
            result["gate_values"] = gate_values
            if len(gate_values) >= 3:
                result["gate_chronic"] = gate_values[0]
                result["gate_acute"] = gate_values[1]
                result["gate_historical"] = gate_values[2]
            return result

        evidence_gate = out.get("evidence_gate")
        if evidence_gate is not None:
            persistent = self._scalar_horizon_value(evidence_gate)
            result["gate_values"] = [float(1.0 - persistent), float(persistent)]
            result["gate_local"] = float(1.0 - persistent)
            result["gate_global"] = float(persistent)
            return result

        gate = out.get("visit_attention_gate")
        if gate is not None:
            gate_values = self._slice_gate_values(gate)
            result["gate_values"] = gate_values
            if self.model_type == "chrono_concept_carer" and len(gate_values) >= 2:
                result["gate_global"] = float(gate_values[0])
                result["gate_local"] = float(gate_values[1])
            elif len(gate_values) >= 2:
                result["gate_local"] = float(gate_values[0])
                result["gate_global"] = float(gate_values[1])
        return result

    def _extract_top_note_tokens(self, out: dict, batch: dict) -> list[dict]:
        note_attention = out.get("note_attention")
        if note_attention is None or "note_ids" not in batch or "note_mask" not in batch:
            return []

        if batch["note_ids"].dim() == 2:
            return _top_tokens_from_sequence(
                token_ids=batch["note_ids"][0].detach().cpu().tolist(),
                token_mask=batch["note_mask"][0].detach().cpu().tolist(),
                weights=note_attention[0].detach().cpu().tolist(),
                tokenizer=self.tokenizer,
                top_k=self.selection.top_k_tokens,
            )

        visit_mask = batch["visit_mask"][0].bool()
        num_visits = int(visit_mask.sum().item())
        visit_weights = self._visit_weights(out, num_visits)
        entries: list[dict] = []
        for visit_idx in range(num_visits):
            ids = batch["note_ids"][0, visit_idx].detach().cpu().tolist()
            mask = batch["note_mask"][0, visit_idx].detach().cpu().tolist()
            weights = note_attention[0, visit_idx].detach().cpu().numpy() * float(visit_weights[visit_idx])
            entries.extend(
                _top_tokens_from_sequence(
                    token_ids=ids,
                    token_mask=mask,
                    weights=weights.tolist(),
                    tokenizer=self.tokenizer,
                    top_k=self.selection.top_k_tokens,
                    visit_index=visit_idx + 1,
                )
            )
        entries.sort(key=lambda item: item["weight"], reverse=True)
        return entries[: self.selection.top_k_tokens]

    def _extract_top_reason_tokens(self, out: dict, batch: dict) -> list[dict]:
        reason_attention = out.get("reason_attention")
        if reason_attention is None:
            return []

        if reason_attention.dim() == 2:
            weights = reason_attention[0].detach().cpu().tolist()
        else:
            visit_mask = batch["visit_mask"][0].bool()
            num_visits = int(visit_mask.sum().item())
            visit_weights = self._visit_weights(out, num_visits)
            weights = (
                reason_attention[0, :num_visits].detach().cpu().numpy() * visit_weights[:, None]
            ).sum(axis=0).tolist()

        return _top_tokens_from_sequence(
            token_ids=batch["reason_ids"][0].detach().cpu().tolist(),
            token_mask=batch["reason_mask"][0].detach().cpu().tolist(),
            weights=weights,
            tokenizer=self.tokenizer,
            top_k=self.selection.top_k_tokens,
        )

    def _extract_model_extras(self, out: dict, batch: dict) -> dict:
        extras: dict[str, object] = {}

        concept_probs = out.get("patient_concept_probs")
        concept_names = out.get("concept_names")
        if concept_probs is not None and concept_names is not None:
            probs = concept_probs[0].detach().cpu().numpy().astype(float)
            ranked = sorted(
                zip([str(name) for name in concept_names], probs.tolist()),
                key=lambda item: item[1],
                reverse=True,
            )
            extras["top_patient_concepts"] = [
                {"concept": name, "probability": float(prob)}
                for name, prob in ranked[:10]
            ]

        stream_gate = out.get("stream_gate")
        if stream_gate is not None:
            values = self._slice_gate_values(stream_gate)
            if len(values) >= 3:
                extras["chronic_share"] = values[0]
                extras["acute_share"] = values[1]
                extras["historical_share"] = values[2]
            if self.multihorizon and stream_gate.dim() == 3:
                gates = stream_gate[0].detach().cpu().numpy().astype(float)
                extras["stream_gate_by_horizon"] = {
                    key: {
                        "chronic": float(gates[i, 0]),
                        "acute": float(gates[i, 1]),
                        "historical": float(gates[i, 2]),
                    }
                    for i, key in enumerate(self.horizon_keys[: gates.shape[0]])
                }

        evidence_gate = out.get("evidence_gate")
        if evidence_gate is not None:
            persistent = self._scalar_horizon_value(evidence_gate)
            extras["persistent_share"] = persistent
            extras["episodic_share"] = float(1.0 - persistent)
            if self.multihorizon and evidence_gate.dim() == 2:
                row = evidence_gate[0].detach().cpu().view(-1).numpy().astype(float)
                extras["persistent_share_by_horizon"] = {
                    key: float(row[i]) for i, key in enumerate(self.horizon_keys[: len(row)])
                }

        visit_gate = out.get("visit_attention_gate")
        if visit_gate is not None and stream_gate is None and evidence_gate is None:
            values = self._slice_gate_values(visit_gate)
            if self.model_type == "chrono_concept_carer" and len(values) >= 2:
                extras["chronic_share"] = values[0]
                extras["acute_share"] = values[1]
            elif len(values) >= 2:
                extras["local_or_episodic_share"] = values[0]
                extras["global_or_persistent_share"] = values[1]

        visit_mask = batch["visit_mask"][0].bool()
        num_visits = int(visit_mask.sum().item())
        for tensor_name in ("persistent_attention", "episodic_attention", "attention_chronic", "attention_acute", "attention_historical"):
            value = out.get(tensor_name)
            if value is not None:
                extras[tensor_name] = self._slice_visit_values(value, num_visits).tolist()

        return extras


    def _build_visit_summaries(self, record: dict, out: dict, visit_ablation: list[dict]) -> list[dict]:
        visits = list(record.get("__input_visits_truncated__", record.get("input_visits", [])))
        num_visits = len(visits)
        ablation_map = {item["visit_index"]: item for item in visit_ablation}
        attention = self._extract_visit_attention(out, {
            "visit_mask": torch.tensor([[True] * num_visits], dtype=torch.bool)
        }) if "visit_attention_fused" in out else None

        visit_concept_probs = out.get("visit_concept_probs")
        concept_names = out.get("concept_names")

        summaries = []
        for idx, visit in enumerate(visits, start=1):
            diagnoses = []
            for item in visit.get("diagnoses_icd", [])[:5]:
                name = str(item.get("name") or item.get("long_title") or item.get("code") or "").strip()
                if name:
                    diagnoses.append(name)
            summary = {
                "visit_index": idx,
                "visit_id": int(visit.get("visit_id", -1) or -1),
                "admit_time": visit.get("admit_time"),
                "num_diagnoses": int(len(visit.get("diagnoses_icd", []))),
                "num_labs": int(len(visit.get("labs", []))),
                "has_note": bool((visit.get("notes", {}) or {}).get("discharge") or (visit.get("notes", {}) or {}).get("radiology")),
                "top_diagnoses": diagnoses,
            }
            if attention is not None:
                if "local" in attention and idx - 1 < len(attention["local"]):
                    summary["attention_local"] = float(attention["local"][idx - 1])
                if "global" in attention and idx - 1 < len(attention["global"]):
                    summary["attention_global"] = float(attention["global"][idx - 1])
                if "fused" in attention and idx - 1 < len(attention["fused"]):
                    summary["attention_fused"] = float(attention["fused"][idx - 1])
            if visit_concept_probs is not None and concept_names is not None:
                probs = visit_concept_probs[0, idx - 1].detach().cpu().numpy().astype(float)
                ranked = sorted(
                    zip([str(name) for name in concept_names], probs.tolist()),
                    key=lambda item: item[1],
                    reverse=True,
                )
                summary["top_concepts"] = [
                    {"concept": name, "probability": float(prob)}
                    for name, prob in ranked[:5]
                ]
            if idx in ablation_map:
                summary["visit_ablation_delta"] = float(ablation_map[idx]["delta"])
                summary["visit_ablation_abs_share"] = float(ablation_map[idx]["abs_share"])
            summaries.append(summary)
        return summaries


def _align_meta_with_task_labels(meta_df, y_raw, y_task):
    meta = meta_df.copy()
    meta.sort_values("idx", inplace=True)
    meta.reset_index(drop=True, inplace=True)
    idx_array = meta["idx"].to_numpy(dtype=np.int64)
    meta["stroke_label_raw"] = np.asarray(y_raw, dtype=np.int64)[idx_array]
    meta["stroke_label"] = np.asarray(y_task, dtype=np.int64)[idx_array]
    return meta


def _resolve_fold_split(config: dict, y: np.ndarray, groups: np.ndarray, fold_id: int):
    for fold in iter_grouped_cv_splits(
        y=y,
        groups=groups,
        n_folds=int(config["cv"]["n_folds"]),
        val_ratio=float(config["cv"].get("val_ratio", 0.1)),
        random_state=int(config["cv"]["random_state"]),
        strategy=str(config["cv"].get("strategy", "grouped")),
        split_path=config["cv"].get("split_path"),
    ):
        if int(fold.fold_id) == int(fold_id):
            return fold
    raise ValueError(f"Fold {fold_id} not found in CV splits.")


def _select_records(records: list[dict], indices: np.ndarray) -> list[dict]:
    return [records[int(i)] for i in np.asarray(indices, dtype=np.int64)]


def _select_candidate_indices(
    dataset: CARERBenchmarkDataset,
    pred_df: pd.DataFrame | None,
    selection: XAISelection,
) -> CandidateSelectionResult:
    meta_to_local = {
        int(meta_idx): int(local_idx)
        for local_idx, meta_idx in enumerate(dataset.meta_idx.tolist())
    }
    operating_context = _resolve_operating_context(pred_df, selection)
    threshold = float(operating_context.get("threshold", 0.5))

    prepared_df = None
    if pred_df is not None:
        prepared_df = _prepare_prediction_frame(
            pred_df=pred_df,
            meta_idx_values=list(meta_to_local.keys()),
            threshold=threshold,
            selection=selection,
        )

    if selection.sample_idx is not None:
        local_idx = meta_to_local.get(int(selection.sample_idx))
        selected = _select_case_rows(prepared_df, idx=int(selection.sample_idx))
        return CandidateSelectionResult(
            local_indices=[] if local_idx is None else [local_idx],
            selected_cases=selected,
            operating_context=operating_context,
        )

    if selection.patient_id is not None:
        matching = []
        for local_idx, record in enumerate(dataset.records):
            if int(record.get("patient_id", -1) or -1) == int(selection.patient_id):
                matching.append(local_idx)
        selected = _select_case_rows(prepared_df, patient_id=int(selection.patient_id))
        return CandidateSelectionResult(
            local_indices=matching[:1],
            selected_cases=selected,
            operating_context=operating_context,
        )

    if prepared_df is None:
        indices = list(range(len(dataset)))
        if selection.max_samples > 0:
            indices = indices[: selection.max_samples]
        return CandidateSelectionResult(
            local_indices=indices,
            selected_cases=pd.DataFrame({"local_idx": indices}),
            operating_context=operating_context,
        )

    df = prepared_df.copy()
    sel = str(selection.selection).lower().strip()
    if sel == "tp":
        df = df[df["prediction_bucket"] == "tp"].sort_values("prob_1", ascending=False)
    elif sel == "fp":
        df = df[df["prediction_bucket"] == "fp"].sort_values("prob_1", ascending=False)
    elif sel == "fn":
        df = df[df["prediction_bucket"] == "fn"].sort_values("prob_1", ascending=True)
    elif sel == "tn":
        df = df[df["prediction_bucket"] == "tn"].sort_values("prob_1", ascending=True)
    elif sel in {"error", "errors", "wrong"}:
        df = df[df["xai_correct"] == 0].sort_values(
            ["abs_threshold_margin", "prob_1"], ascending=[False, False]
        )
    elif sel in {"high_conf_error", "high_conf_errors", "confident_errors"}:
        df = df[df["xai_correct"] == 0].sort_values(
            ["abs_threshold_margin", "prob_1"], ascending=[False, False]
        )
    elif sel in {"hard_negative_fp", "hard_negative_false_positive"}:
        hard_mask = _hard_negative_prediction_mask(df)
        df = df[hard_mask & (df["prediction_bucket"] == "fp")].sort_values("prob_1", ascending=False)
    elif sel in {"hard_negative_top_risk", "hard_negative"}:
        hard_mask = _hard_negative_prediction_mask(df)
        df = df[hard_mask].sort_values("prob_1", ascending=False)
    elif sel in {"borderline", "near_threshold"}:
        df = df.sort_values(["abs_threshold_margin", "prob_1"], ascending=[True, False])
    else:
        # For imbalanced stroke XAI, limited "all" samples should be clinically useful:
        # explain the highest-risk patients instead of the easiest all-negative calls.
        df = df.sort_values("prob_1", ascending=False)

    if selection.max_samples > 0:
        df = df.head(selection.max_samples)

    df = df.copy()
    df["local_idx"] = df["idx"].map(lambda value: meta_to_local.get(int(value)))
    df = df[df["local_idx"].notna()].copy()
    df["local_idx"] = df["local_idx"].astype(int)
    local_indices = df["local_idx"].astype(int).tolist()
    return CandidateSelectionResult(
        local_indices=local_indices,
        selected_cases=df,
        operating_context=operating_context,
    )


def _select_case_rows(
    prepared_df: pd.DataFrame | None,
    idx: int | None = None,
    patient_id: int | None = None,
) -> pd.DataFrame:
    if prepared_df is None:
        return pd.DataFrame()
    df = prepared_df
    if idx is not None:
        return df[df["idx"] == int(idx)].copy()
    if patient_id is not None and "patient_id" in df.columns:
        return df[df["patient_id"] == int(patient_id)].copy()
    return pd.DataFrame()


def _resolve_operating_context(
    pred_df: pd.DataFrame | None,
    selection: XAISelection,
) -> dict:
    strategy = str(selection.threshold_strategy or "fixed").lower().strip()
    fixed_threshold = 0.5 if selection.decision_threshold is None else float(selection.decision_threshold)
    threshold = fixed_threshold
    note = "fixed threshold"
    canonical = None

    if pred_df is not None and not pred_df.empty:
        canonical = _canonical_prediction_frame(pred_df, selection=selection)
        canonical = canonical[canonical["xai_observed"] > 0].copy()
        if not canonical.empty:
            y_true = canonical["y_true"].to_numpy(dtype=np.int64)
            scores = canonical["prob_1"].to_numpy(dtype=np.float64)
            if strategy in {"fixed", "threshold"}:
                threshold = fixed_threshold
            elif strategy in {"fpr", "target_fpr"}:
                threshold = _threshold_for_target_fpr(y_true, scores, float(selection.target_fpr))
                note = "threshold chosen on observed rows of the prediction file to stay under target FPR"
            elif strategy in {"top_pct", "top_percent", "top_risk"}:
                threshold = _threshold_for_top_fraction(scores, float(selection.top_risk_fraction))
                note = "threshold chosen on observed rows of the prediction file by top-risk fraction"
            else:
                raise ValueError(
                    f"Unsupported XAI threshold_strategy='{selection.threshold_strategy}'. "
                    "Choose from fixed, fpr, top_pct."
                )

    context = {
        "strategy": strategy,
        "threshold": float(threshold),
        "fixed_threshold": float(fixed_threshold),
        "target_fpr": float(selection.target_fpr),
        "top_risk_fraction": float(selection.top_risk_fraction),
        "horizon_key": selection.horizon_key or "binary",
        "horizon_index": selection.horizon_index,
        "note": note,
    }
    if canonical is not None and not canonical.empty:
        context.update(_binary_metrics_at_threshold(canonical, float(threshold)))
    return context


def _threshold_for_target_fpr(
    y_true: np.ndarray | None,
    scores: np.ndarray,
    target_fpr: float,
) -> float:
    if y_true is None or scores.size == 0:
        return 0.5
    y_true = np.asarray(y_true, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    n_neg = int((y_true == 0).sum())
    if n_neg == 0:
        return float(np.min(scores))

    order = np.argsort(-scores)
    sorted_scores = scores[order]
    sorted_y = y_true[order]
    tp = 0
    fp = 0
    best_threshold = float(np.nextafter(float(np.max(scores)), np.inf))
    target_fpr = float(np.clip(target_fpr, 0.0, 1.0))
    pos = 0
    while pos < len(sorted_scores):
        threshold = float(sorted_scores[pos])
        while pos < len(sorted_scores) and float(sorted_scores[pos]) == threshold:
            if int(sorted_y[pos]) == 1:
                tp += 1
            else:
                fp += 1
            pos += 1
        fpr = fp / float(n_neg)
        if fpr <= target_fpr:
            best_threshold = threshold
        else:
            break
    return float(best_threshold)


def _threshold_for_top_fraction(scores: np.ndarray, top_fraction: float) -> float:
    scores = np.asarray(scores, dtype=np.float64)
    if scores.size == 0:
        return 0.5
    fraction = float(np.clip(top_fraction, 1.0 / float(scores.size), 1.0))
    k = int(np.ceil(scores.size * fraction))
    k = min(max(k, 1), scores.size)
    sorted_scores = np.sort(scores)[::-1]
    return float(sorted_scores[k - 1])


def _binary_metrics_at_threshold(pred_df: pd.DataFrame, threshold: float) -> dict:
    df = pred_df[pred_df.get("xai_observed", 1) > 0].copy()
    y_true = df["y_true"].to_numpy(dtype=np.int64)
    scores = df["prob_1"].to_numpy(dtype=np.float64)
    y_pred = (scores >= float(threshold)).astype(np.int64)
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    precision = tp / float(tp + fp) if (tp + fp) else 0.0
    recall = tp / float(tp + fn) if (tp + fn) else 0.0
    fpr = fp / float(fp + tn) if (fp + tn) else 0.0
    return {
        "n_samples": int(len(df)),
        "prevalence": float((y_true == 1).mean()) if len(y_true) else 0.0,
        "predicted_positive_rate": float(y_pred.mean()) if len(y_pred) else 0.0,
        "positive_precision": float(precision),
        "positive_recall": float(recall),
        "false_positive_rate": float(fpr),
        "TP": tp,
        "FP": fp,
        "TN": tn,
        "FN": fn,
    }


def _prediction_columns_for_horizon(pred_df: pd.DataFrame, horizon_key: str | None) -> tuple[str, str, str | None]:
    if horizon_key and f"prob_{horizon_key}" in pred_df.columns:
        prob_col = f"prob_{horizon_key}"
        label_candidates = [f"y_true_{horizon_key}", f"label_{horizon_key}", f"stroke_label_{horizon_key}"]
        mask_candidates = [
            f"mask_{horizon_key}",
            f"mask_{horizon_key}_x",
            f"stroke_mask_{horizon_key}",
            f"label_mask_{horizon_key}",
        ]
    else:
        prob_col = "prob_1"
        label_candidates = ["y_true", "label", "stroke_label"]
        mask_candidates = ["mask", "target_mask", "label_mask"]
    label_col = next((col for col in label_candidates if col in pred_df.columns), None)
    mask_col = next((col for col in mask_candidates if col in pred_df.columns), None)
    missing = []
    if prob_col not in pred_df.columns:
        missing.append(prob_col)
    if label_col is None:
        missing.append("/".join(label_candidates))
    if missing:
        raise ValueError(f"Prediction file is missing required XAI columns for horizon={horizon_key}: {missing}")
    return prob_col, label_col, mask_col


def _canonical_prediction_frame(pred_df: pd.DataFrame, selection: XAISelection) -> pd.DataFrame:
    prob_col, label_col, mask_col = _prediction_columns_for_horizon(pred_df, selection.horizon_key)
    df = pred_df.copy()
    df["idx"] = df["idx"].astype(np.int64)
    df["xai_horizon_key"] = selection.horizon_key or "binary"
    df["xai_horizon_index"] = -1 if selection.horizon_index is None else int(selection.horizon_index)
    df["y_true"] = df[label_col].astype(np.int64)
    df["prob_1"] = df[prob_col].astype(float)
    df["xai_source_prob_col"] = prob_col
    df["xai_source_label_col"] = label_col
    if mask_col is not None:
        df["xai_observed"] = df[mask_col].astype(int)
        df["xai_source_mask_col"] = mask_col
    else:
        df["xai_observed"] = 1
        df["xai_source_mask_col"] = None
    return df


def _prepare_prediction_frame(
    pred_df: pd.DataFrame,
    meta_idx_values: list[int],
    threshold: float,
    selection: XAISelection,
) -> pd.DataFrame:
    df = _canonical_prediction_frame(pred_df, selection=selection)
    df = df[df["idx"].isin(meta_idx_values)].copy()
    df = df[df["xai_observed"] > 0].copy()
    df["xai_y_pred"] = (df["prob_1"] >= float(threshold)).astype(np.int64)
    df["xai_correct"] = (df["y_true"] == df["xai_y_pred"]).astype(np.int64)
    df["prediction_bucket"] = [
        _prediction_bucket(y_true, y_pred)
        for y_true, y_pred in zip(df["y_true"].tolist(), df["xai_y_pred"].tolist())
    ]
    df["threshold"] = float(threshold)
    df["threshold_margin"] = df["prob_1"] - float(threshold)
    df["abs_threshold_margin"] = df["threshold_margin"].abs()
    df["score_rank_desc"] = df["prob_1"].rank(method="first", ascending=False).astype(int)
    df["score_percentile_top"] = df["score_rank_desc"] / float(max(len(df), 1))
    return df


def _hard_negative_prediction_mask(df: pd.DataFrame) -> pd.Series:
    candidate_cols = ["hard_negative_candidate", "tag_hard_negative_candidate"]
    candidate_cols.extend(f"tag_{name}" for name in HARD_NEGATIVE_TAG_NAMES)
    mask = pd.Series(False, index=df.index)
    for col in candidate_cols:
        if col in df.columns:
            mask = mask | df[col].fillna(False).astype(bool)
    return mask


def _prediction_bucket(y_true: int, y_pred: int) -> str:
    y_true = int(y_true)
    y_pred = int(y_pred)
    if y_true == 1 and y_pred == 1:
        return "tp"
    if y_true == 0 and y_pred == 1:
        return "fp"
    if y_true == 1 and y_pred == 0:
        return "fn"
    return "tn"



def _normalize_output_tag(value: str | None) -> str | None:
    if value is None:
        return None
    raw = str(value).strip()
    if not raw:
        return None
    cleaned = "".join(
        ch if (ch.isalnum() or ch in {"-", "_", "."}) else "_"
        for ch in raw
    ).strip("._")
    return cleaned or None

def _normalize_abs_shares(deltas: dict[str, float]) -> dict[str, float]:
    denom = sum(abs(float(value)) for value in deltas.values())
    if denom <= 1e-12:
        return {key: 0.0 for key in deltas}
    return {key: abs(float(value)) / denom for key, value in deltas.items()}


def _top_tokens_from_sequence(
    token_ids: list[int],
    token_mask: list[int],
    weights: list[float],
    tokenizer,
    top_k: int,
    visit_index: int | None = None,
) -> list[dict]:
    tokens = tokenizer.convert_ids_to_tokens(token_ids)
    out = []
    for pos, (token, mask, weight) in enumerate(zip(tokens, token_mask, weights), start=1):
        if not int(mask):
            continue
        if token in tokenizer.all_special_tokens:
            continue
        clean = token.replace("Ġ", "").replace("▁", "").replace("##", "").strip()
        if not clean:
            continue
        token_index = pos - 1
        start = max(0, token_index - 4)
        end = min(len(token_ids), token_index + 5)
        context_ids = [
            token_ids[i]
            for i in range(start, end)
            if i < len(token_mask) and int(token_mask[i])
        ]
        context = tokenizer.decode(
            context_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        ).strip()
        item = {
            "token": clean,
            "weight": float(weight),
            "position": int(pos),
            "context": context,
        }
        if visit_index is not None:
            item["visit_index"] = int(visit_index)
        out.append(item)
    out.sort(key=lambda item: item["weight"], reverse=True)
    return out[:top_k]


def _build_summary(
    local_reports: list[dict],
    operating_context: dict | None = None,
) -> dict:
    summary: dict[str, object] = {
        "num_samples": int(len(local_reports)),
        "operating_context": dict(operating_context or {}),
        "class_breakdown": {},
        "prediction_bucket_breakdown": {},
        "score_summary": {},
        "modality": {},
        "structured_groups": {},
        "visit_position_summary": [],
        "visit_gate_mean": None,
        "stream_gate_mean": {},
        "stream_gate_diagnostics": {},
        "stream_gate_by_horizon_summary": [],
        "hard_negative_tags": {},
        "top_note_tokens": [],
        "top_reason_tokens": [],
        "top_patient_concepts": [],
    }
    if not local_reports:
        return summary

    class_counter = Counter((item["y_true"], item["y_pred"]) for item in local_reports)
    summary["class_breakdown"] = {
        f"y{true}_pred{pred}": int(count) for (true, pred), count in sorted(class_counter.items())
    }
    bucket_counter = Counter(str(item.get("prediction_bucket", "unknown")) for item in local_reports)
    summary["prediction_bucket_breakdown"] = {
        key: int(value) for key, value in sorted(bucket_counter.items())
    }
    scores = [float(item["pred_prob_stroke"]) for item in local_reports]
    summary["score_summary"] = {
        "min": float(np.min(scores)),
        "p25": float(np.quantile(scores, 0.25)),
        "median": float(np.quantile(scores, 0.50)),
        "p75": float(np.quantile(scores, 0.75)),
        "max": float(np.max(scores)),
    }

    summary["modality"] = _aggregate_ablation(local_reports, "modality_ablation")
    summary["structured_groups"] = _aggregate_ablation(local_reports, "structured_group_ablation")

    visit_gate_local = []
    visit_gate_global = []
    visit_rows = defaultdict(lambda: {"visit_index": 0, "count": 0, "fused_mean": [], "local_mean": [], "global_mean": [], "ablation_mean": []})
    note_counter = Counter()
    reason_counter = Counter()
    concept_counter = Counter()
    stream_gate_values = defaultdict(list)

    for item in local_reports:
        visit_attention = item.get("visit_attention") or {}
        if "gate_local" in visit_attention:
            visit_gate_local.append(float(visit_attention["gate_local"]))
            visit_gate_global.append(float(visit_attention["gate_global"]))
        for visit in item.get("visit_summaries", []):
            idx = int(visit["visit_index"])
            row = visit_rows[idx]
            row["visit_index"] = idx
            row["count"] += 1
            if "attention_fused" in visit:
                row["fused_mean"].append(float(visit["attention_fused"]))
            if "attention_local" in visit:
                row["local_mean"].append(float(visit["attention_local"]))
            if "attention_global" in visit:
                row["global_mean"].append(float(visit["attention_global"]))
            if "visit_ablation_delta" in visit:
                row["ablation_mean"].append(float(visit["visit_ablation_delta"]))
        for token_item in item.get("top_note_tokens", []):
            note_counter[token_item["token"]] += float(token_item["weight"])
        for token_item in item.get("top_reason_tokens", []):
            reason_counter[token_item["token"]] += float(token_item["weight"])
        extras = item.get("model_extras") or {}
        for concept_item in extras.get("top_patient_concepts", []):
            concept_counter[concept_item["concept"]] += float(concept_item["probability"])
        for gate_name in (
            "chronic_share",
            "acute_share",
            "historical_share",
            "persistent_share",
            "episodic_share",
            "local_or_episodic_share",
            "global_or_persistent_share",
        ):
            if gate_name in extras:
                stream_gate_values[gate_name].append(float(extras[gate_name]))

    if visit_gate_local:
        summary["visit_gate_mean"] = {
            "local": float(np.mean(visit_gate_local)),
            "global": float(np.mean(visit_gate_global)),
        }
    summary["stream_gate_mean"] = {
        name: {"mean": _safe_mean(values), "std": _safe_std(values), "count": int(len(values))}
        for name, values in sorted(stream_gate_values.items())
    }
    summary["stream_gate_diagnostics"] = _build_stream_gate_diagnostics(local_reports)
    summary["stream_gate_by_horizon_summary"] = _build_stream_gate_by_horizon_summary(local_reports)
    summary["hard_negative_tags"] = _aggregate_hard_negative_tags(local_reports)

    visit_summary = []
    for idx in sorted(visit_rows):
        row = visit_rows[idx]
        visit_summary.append(
            {
                "visit_index": idx,
                "count": int(row["count"]),
                "mean_attention_fused": _safe_mean(row["fused_mean"]),
                "mean_attention_local": _safe_mean(row["local_mean"]),
                "mean_attention_global": _safe_mean(row["global_mean"]),
                "mean_visit_ablation_delta": _safe_mean(row["ablation_mean"]),
            }
        )
    summary["visit_position_summary"] = visit_summary
    summary["top_note_tokens"] = [
        {"token": token, "weight_sum": float(weight)}
        for token, weight in note_counter.most_common(20)
    ]
    summary["top_reason_tokens"] = [
        {"token": token, "weight_sum": float(weight)}
        for token, weight in reason_counter.most_common(20)
    ]
    summary["top_patient_concepts"] = [
        {"concept": concept, "probability_sum": float(weight)}
        for concept, weight in concept_counter.most_common(20)
    ]
    return summary


def _aggregate_hard_negative_tags(local_reports: list[dict]) -> dict:
    rows = {}
    for tag_name in HARD_NEGATIVE_TAG_NAMES:
        selected = [item for item in local_reports if (item.get("hard_negative_tags") or {}).get(tag_name)]
        if not selected:
            rows[tag_name] = {
                "count": 0,
                "mean_score": None,
                "positive_rate": None,
                "fp": 0,
                "fn": 0,
                "tp": 0,
                "tn": 0,
            }
            continue
        buckets = Counter(str(item.get("prediction_bucket", "unknown")) for item in selected)
        rows[tag_name] = {
            "count": int(len(selected)),
            "mean_score": float(np.mean([float(item.get("pred_prob_horizon", item.get("pred_prob_stroke", 0.0))) for item in selected])),
            "positive_rate": float(np.mean([int(item.get("y_true", 0)) for item in selected])),
            "fp": int(buckets.get("fp", 0)),
            "fn": int(buckets.get("fn", 0)),
            "tp": int(buckets.get("tp", 0)),
            "tn": int(buckets.get("tn", 0)),
        }
    return rows



def _gate_entropy(values: list[float]) -> tuple[float, float]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return 0.0, 0.0
    arr = np.clip(arr, 1e-12, 1.0)
    arr = arr / max(float(arr.sum()), 1e-12)
    entropy = float(-(arr * np.log(arr)).sum())
    norm_entropy = entropy / float(np.log(arr.size)) if arr.size > 1 else 0.0
    return entropy, norm_entropy


def _build_stream_gate_diagnostics(local_reports: list[dict]) -> dict:
    specs = [
        (
            "acute_chronic_historical",
            [("chronic", "chronic_share"), ("acute", "acute_share"), ("historical", "historical_share")],
        ),
        ("persistent_episodic", [("persistent", "persistent_share"), ("episodic", "episodic_share")]),
        (
            "local_global",
            [("local_or_episodic", "local_or_episodic_share"), ("global_or_persistent", "global_or_persistent_share")],
        ),
    ]
    for family, spec in specs:
        rows: list[list[float]] = []
        dominant = Counter()
        for item in local_reports:
            extras = item.get("model_extras") or {}
            if not all(key in extras for _, key in spec):
                continue
            values = [float(extras[key]) for _, key in spec]
            if sum(values) <= 0:
                continue
            rows.append(values)
            dominant[spec[int(np.argmax(values))][0]] += 1
        if not rows:
            continue
        arr = np.asarray(rows, dtype=np.float64)
        entropies = [_gate_entropy(row.tolist())[1] for row in arr]
        max_share = arr.max(axis=1)
        out = {
            "stream_family": family,
            "num_samples": int(arr.shape[0]),
            "mean_normalized_entropy": float(np.mean(entropies)),
            "std_normalized_entropy": float(np.std(entropies)),
            "mean_max_share": float(np.mean(max_share)),
            "collapse_rate_0p90": float(np.mean(max_share >= 0.90)),
        }
        for name, _ in spec:
            out[f"dominant_{name}_rate"] = float(dominant.get(name, 0) / max(arr.shape[0], 1))
        return out
    return {}


def _horizon_sort_key(value: object) -> tuple[int, str]:
    text = str(value)
    match = re.search(r"\d+", text)
    if match:
        return int(match.group(0)), text
    return 10**9, text


def _build_stream_gate_by_horizon_summary(local_reports: list[dict]) -> list[dict]:
    stream_values: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    entropy_values: dict[str, list[float]] = defaultdict(list)
    max_values: dict[str, list[float]] = defaultdict(list)
    for item in local_reports:
        extras = item.get("model_extras") or {}
        horizon_gates = extras.get("stream_gate_by_horizon") or {}
        for horizon_key, gates in horizon_gates.items():
            if not isinstance(gates, dict):
                continue
            values = [float(v) for v in gates.values()]
            if not values or sum(values) <= 0:
                continue
            for stream, value in gates.items():
                stream_values[str(horizon_key)][str(stream)].append(float(value))
            entropy_values[str(horizon_key)].append(_gate_entropy(values)[1])
            max_values[str(horizon_key)].append(float(max(values)))

        persistent_by_horizon = extras.get("persistent_share_by_horizon") or {}
        for horizon_key, persistent in persistent_by_horizon.items():
            p_val = float(persistent)
            e_val = float(1.0 - p_val)
            stream_values[str(horizon_key)]["persistent"].append(p_val)
            stream_values[str(horizon_key)]["episodic"].append(e_val)
            entropy_values[str(horizon_key)].append(_gate_entropy([p_val, e_val])[1])
            max_values[str(horizon_key)].append(max(p_val, e_val))

    rows: list[dict] = []
    for horizon_key in sorted(stream_values, key=_horizon_sort_key):
        streams = stream_values[horizon_key]
        means = {stream: _safe_mean(values) for stream, values in sorted(streams.items())}
        valid_means = {key: value for key, value in means.items() if value is not None}
        row = {
            "horizon_key": horizon_key,
            "count": int(max((len(values) for values in streams.values()), default=0)),
            "dominant_stream": max(valid_means.items(), key=lambda item: float(item[1]))[0] if valid_means else None,
            "mean_normalized_entropy": _safe_mean(entropy_values[horizon_key]),
            "collapse_rate_0p90": (
                float(np.mean(np.asarray(max_values[horizon_key], dtype=np.float64) >= 0.90))
                if max_values[horizon_key]
                else None
            ),
        }
        for stream, value in means.items():
            row[f"mean_{stream}"] = value
        rows.append(row)
    return rows

def _aggregate_ablation(local_reports: list[dict], field_name: str) -> dict:
    grouped = defaultdict(lambda: {"delta": [], "abs_share": [], "ablate_prob": []})
    for item in local_reports:
        for name, payload in (item.get(field_name) or {}).items():
            grouped[name]["delta"].append(float(payload.get("delta", 0.0)))
            grouped[name]["abs_share"].append(float(payload.get("abs_share", 0.0)))
            grouped[name]["ablate_prob"].append(float(payload.get("ablate_prob", 0.0)))
    out = {}
    for name, values in grouped.items():
        out[name] = {
            "mean_delta": _safe_mean(values["delta"]),
            "std_delta": _safe_std(values["delta"]),
            "mean_abs_share": _safe_mean(values["abs_share"]),
            "std_abs_share": _safe_std(values["abs_share"]),
            "mean_ablate_prob": _safe_mean(values["ablate_prob"]),
        }
    return out


def _summary_table(summary_dict: dict) -> pd.DataFrame:
    if not summary_dict:
        return pd.DataFrame()
    rows = []
    for name, payload in summary_dict.items():
        rows.append({"name": name, **payload})
    return pd.DataFrame(rows)


def _build_fold_summary_frame(fold_results: list[FoldXAIResult]) -> pd.DataFrame:
    rows = []
    for result in fold_results:
        row = {
            "fold_id": int(result.fold_id),
            "num_samples": int(len(result.local_reports)),
            "checkpoint_path": result.checkpoint_path,
        }
        visit_gate = result.summary.get("visit_gate_mean") or {}
        row["visit_gate_local"] = visit_gate.get("local")
        row["visit_gate_global"] = visit_gate.get("global")
        for name, payload in (result.summary.get("modality") or {}).items():
            row[f"modality_{name}_mean_abs_share"] = payload.get("mean_abs_share")
            row[f"modality_{name}_mean_delta"] = payload.get("mean_delta")
        for name, payload in (result.summary.get("structured_groups") or {}).items():
            row[f"group_{name}_mean_abs_share"] = payload.get("mean_abs_share")
            row[f"group_{name}_mean_delta"] = payload.get("mean_delta")
        gate_diag = result.summary.get("stream_gate_diagnostics") or {}
        row["stream_gate_family"] = gate_diag.get("stream_family")
        row["stream_gate_mean_normalized_entropy"] = gate_diag.get("mean_normalized_entropy")
        row["stream_gate_mean_max_share"] = gate_diag.get("mean_max_share")
        row["stream_gate_collapse_rate_0p90"] = gate_diag.get("collapse_rate_0p90")
        rows.append(row)
    return pd.DataFrame(rows)


def _build_explained_casebook_frame(local_reports: list[dict]) -> pd.DataFrame:
    rows = []
    for item in local_reports:
        modality = item.get("modality_ablation") or {}
        groups = item.get("structured_group_ablation") or {}
        visits = item.get("visit_ablation") or []
        top_modality = _top_ablation_name(modality)
        top_group = _top_ablation_name(groups)
        max_visit = None
        if visits:
            max_visit = max(visits, key=lambda row: abs(float(row.get("delta", 0.0))))
        rows.append(
            {
                "idx": item.get("idx"),
                "patient_id": item.get("patient_id"),
                "y_true": item.get("y_true"),
                "y_pred": item.get("y_pred"),
                "y_pred_at_0_5": item.get("y_pred_at_0_5"),
                "prediction_bucket": item.get("prediction_bucket"),
                "pred_prob_stroke": item.get("pred_prob_stroke"),
                "decision_threshold": item.get("decision_threshold"),
                "history_length": item.get("history_length"),
                "horizon_key": item.get("horizon_key"),
                "target_mask": item.get("target_mask"),
                "hard_negative_candidate": (item.get("hard_negative_tags") or {}).get("hard_negative_candidate"),
                "top_modality": top_modality,
                "top_modality_delta": _ablation_delta(modality, top_modality),
                "top_structured_group": top_group,
                "top_structured_group_delta": _ablation_delta(groups, top_group),
                "max_visit_index": None if max_visit is None else max_visit.get("visit_index"),
                "max_visit_delta": None if max_visit is None else max_visit.get("delta"),
            }
        )
    frame = pd.DataFrame(rows)
    if local_reports and not frame.empty:
        for tag_name in HARD_NEGATIVE_TAG_NAMES:
            frame[f"tag_{tag_name}"] = [
                bool((item.get("hard_negative_tags") or {}).get(tag_name, False))
                for item in local_reports
            ]
    return frame


def _top_ablation_name(payload: dict) -> str | None:
    if not payload:
        return None
    return max(payload.items(), key=lambda item: abs(float(item[1].get("delta", 0.0))))[0]


def _ablation_delta(payload: dict, name: str | None) -> float | None:
    if not name or name not in payload:
        return None
    return float(payload[name].get("delta", 0.0))


def _plot_modality_summary(summary_dict: dict, output_path: Path) -> None:
    if not summary_dict:
        return
    items = sorted(summary_dict.items())
    names = [name for name, _ in items]
    values = [payload.get("mean_abs_share", 0.0) for _, payload in items]
    plt.figure(figsize=(6, 4))
    plt.bar(names, values, color="#2f6db2")
    plt.ylabel("Mean Absolute Share")
    plt.title("Modality Attribution Share")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def _plot_visit_summary(rows: list[dict], output_path: Path) -> None:
    if not rows:
        return
    df = pd.DataFrame(rows)
    if "mean_attention_fused" not in df.columns:
        return
    plt.figure(figsize=(7, 4))
    plt.plot(df["visit_index"], df["mean_attention_fused"], marker="o", label="fused_attention")
    if "mean_visit_ablation_delta" in df.columns:
        plt.plot(df["visit_index"], df["mean_visit_ablation_delta"], marker="s", label="visit_ablation_delta")
    plt.xlabel("Visit Index")
    plt.ylabel("Mean Value")
    plt.title("Visit-Level Importance")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()



def _plot_stream_gate_by_horizon(rows: list[dict], output_path: Path) -> None:
    if not rows:
        return
    df = pd.DataFrame(rows)
    stream_cols = [
        col
        for col in df.columns
        if col.startswith("mean_") and col not in {"mean_normalized_entropy"}
    ]
    if not stream_cols:
        return
    x = np.arange(len(df))
    bottom = np.zeros(len(df), dtype=np.float64)
    color_map = {
        "mean_chronic": "#4c78a8",
        "mean_acute": "#f58518",
        "mean_historical": "#54a24b",
        "mean_persistent": "#4c78a8",
        "mean_episodic": "#f58518",
    }
    plt.figure(figsize=(7, 4))
    for col in stream_cols:
        values = df[col].fillna(0.0).to_numpy(dtype=np.float64)
        plt.bar(x, values, bottom=bottom, label=col.replace("mean_", ""), color=color_map.get(col))
        bottom += values
    plt.xticks(x, df["horizon_key"].astype(str).tolist())
    plt.ylim(0, 1.0)
    plt.xlabel("Horizon")
    plt.ylabel("Mean Gate Share")
    plt.title("Stream Gate by Horizon")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()

def _write_xai_outputs(
    xai_dir: Path,
    local_reports: list[dict],
    summary: dict,
    selected_cases: pd.DataFrame | None = None,
) -> None:
    _write_jsonl(xai_dir / "local_explanations.jsonl", local_reports)
    _write_json(xai_dir / "summary.json", summary)
    if selected_cases is not None:
        _write_dataframe(xai_dir / "selected_cases.csv", selected_cases)
    _write_dataframe(xai_dir / "explained_cases.csv", _build_explained_casebook_frame(local_reports))
    _write_dataframe(
        xai_dir / "threshold_summary.csv",
        pd.DataFrame([summary.get("operating_context", {})]),
    )
    _write_dataframe(xai_dir / "modality_summary.csv", _summary_table(summary.get("modality", {})))
    _write_dataframe(
        xai_dir / "structured_group_summary.csv",
        _summary_table(summary.get("structured_groups", {})),
    )
    _write_dataframe(
        xai_dir / "visit_summary.csv",
        pd.DataFrame(summary.get("visit_position_summary", [])),
    )
    _write_dataframe(
        xai_dir / "hard_negative_summary.csv",
        _summary_table(summary.get("hard_negative_tags", {})),
    )
    _write_dataframe(
        xai_dir / "stream_gate_summary.csv",
        _summary_table(summary.get("stream_gate_mean", {})),
    )
    _write_dataframe(
        xai_dir / "stream_gate_diagnostics.csv",
        pd.DataFrame([summary.get("stream_gate_diagnostics", {})]),
    )
    _write_dataframe(
        xai_dir / "stream_gate_by_horizon_summary.csv",
        pd.DataFrame(summary.get("stream_gate_by_horizon_summary", [])),
    )
    _plot_modality_summary(summary.get("modality", {}), xai_dir / "modality_share_mean.png")
    _plot_visit_summary(summary.get("visit_position_summary", []), xai_dir / "visit_attention_mean.png")
    _plot_stream_gate_by_horizon(
        summary.get("stream_gate_by_horizon_summary", []),
        xai_dir / "stream_gate_by_horizon.png",
    )


def _write_manifest(
    path: Path,
    experiment: str,
    fold_id: int,
    selection: XAISelection,
    checkpoint_path: str,
) -> None:
    payload = {
        "experiment": experiment,
        "fold_id": int(fold_id),
        "checkpoint_path": checkpoint_path,
        "selection": {
            "mode": selection.selection,
            "horizon_key": selection.horizon_key,
            "horizon_index": selection.horizon_index,
            "max_samples": selection.max_samples,
            "enable_visit_ablation": selection.enable_visit_ablation,
            "top_k_tokens": selection.top_k_tokens,
            "prefer_local_hf_cache": selection.prefer_local_hf_cache,
            "threshold_strategy": selection.threshold_strategy,
            "decision_threshold": selection.decision_threshold,
            "target_fpr": selection.target_fpr,
            "top_risk_fraction": selection.top_risk_fraction,
            "output_tag": selection.output_tag,
            "sample_idx": selection.sample_idx,
            "patient_id": selection.patient_id,
        },
        "xai_stack": {
            "mechanistic_signals": [
                "visit_attention_local",
                "visit_attention_global",
                "visit_attention_fused",
                "attention_pooling_weights",
                "fusion_gate",
                "stream_gate_diagnostics",
                "stream_gate_by_horizon_summary",
            ],
            "faithful_signals": [
                "modality_ablation_delta",
                "structured_group_ablation_delta",
                "visit_ablation_delta",
            ],
        },
    }
    _write_json(path, payload)


def _write_aggregate_manifest(
    path: Path,
    experiment: str,
    selection: XAISelection,
    fold_results: list[FoldXAIResult],
) -> None:
    payload = {
        "experiment": experiment,
        "fold_scope": "all",
        "included_folds": [int(item.fold_id) for item in fold_results],
        "checkpoint_paths": [item.checkpoint_path for item in fold_results],
        "selection": {
            "mode": selection.selection,
            "horizon_key": selection.horizon_key,
            "horizon_index": selection.horizon_index,
            "max_samples": selection.max_samples,
            "enable_visit_ablation": selection.enable_visit_ablation,
            "top_k_tokens": selection.top_k_tokens,
            "prefer_local_hf_cache": selection.prefer_local_hf_cache,
            "threshold_strategy": selection.threshold_strategy,
            "decision_threshold": selection.decision_threshold,
            "target_fpr": selection.target_fpr,
            "top_risk_fraction": selection.top_risk_fraction,
            "output_tag": selection.output_tag,
            "sample_idx": selection.sample_idx,
            "patient_id": selection.patient_id,
        },
        "xai_stack": {
            "mechanistic_signals": [
                "visit_attention_local",
                "visit_attention_global",
                "visit_attention_fused",
                "attention_pooling_weights",
                "fusion_gate",
                "stream_gate_diagnostics",
                "stream_gate_by_horizon_summary",
            ],
            "faithful_signals": [
                "modality_ablation_delta",
                "structured_group_ablation_delta",
                "visit_ablation_delta",
            ],
        },
    }
    _write_json(path, payload)


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        json.dump(payload, handle, indent=2)


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")


def _write_dataframe(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)


def _safe_mean(values: list[float]) -> float | None:
    if not values:
        return None
    return float(np.mean(values))


def _safe_std(values: list[float]) -> float | None:
    if not values:
        return None
    return float(np.std(values))
