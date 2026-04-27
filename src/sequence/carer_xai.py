from __future__ import annotations

import json
import os
from collections import Counter, defaultdict
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml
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
from src.sequence.classification_utils import (
    remap_stroke_labels,
    resolve_positive_labels,
    resolve_task_num_classes,
)
from src.utils import set_seed, setup_logger


DUMMY_RATIONALE = "No clinical reasoning available."


@dataclass(frozen=True)
class XAISelection:
    selection: str
    max_samples: int
    enable_visit_ablation: bool
    top_k_tokens: int
    prefer_local_hf_cache: bool
    sample_idx: int | None
    patient_id: int | None


@dataclass(frozen=True)
class FoldXAIResult:
    fold_id: int
    xai_dir: Path
    checkpoint_path: str
    local_reports: list[dict]
    summary: dict


def run_carer_xai(
    config_path: str,
    experiment: str,
    fold_id: int | str,
    selection: str = "all",
    max_samples: int = 25,
    enable_visit_ablation: bool = True,
    top_k_tokens: int = 12,
    prefer_local_hf_cache: bool = True,
    sample_idx: int | None = None,
    patient_id: int | None = None,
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
    task_num_classes = resolve_task_num_classes(
        config, fallback=int(config["model"].get("num_classes", 2))
    )
    if task_num_classes != 2:
        raise ValueError("CARER XAI currently supports only binary classification.")

    set_seed(int(config["cv"]["random_state"]))

    if prefer_local_hf_cache:
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        config.setdefault("model", {})
        model_pretrained_kwargs = dict(config["model"].get("pretrained_kwargs", {}) or {})
        model_pretrained_kwargs.setdefault("local_files_only", True)
        config["model"]["pretrained_kwargs"] = model_pretrained_kwargs

    selection_cfg = XAISelection(
        selection=str(selection).lower().strip(),
        max_samples=int(max_samples),
        enable_visit_ablation=bool(enable_visit_ablation),
        top_k_tokens=int(top_k_tokens),
        prefer_local_hf_cache=bool(prefer_local_hf_cache),
        sample_idx=None if sample_idx is None else int(sample_idx),
        patient_id=None if patient_id is None else int(patient_id),
    )
    fold_token = str(fold_id).strip().lower()
    if fold_token == "all":
        return _run_all_folds_xai(
            config=config,
            config_path=config_path,
            experiment=experiment,
            selection=selection_cfg,
        )

    result = _run_single_fold_xai(
        config=config,
        config_path=config_path,
        experiment=experiment,
        fold_id=int(fold_id),
        selection=selection_cfg,
    )
    return result.summary


def _run_all_folds_xai(
    config: dict,
    config_path: str,
    experiment: str,
    selection: XAISelection,
) -> dict:
    output_dir = Path(config["paths"]["root_output_dir"]) / experiment
    aggregate_dir = output_dir / "xai" / "all_folds"
    aggregate_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(
        str(aggregate_dir / "logs"),
        f"carer_xai_{experiment}_all_folds",
    )
    logger.info("Loaded config: %s", config_path)
    logger.info("Running aggregate XAI for experiment=%s across all folds", experiment)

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
    xai_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(str(xai_dir / "logs"), f"carer_xai_{experiment}_fold_{fold_id}")
    logger.info("Loaded config: %s", config_path)
    logger.info("Running XAI for experiment=%s fold=%s", experiment, fold_id)

    bundle = load_carer_benchmark_bundle(config)
    positive_labels = resolve_positive_labels(config)
    y = remap_stroke_labels(
        bundle.y_raw,
        resolve_task_num_classes(config, fallback=int(config["model"].get("num_classes", 2))),
        positive_labels=positive_labels,
    )
    _ = _align_meta_with_task_labels(bundle.meta_df, bundle.y_raw, y)

    split = _resolve_fold_split(config, y, bundle.groups, fold_id=int(fold_id))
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
    )
    checkpoint_path = output_dir / "models" / f"carer_fold_{int(fold_id)}_best.pth"
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model"])

    analyzer = CARERXAIAnalyzer(
        model=model,
        tokenizer=tokenizer,
        config=config,
        note_mode=note_mode,
        selection=selection,
        logger=logger,
    )

    pred_path = output_dir / "predictions" / f"preds_fold_{int(fold_id)}.csv"
    pred_df = pd.read_csv(pred_path) if pred_path.exists() else None
    candidate_local_indices = _select_candidate_indices(
        dataset=test_ds,
        pred_df=pred_df,
        selection=selection,
    )
    logger.info("Selected %s sample(s) for XAI.", len(candidate_local_indices))

    local_reports = []
    for local_idx in candidate_local_indices:
        sample = test_ds[int(local_idx)]
        batch = collate_fn([sample])
        record = test_ds.records[int(local_idx)]
        report = analyzer.explain_sample(batch=batch, record=record, meta_idx=int(sample["idx"].item()))
        local_reports.append(report)

    summary = _build_summary(local_reports)
    _write_xai_outputs(
        xai_dir=xai_dir,
        local_reports=local_reports,
        summary=summary,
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
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.config = config
        self.note_mode = note_mode
        self.selection = selection
        self.logger = logger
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
        y_true = int(batch["targets"].view(-1)[0].item())
        y_pred = int(full_prob >= 0.5)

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
            "pred_prob_stroke": float(full_prob),
            "history_length": int(len(record.get("__input_visits_truncated__", record.get("input_visits", [])))),
            "modality_ablation": modality,
            "structured_group_ablation": structured_groups,
            "visit_ablation": visit_ablation,
            "visit_attention": self._extract_visit_attention(full_out, batch),
            "top_note_tokens": self._extract_top_note_tokens(full_out, batch),
            "top_reason_tokens": self._extract_top_reason_tokens(full_out, batch),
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
        prob = float(torch.sigmoid(out["logits"]).view(-1)[0].item())
        return prob, out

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

    def _extract_visit_attention(self, out: dict, batch: dict) -> dict | None:
        if "visit_attention_fused" not in out:
            return None
        visit_mask = batch["visit_mask"][0].bool().cpu().numpy()
        num_visits = int(visit_mask.sum())
        result = {
            "local": out["visit_attention_local"][0, :num_visits].detach().cpu().tolist(),
            "global": out["visit_attention_global"][0, :num_visits].detach().cpu().tolist(),
            "fused": out["visit_attention_fused"][0, :num_visits].detach().cpu().tolist(),
        }
        gate = out.get("visit_attention_gate")
        if gate is not None:
            result["gate_local"] = float(gate[0, 0].detach().cpu().item())
            result["gate_global"] = float(gate[0, 1].detach().cpu().item())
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
        fused = out.get("visit_attention_fused")
        visit_weights = (
            fused[0, :num_visits].detach().cpu().numpy()
            if fused is not None
            else np.ones((num_visits,), dtype=np.float32) / max(num_visits, 1)
        )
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
            fused = out.get("visit_attention_fused")
            visit_weights = (
                fused[0, :num_visits].detach().cpu().numpy()
                if fused is not None
                else np.ones((num_visits,), dtype=np.float32) / max(num_visits, 1)
            )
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

    def _build_visit_summaries(self, record: dict, out: dict, visit_ablation: list[dict]) -> list[dict]:
        visits = list(record.get("__input_visits_truncated__", record.get("input_visits", [])))
        num_visits = len(visits)
        ablation_map = {item["visit_index"]: item for item in visit_ablation}
        attention = self._extract_visit_attention(out, {
            "visit_mask": torch.tensor([[True] * num_visits], dtype=torch.bool)
        }) if "visit_attention_fused" in out else None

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
                summary["attention_local"] = float(attention["local"][idx - 1])
                summary["attention_global"] = float(attention["global"][idx - 1])
                summary["attention_fused"] = float(attention["fused"][idx - 1])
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
) -> list[int]:
    meta_to_local = {
        int(meta_idx): int(local_idx)
        for local_idx, meta_idx in enumerate(dataset.meta_idx.tolist())
    }
    if selection.sample_idx is not None:
        local_idx = meta_to_local.get(int(selection.sample_idx))
        return [] if local_idx is None else [local_idx]
    if selection.patient_id is not None:
        matching = []
        for local_idx, record in enumerate(dataset.records):
            if int(record.get("patient_id", -1) or -1) == int(selection.patient_id):
                matching.append(local_idx)
        return matching[:1]
    if pred_df is None:
        indices = list(range(len(dataset)))
        return indices if selection.max_samples <= 0 else indices[: selection.max_samples]

    df = pred_df.copy()
    df = df[df["idx"].isin(list(meta_to_local.keys()))].copy()
    sel = str(selection.selection).lower().strip()
    if sel == "tp":
        df = df[(df["y_true"] == 1) & (df["y_pred"] == 1)]
        df = df.sort_values("prob_1", ascending=False)
    elif sel == "fp":
        df = df[(df["y_true"] == 0) & (df["y_pred"] == 1)]
        df = df.sort_values("prob_1", ascending=False)
    elif sel == "fn":
        df = df[(df["y_true"] == 1) & (df["y_pred"] == 0)]
        df = df.sort_values("prob_1", ascending=True)
    elif sel == "tn":
        df = df[(df["y_true"] == 0) & (df["y_pred"] == 0)]
        df = df.sort_values("prob_1", ascending=True)
    else:
        confidence = np.maximum(df["prob_1"].to_numpy(), 1.0 - df["prob_1"].to_numpy())
        df = df.assign(_confidence=confidence).sort_values("_confidence", ascending=False)

    if selection.max_samples > 0:
        df = df.head(selection.max_samples)
    return [meta_to_local[int(meta_idx)] for meta_idx in df["idx"].tolist() if int(meta_idx) in meta_to_local]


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
        clean = token.replace("Ġ", "").replace("▁", "").strip()
        if not clean:
            continue
        item = {
            "token": clean,
            "weight": float(weight),
            "position": int(pos),
        }
        if visit_index is not None:
            item["visit_index"] = int(visit_index)
        out.append(item)
    out.sort(key=lambda item: item["weight"], reverse=True)
    return out[:top_k]


def _build_summary(local_reports: list[dict]) -> dict:
    summary: dict[str, object] = {
        "num_samples": int(len(local_reports)),
        "class_breakdown": {},
        "modality": {},
        "structured_groups": {},
        "visit_position_summary": [],
        "visit_gate_mean": None,
        "top_note_tokens": [],
        "top_reason_tokens": [],
    }
    if not local_reports:
        return summary

    class_counter = Counter((item["y_true"], item["y_pred"]) for item in local_reports)
    summary["class_breakdown"] = {
        f"y{true}_pred{pred}": int(count) for (true, pred), count in sorted(class_counter.items())
    }

    summary["modality"] = _aggregate_ablation(local_reports, "modality_ablation")
    summary["structured_groups"] = _aggregate_ablation(local_reports, "structured_group_ablation")

    visit_gate_local = []
    visit_gate_global = []
    visit_rows = defaultdict(lambda: {"visit_index": 0, "count": 0, "fused_mean": [], "local_mean": [], "global_mean": [], "ablation_mean": []})
    note_counter = Counter()
    reason_counter = Counter()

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

    if visit_gate_local:
        summary["visit_gate_mean"] = {
            "local": float(np.mean(visit_gate_local)),
            "global": float(np.mean(visit_gate_global)),
        }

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
    return summary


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
        rows.append(row)
    return pd.DataFrame(rows)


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


def _write_xai_outputs(xai_dir: Path, local_reports: list[dict], summary: dict) -> None:
    _write_jsonl(xai_dir / "local_explanations.jsonl", local_reports)
    _write_json(xai_dir / "summary.json", summary)
    _write_dataframe(xai_dir / "modality_summary.csv", _summary_table(summary.get("modality", {})))
    _write_dataframe(
        xai_dir / "structured_group_summary.csv",
        _summary_table(summary.get("structured_groups", {})),
    )
    _write_dataframe(
        xai_dir / "visit_summary.csv",
        pd.DataFrame(summary.get("visit_position_summary", [])),
    )
    _plot_modality_summary(summary.get("modality", {}), xai_dir / "modality_share_mean.png")
    _plot_visit_summary(summary.get("visit_position_summary", []), xai_dir / "visit_attention_mean.png")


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
            "max_samples": selection.max_samples,
            "enable_visit_ablation": selection.enable_visit_ablation,
            "top_k_tokens": selection.top_k_tokens,
            "prefer_local_hf_cache": selection.prefer_local_hf_cache,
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
            "max_samples": selection.max_samples,
            "enable_visit_ablation": selection.enable_visit_ablation,
            "top_k_tokens": selection.top_k_tokens,
            "prefer_local_hf_cache": selection.prefer_local_hf_cache,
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
