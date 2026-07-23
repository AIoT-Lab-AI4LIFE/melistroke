from __future__ import annotations

import json
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset

from src.sequence.benchmark_loader import (
    CANONICAL_RACE_CATEGORIES,
    load_icd_vocab,
    resolve_carer_patients_path,
    resolve_lab_names,
    truncate_visits,
)
from src.sequence.survival import PiecewiseExponentialSurvivalLoss
from src.sequence.additional_baselines import (
    ADDITIONAL_BASELINE_TYPES,
    build_additional_baseline_model,
    compute_additional_baseline_loss,
)
from src.sequence.multihorizon import (
    MaskedMultiHorizonBCELoss,
    build_prediction_frame,
    compute_multihorizon_metrics,
    compute_pos_weight,
    is_multihorizon_config,
    metrics_for_selection,
    resolve_horizon_keys,
    save_multihorizon_metrics,
)
from src.sequence.classification_utils import (
    class_labels,
    compute_classification_metrics,
    probability_columns,
)
from risk_calculators.cha2ds2_vasc import CHA2DS2VAScCalculator
from risk_calculators.feature_extractor import (
    CHRONO_CONCEPT_NAMES,
    derive_history_clinical_concepts,
    extract_history_only_features,
)
from risk_calculators.framingham import FraminghamStrokeCalculator


_CARER_PIPELINE_DIR = Path(__file__).resolve().parent / "carer-pipeline"
if str(_CARER_PIPELINE_DIR) not in sys.path:
    sys.path.insert(0, str(_CARER_PIPELINE_DIR))

from models.carer import CARERModel, TimeAwareGroundedCARERModel  # noqa: E402
from models.chrono_concept import ChronoConceptCARERModel  # noqa: E402
from models.haced_surv import HACEDSurvCARERModel, HACEDTemporallySeparatedCARERModel  # noqa: E402
from models.latent_temporal_evidence import LatentTemporalEvidenceCARERModel  # noqa: E402
from models.losses import CARERLoss  # noqa: E402


DUMMY_RATIONALE = "No clinical reasoning available."

TARGET_LIKE_FEATURE_NAMES = (
    "target_icd_family",
    "prior_or_sequelae_icd",
    "traumatic_intracranial_hemorrhage",
    "note_target_mention",
    "note_ruleout_language",
    "focal_neuro_symptom",
)

HARD_NEGATIVE_TAG_NAMES = (
    "prior_stroke_or_tia",
    "prior_intracranial_hemorrhage",
    "prior_sah_subdural",
    "traumatic_hemorrhage",
    "stroke_ruleout_language",
    "focal_neuro_symptom_without_target",
    "note_mentions_stroke_but_no_target",
    "high_vascular_burden",
    "severe_renal_burden",
    "prior_target_event",
    "prior_related_event",
    "target_ruleout_language",
    "target_symptom_or_lab_signal",
    "note_mentions_target_but_no_target",
    "high_chronic_risk_burden",
    "cardiovascular_burden",
    "renal_burden",
    "hard_negative_candidate",
)

STROKE_MENTION_RE = re.compile(
    r"\b("
    r"stroke|cva|cerebrovascular accident|tia|transient ischemic attack|"
    r"intracerebral hemorrhage|intracranial hemorrhage|subarachnoid hemorrhage|"
    r"subdural hematoma|ischemic infarct|hemorrhagic infarct|brain bleed"
    r")\b",
    re.IGNORECASE,
)
RULEOUT_STROKE_RE = re.compile(
    r"("
    r"\b(r/o|rule out|ruled out|concern for|evaluate for|evaluation for|workup for)\b.{0,100}\b(stroke|cva|tia)\b"
    r"|"
    r"\b(stroke|cva|tia)\b.{0,100}\b(rule out|ruled out|negative|no evidence|unlikely)\b"
    r")",
    re.IGNORECASE | re.DOTALL,
)
FOCAL_NEURO_RE = re.compile(
    r"\b("
    r"aphasia|dysarthria|facial droop|hemiparesis|hemiplegia|"
    r"left sided weakness|right sided weakness|unilateral weakness|"
    r"left-sided weakness|right-sided weakness|numbness|slurred speech"
    r")\b",
    re.IGNORECASE,
)


@dataclass
class LoadedCarerBenchmarkBundle:
    patients_path: str
    records: list[dict]
    meta_df: pd.DataFrame
    y_raw: np.ndarray
    groups: np.ndarray
    label_key: str
    y_masks: np.ndarray | None
    label_keys: list[str]
    lab_names: list[str]
    icd_codes: list[str]
    include_icd_other_bucket: bool
    max_visits: int
    visit_truncation: str
    full_icd_vocab_size: int
    lab_value_key: str


def _normalize_note_sources(note_sources) -> tuple[str, ...]:
    if note_sources is None:
        return ("discharge", "radiology")
    if isinstance(note_sources, str):
        parts = [part.strip().lower() for part in note_sources.split(",")]
        return tuple(part for part in parts if part)
    return tuple(str(part).strip().lower() for part in note_sources if str(part).strip())


def _visit_icd_codes(visit: dict) -> list[str]:
    if "diagnoses_icd" in visit:
        return [
            str(item.get("code", "")).strip()
            for item in visit.get("diagnoses_icd", [])
            if item.get("code")
        ]
    return [str(code).strip() for code in visit.get("icd9_codes", []) if str(code).strip()]


def _visit_lab_items(visit: dict) -> list[dict]:
    if "labs" in visit:
        return list(visit.get("labs", []))
    return list(visit.get("lab_values", []))


def _visit_note_text(
    visit: dict,
    note_sources: tuple[str, ...] = ("discharge", "radiology"),
    note_char_per_visit: int | None = None,
) -> str:
    if visit.get("clinical_notes"):
        text = str(visit.get("clinical_notes", "")).strip()
        if note_char_per_visit is not None and note_char_per_visit > 0 and len(text) > note_char_per_visit:
            return text[:note_char_per_visit].rstrip() + "..."
        return text

    notes = visit.get("notes", {}) or {}
    parts: list[str] = []
    for source in note_sources:
        raw = str(notes.get(source, "")).strip()
        if not raw:
            continue
        text = raw
        if note_char_per_visit is not None and note_char_per_visit > 0:
            budget = max(1, note_char_per_visit // max(len(note_sources), 1))
            if len(text) > budget:
                text = text[:budget].rstrip() + "..."
        parts.append(f"[{source}]\n{text}")
    return "\n\n".join(parts)


def _build_patient_note_text(
    visits: list[dict],
    note_sources: tuple[str, ...] = ("discharge", "radiology"),
    note_char_per_visit: int | None = None,
) -> str:
    blocks: list[str] = []
    for visit_idx, visit in enumerate(visits, start=1):
        note = _visit_note_text(
            visit,
            note_sources=note_sources,
            note_char_per_visit=note_char_per_visit,
        )
        if not note:
            continue
        header = f"[Visit {visit_idx}]"
        admit_time = str(visit.get("admit_time", "")).strip()
        if admit_time:
            header = f"{header} admit_time={admit_time}"
        blocks.append(f"{header}\n{note}")
    return "\n\n".join(blocks)


def _build_visit_note_texts(
    visits: list[dict],
    max_visits: int,
    note_sources: tuple[str, ...] = ("discharge", "radiology"),
    note_char_per_visit: int | None = None,
) -> list[str]:
    texts = [""] * int(max_visits)
    for visit_idx, visit in enumerate(visits[:max_visits]):
        texts[visit_idx] = _visit_note_text(
            visit,
            note_sources=note_sources,
            note_char_per_visit=note_char_per_visit,
        )
    return texts



def _diagnosis_bool(visit: dict, key: str) -> bool:
    for item in visit.get("diagnoses_icd", []) or []:
        if bool(item.get(key, False)):
            return True
    return False


def _diagnosis_code_prefix(visit: dict, prefixes: tuple[str, ...]) -> bool:
    for item in visit.get("diagnoses_icd", []) or []:
        raw = str(item.get("raw_code", item.get("code", "")) or "").upper().replace(".", "")
        code = str(item.get("code", "") or "").upper().replace(".", "")
        if any(raw.startswith(prefix) or code.endswith(prefix) or code.startswith(prefix) for prefix in prefixes):
            return True
    return False


def _build_target_like_features(
    visit: dict,
    note_sources: tuple[str, ...] = ("discharge", "radiology"),
    note_char_per_visit: int | None = None,
) -> np.ndarray:
    explicit = visit.get("target_like_features")
    if isinstance(explicit, dict):
        return np.asarray(
            [float(explicit.get(name, 0.0) or 0.0) for name in TARGET_LIKE_FEATURE_NAMES],
            dtype=np.float32,
        )
    if isinstance(explicit, (list, tuple)):
        values = list(explicit)[: len(TARGET_LIKE_FEATURE_NAMES)]
        if len(values) < len(TARGET_LIKE_FEATURE_NAMES):
            values.extend([0.0] * (len(TARGET_LIKE_FEATURE_NAMES) - len(values)))
        return np.asarray([float(v or 0.0) for v in values], dtype=np.float32)

    text = _visit_note_text(
        visit,
        note_sources=note_sources,
        note_char_per_visit=note_char_per_visit,
    )
    target_icd = _diagnosis_bool(visit, "is_target_stroke")
    prior_or_seq = _diagnosis_bool(visit, "is_tia") or _diagnosis_bool(visit, "is_prior_or_sequelae")
    traumatic = _diagnosis_bool(visit, "is_traumatic_intracranial_hemorrhage")
    if not target_icd:
        target_icd = _diagnosis_code_prefix(visit, ("I60", "I61", "I62", "I63", "I64", "430", "431", "432", "433", "434", "436"))
    return np.asarray(
        [
            float(target_icd),
            float(prior_or_seq),
            float(traumatic),
            float(bool(STROKE_MENTION_RE.search(text))),
            float(bool(RULEOUT_STROKE_RE.search(text))),
            float(bool(FOCAL_NEURO_RE.search(text))),
        ],
        dtype=np.float32,
    )


def _recent_acute_indicator(
    target_like_features: np.ndarray,
    recency_days: np.ndarray,
    visit_mask: np.ndarray,
    recent_window_days: float = 90.0,
) -> float:
    if target_like_features.size == 0:
        return 0.0
    recency = recency_days.reshape(-1)
    recent = (recency <= float(recent_window_days)) & visit_mask.astype(bool)
    if not np.any(recent):
        return 0.0
    acute_cols = [0, 3, 4, 5]
    return float(np.any(target_like_features[recent][:, acute_cols] > 0.0))

def _lab_numeric_value(item: dict, value_key: str) -> float | None:
    value = item.get(value_key)
    if value is None and value_key != "z_value":
        value = item.get("z_value")
    if value in (None, "", np.nan):
        return None
    try:
        parsed = float(value)
    except Exception:
        text = str(value).strip().replace(",", "")
        if not text:
            return None
        try:
            parsed = float(text)
        except Exception:
            return None
    if np.isnan(parsed):
        return None
    return float(parsed)


def _detect_lab_value_key(records: list[dict]) -> str:
    for rec in records:
        visits = list(rec.get("__input_visits_truncated__", rec.get("input_visits", [])))
        for visit in visits:
            for item in _visit_lab_items(visit):
                if "value" in item:
                    return "value"
                if "z_value" in item:
                    return "z_value"
    return "value"


def compute_lab_stats(
    records: list[dict],
    lab_names: list[str],
    value_key: str = "value",
):
    lab_name2idx = {name: i for i, name in enumerate(lab_names)}
    sums = np.zeros((len(lab_names),), dtype=np.float64)
    sq_sums = np.zeros((len(lab_names),), dtype=np.float64)
    counts = np.zeros((len(lab_names),), dtype=np.int64)

    for rec in records:
        visits = list(rec.get("__input_visits_truncated__", rec.get("input_visits", [])))
        for visit in visits:
            for item in _visit_lab_items(visit):
                lab_idx = lab_name2idx.get(str(item.get("name", "")).strip())
                if lab_idx is None:
                    continue
                value = _lab_numeric_value(item, value_key)
                if value is None:
                    continue
                sums[lab_idx] += value
                sq_sums[lab_idx] += value * value
                counts[lab_idx] += 1

    mean = np.zeros((len(lab_names),), dtype=np.float32)
    std = np.ones((len(lab_names),), dtype=np.float32)
    valid = counts > 0
    if np.any(valid):
        mean[valid] = (sums[valid] / counts[valid]).astype(np.float32)
        var = (sq_sums[valid] / counts[valid]) - np.square(mean[valid].astype(np.float64))
        var = np.maximum(var, 0.0)
        std_valid = np.sqrt(var).astype(np.float32)
        std_valid[std_valid < 1e-6] = 1.0
        std[valid] = std_valid
    return mean, std, counts


def load_carer_benchmark_bundle(config: dict) -> LoadedCarerBenchmarkBundle:
    data_cfg = dict(config.get("data", {}))
    patients_path = resolve_carer_patients_path(config)
    label_key = str(data_cfg.get("label_key", config.get("training", {}).get("task", "stroke")))
    multihorizon = is_multihorizon_config(config)
    label_keys = resolve_horizon_keys(config) if multihorizon else [label_key]
    drop_all_zero_mask = bool(data_cfg.get("drop_all_zero_mask", multihorizon))
    max_samples = data_cfg.get("max_samples")
    max_samples = None if max_samples in (None, 0) else int(max_samples)

    max_visits = data_cfg.get("max_visits")
    if max_visits is None:
        max_visits = config.get("preprocess", {}).get("max_visits")
    if max_visits is None:
        raise ValueError("CARER benchmark runner requires data.max_visits or preprocess.max_visits.")
    max_visits = int(max_visits)

    visit_truncation = str(data_cfg.get("visit_truncation", "head")).lower()
    if visit_truncation not in {"head", "tail"}:
        raise ValueError(
            f"Unsupported data.visit_truncation='{visit_truncation}'. Choose from {{'head', 'tail'}}."
        )

    lab_names = resolve_lab_names(config)
    if not lab_names:
        raise ValueError("CARER benchmark runner requires data.lab_names or preprocess.lab_items.")

    icd_vocab_path = data_cfg.get("icd_vocab_json")
    if not icd_vocab_path:
        for candidate_name in ("icd_vocab.json", "icd9_vocab.json"):
            candidate = Path(patients_path).with_name(candidate_name)
            if candidate.exists():
                icd_vocab_path = str(candidate)
                break
    icd_vocab = load_icd_vocab(icd_vocab_path, Path(patients_path))
    all_icd_codes = [code for code, _ in sorted(icd_vocab.items(), key=lambda item: int(item[1]))]
    max_icd_codes = data_cfg.get("max_icd_codes", 256)
    max_icd_codes = None if max_icd_codes in (None, 0) else int(max_icd_codes)
    include_icd_other_bucket = bool(data_cfg.get("include_icd_other_bucket", True))
    icd_codes = list(all_icd_codes if max_icd_codes is None else all_icd_codes[:max_icd_codes])

    records: list[dict] = []
    meta_rows: list[dict] = []
    y_values: list = []
    y_mask_values: list = []
    groups: list[int] = []

    with Path(patients_path).open() as f:
        for line_no, line in enumerate(f, start=1):
            raw = line.strip()
            if not raw:
                continue
            rec = json.loads(raw)
            labels_obj = rec.get("labels", {}) or {}
            if multihorizon:
                missing = [key for key in label_keys if key not in labels_obj]
                if missing:
                    raise ValueError(
                        f"Missing labels {missing} in {patients_path} at line {line_no}"
                    )
                mask_obj = rec.get("label_masks", {}) or {}
                label_value = [int(labels_obj[key]) for key in label_keys]
                mask_value = [int(mask_obj.get(key, 1)) for key in label_keys]
                if drop_all_zero_mask and sum(mask_value) == 0:
                    continue
            else:
                label_value = labels_obj.get(label_key)
                if label_value is None:
                    raise ValueError(
                        f"Missing labels.{label_key} in {patients_path} at line {line_no}"
                    )
                label_value = int(label_value)
                mask_value = None
            visits_all = list(rec.get("input_visits", []))
            visits = truncate_visits(visits_all, max_visits=max_visits, mode=visit_truncation)
            if not visits:
                continue

            row_idx = len(records)
            patient_id = int(rec["patient_id"])
            index_visit = dict(rec.get("index_visit") or rec.get("label_visit") or {})

            rec_copy = dict(rec)
            rec_copy["__input_visits_truncated__"] = visits
            rec_copy["__history_length_full__"] = len(visits_all)
            rec_copy["__history_length_used__"] = len(visits)
            records.append(rec_copy)

            meta_rows.append(
                {
                    "idx": row_idx,
                    "sample_id": str(rec.get("sample_id") or f"{patient_id}_{index_visit.get('visit_id', -1)}"),
                    "patient_id": patient_id,
                    "subject_id": patient_id,
                    "hadm_id": int(index_visit.get("visit_id", rec.get("index_visit_id", -1)) or -1),
                    "admittime": index_visit.get("admit_time", rec.get("index_time")),
                    "subset_split": rec.get("subset_split", rec.get("split")),
                    "history_length": int(len(visits)),
                    "history_length_full": int(len(visits_all)),
                }
            )
            if multihorizon:
                for h_idx, key in enumerate(label_keys):
                    meta_rows[-1][f"label_{key}"] = int(label_value[h_idx])
                    meta_rows[-1][f"mask_{key}"] = int(mask_value[h_idx])
            else:
                meta_rows[-1][f"label_{label_key}"] = int(label_value)
            for tag_name, tag_value in (rec.get("hard_negative_tags", {}) or {}).items():
                meta_rows[-1][f"tag_{tag_name}"] = bool(tag_value)
            y_values.append(label_value)
            if multihorizon:
                y_mask_values.append(mask_value)
            groups.append(patient_id)
            if max_samples is not None and len(records) >= max_samples:
                break

    if not records:
        raise ValueError(f"No usable records found in: {patients_path}")

    lab_value_key = _detect_lab_value_key(records)

    return LoadedCarerBenchmarkBundle(
        patients_path=str(patients_path),
        records=records,
        meta_df=pd.DataFrame(meta_rows),
        y_raw=np.asarray(y_values, dtype=np.int64),
        groups=np.asarray(groups, dtype=np.int64),
        label_key=label_key,
        y_masks=(np.asarray(y_mask_values, dtype=np.int64) if multihorizon else None),
        label_keys=label_keys,
        lab_names=lab_names,
        icd_codes=icd_codes,
        include_icd_other_bucket=include_icd_other_bucket,
        max_visits=max_visits,
        visit_truncation=visit_truncation,
        full_icd_vocab_size=len(all_icd_codes),
        lab_value_key=lab_value_key,
    )


def resolve_rationales_path(config: dict) -> str | None:
    data_cfg = dict(config.get("data", {}))
    if data_cfg.get("rationales_jsonl"):
        return str(data_cfg["rationales_jsonl"])
    output_dir = dict(config.get("paths", {})).get("output")
    if output_dir:
        candidate = Path(output_dir) / "rationales.jsonl"
        if candidate.exists():
            return str(candidate)
    return None


def load_rationale_map(path: str | None, enabled: bool, logger=None) -> dict[str, str]:
    if not enabled:
        if logger is not None:
            logger.info("Rationale disabled; using a fixed dummy string for all patients.")
        return {}
    if not path or not Path(path).exists():
        if logger is not None:
            logger.info("No rationales found; using a fixed dummy string for all patients.")
        return {}

    rat_map: dict[str, str] = {}
    skipped_blank = 0
    skipped_bad = 0
    with Path(path).open() as f:
        for line in f:
            raw = line.strip()
            if not raw:
                skipped_blank += 1
                continue
            try:
                rec = json.loads(raw)
            except json.JSONDecodeError:
                skipped_bad += 1
                continue
            pid = rec.get("patient_id")
            rationale = rec.get("rationale")
            if pid is None or rationale is None:
                skipped_bad += 1
                continue
            rat_map[str(pid)] = str(rationale)

    if logger is not None:
        msg = f"Loaded {len(rat_map)} rationales"
        skipped_total = skipped_blank + skipped_bad
        if skipped_total:
            msg += f" | skipped {skipped_total} invalid line(s)"
        logger.info(msg)
    return rat_map


class CARERBenchmarkDataset(Dataset):
    def __init__(
        self,
        records: list[dict],
        labels: np.ndarray,
        meta_idx: np.ndarray,
        icd_codes: list[str],
        include_icd_other_bucket: bool,
        lab_names: list[str],
        rationale_map: dict[str, str],
        max_visits: int,
        use_rationale: bool,
        label_masks: np.ndarray | None = None,
        lab_mean: np.ndarray | None = None,
        lab_std: np.ndarray | None = None,
        lab_value_key: str = "value",
        normalize_labs: bool = True,
        use_notes: bool = False,
        note_sources=("discharge", "radiology"),
        note_char_per_visit: int | None = None,
        note_mode: str = "patient",
        horizon_days: list[int] | tuple[int, ...] | None = None,
    ):
        self.records = records
        self.labels = np.asarray(labels)
        if self.labels.ndim == 1:
            self.labels = self.labels.astype(np.int64)
        else:
            self.labels = self.labels.astype(np.float32)
        self.label_masks = None if label_masks is None else np.asarray(label_masks).astype(np.float32)
        self.meta_idx = np.asarray(meta_idx, dtype=np.int64)
        self.icd_name_to_idx = {code: i for i, code in enumerate(icd_codes)}
        self.include_icd_other_bucket = bool(include_icd_other_bucket)
        self.other_icd_idx = len(icd_codes) if self.include_icd_other_bucket else None
        self.num_codes = len(icd_codes) + (1 if self.include_icd_other_bucket else 0)
        self.lab_name2idx = {name: i for i, name in enumerate(lab_names)}
        self.num_labs = len(lab_names)
        self.rationale_map = rationale_map
        self.max_visits = int(max_visits)
        self.use_rationale = bool(use_rationale)
        self.demo_dim = 1 + 2 + len(CANONICAL_RACE_CATEGORIES)
        self.lab_mean = np.asarray(
            lab_mean if lab_mean is not None else np.zeros((self.num_labs,), dtype=np.float32),
            dtype=np.float32,
        )
        self.lab_std = np.asarray(
            lab_std if lab_std is not None else np.ones((self.num_labs,), dtype=np.float32),
            dtype=np.float32,
        )
        self.lab_value_key = str(lab_value_key)
        self.normalize_labs = bool(normalize_labs)
        self.use_notes = bool(use_notes)
        self.note_sources = _normalize_note_sources(note_sources)
        self.note_char_per_visit = (
            None if note_char_per_visit in (None, 0) else int(note_char_per_visit)
        )
        self.note_mode = str(note_mode).strip().lower()
        if self.note_mode not in {"patient", "visit"}:
            raise ValueError(
                f"Unsupported note_mode='{self.note_mode}'. Choose from {{'patient', 'visit'}}."
            )
        self.horizon_days = list(horizon_days or [7, 30, 90, 180, 365])
        self.concept_names = list(CHRONO_CONCEPT_NAMES)
        self.framingham = FraminghamStrokeCalculator()
        self.cha2ds2_vasc = CHA2DS2VAScCalculator()
        self.auxiliary_targets = [
            self._build_auxiliary_targets(record)
            for record in self.records
        ]

    def __len__(self):
        return len(self.records)

    def _build_auxiliary_targets(self, record: dict) -> dict[str, np.ndarray]:
        truncated_visits = list(
            record.get("__input_visits_truncated__", record.get("input_visits", []))
        )[: self.max_visits]
        aux_record = dict(record)
        aux_record["input_visits"] = truncated_visits

        concept_map = derive_history_clinical_concepts(aux_record)
        concept_targets = np.asarray(
            [float(concept_map.get(name, 0.0)) for name in self.concept_names],
            dtype=np.float32,
        )
        concept_mask = np.ones_like(concept_targets, dtype=np.float32)

        history_features = extract_history_only_features(aux_record)
        framingham = self.framingham.calculate_result(history_features)
        cha2ds2 = self.cha2ds2_vasc.calculate_result(history_features)

        prior_targets = np.zeros((2,), dtype=np.float32)
        prior_mask = np.zeros((2,), dtype=np.float32)
        if framingham.scorable and framingham.risk_score is not None:
            prior_targets[0] = float(framingham.risk_score)
            prior_mask[0] = 1.0
        if cha2ds2.scorable and cha2ds2.score is not None:
            prior_targets[1] = float(cha2ds2.score) / 9.0
            prior_mask[1] = 1.0

        return {
            "concept_targets": concept_targets,
            "concept_mask": concept_mask,
            "prior_targets": prior_targets,
            "prior_mask": prior_mask,
        }


    def _build_survival_target(
        self,
        record: dict,
        target: np.ndarray,
        target_mask: np.ndarray,
    ) -> tuple[float, float]:
        max_horizon = float(max(self.horizon_days or [365]))
        event_obj = record.get("event", {}) or {}
        event_days = event_obj.get("days_to_event")
        try:
            event_days = None if event_days is None else float(event_days)
        except (TypeError, ValueError):
            event_days = None
        has_observed_event = bool(np.any(np.asarray(target, dtype=np.float32) > 0.5))
        if has_observed_event and event_days is not None and np.isfinite(event_days) and event_days <= max_horizon:
            return float(max(event_days, 0.0)), 1.0

        index_time = _parse_timestamp(record.get("index_time"))
        censor_time = _parse_timestamp((record.get("followup", {}) or {}).get("censor_time"))
        censor_days = None
        if index_time is not None and censor_time is not None:
            censor_days = max(0.0, float((censor_time - index_time).total_seconds() / 86400.0))
        observed_horizons = [
            float(day)
            for day, mask in zip(self.horizon_days, np.asarray(target_mask, dtype=np.float32))
            if mask > 0.0
        ]
        fallback = max(observed_horizons) if observed_horizons else max_horizon
        if censor_days is None or not np.isfinite(censor_days):
            censor_days = fallback
        censor_days = min(max(float(censor_days), 0.0), max_horizon)
        return censor_days, 0.0

    def __getitem__(self, idx):
        p = self.records[idx]
        visits = list(p.get("__input_visits_truncated__", p.get("input_visits", [])))[: self.max_visits]
        nv = len(visits)
        t_max = self.max_visits

        icd = np.zeros((t_max, self.num_codes), dtype=np.float32)
        lab = np.zeros((t_max, self.num_labs), dtype=np.float32)
        lab_mask = np.zeros((t_max, self.num_labs), dtype=np.float32)
        dt_forward = np.zeros((t_max, 1), dtype=np.float32)
        dt_reverse = np.zeros((t_max, 1), dtype=np.float32)
        visit_mask = np.zeros(t_max, dtype=bool)
        visit_mask[:nv] = True
        target_like_features = np.zeros((t_max, len(TARGET_LIKE_FEATURE_NAMES)), dtype=np.float32)

        dates: list[pd.Timestamp | None] = []
        for i, visit in enumerate(visits):
            has_other_icd = False
            for code in _visit_icd_codes(visit):
                code_idx = self.icd_name_to_idx.get(str(code).strip())
                if code_idx is not None:
                    icd[i, code_idx] = 1.0
                else:
                    has_other_icd = True
            if has_other_icd and self.include_icd_other_bucket and self.other_icd_idx is not None:
                icd[i, self.other_icd_idx] = 1.0

            for item in _visit_lab_items(visit):
                lab_idx = self.lab_name2idx.get(str(item.get("name", "")).strip())
                if lab_idx is None:
                    continue
                value = _lab_numeric_value(item, self.lab_value_key)
                if value is None:
                    continue
                if self.normalize_labs:
                    value = (value - float(self.lab_mean[lab_idx])) / float(self.lab_std[lab_idx])
                lab[i, lab_idx] = float(value)
                lab_mask[i, lab_idx] = 1.0

            target_like_features[i] = _build_target_like_features(
                visit,
                note_sources=self.note_sources,
                note_char_per_visit=self.note_char_per_visit,
            )
            dates.append(_parse_timestamp(visit.get("admit_time")))

        for i in range(1, nv):
            if dates[i] is not None and dates[i - 1] is not None:
                dt_forward[i, 0] = float(max(0, (dates[i] - dates[i - 1]).days))
            else:
                dt_forward[i, 0] = 30.0

        if nv >= 1 and dates[nv - 1] is not None:
            for i in range(nv):
                if dates[i] is not None:
                    dt_reverse[i, 0] = float(max(0, (dates[nv - 1] - dates[i]).days))
                else:
                    dt_reverse[i, 0] = float(30 * (nv - 1 - i))

        demo = _build_demo_vector(visits[-1] if visits else {})
        if self.labels.ndim == 1:
            target = np.array([self.labels[idx]], dtype=np.float32)
            target_mask = np.ones_like(target, dtype=np.float32)
        else:
            target = np.asarray(self.labels[idx], dtype=np.float32)
            if self.label_masks is None:
                target_mask = np.ones_like(target, dtype=np.float32)
            else:
                target_mask = np.asarray(self.label_masks[idx], dtype=np.float32)
        survival_time, survival_event = self._build_survival_target(p, target, target_mask)
        hard_tags = p.get("hard_negative_tags", {}) or {}
        hard_negative_tags = np.asarray(
            [float(bool(hard_tags.get(name, False))) for name in HARD_NEGATIVE_TAG_NAMES],
            dtype=np.float32,
        )
        hard_negative = float(bool(hard_tags.get("hard_negative_candidate", False)))
        has_any_note = float(
            any(
                _visit_note_text(
                    visit,
                    note_sources=self.note_sources,
                    note_char_per_visit=self.note_char_per_visit,
                ).strip()
                for visit in visits
            )
        )
        recent_acute = _recent_acute_indicator(target_like_features, dt_reverse, visit_mask)

        patient_id = str(p["patient_id"])
        rationale = (
            self.rationale_map.get(patient_id, DUMMY_RATIONALE)
            if self.use_rationale
            else DUMMY_RATIONALE
        )
        sample = {
            "idx": torch.tensor(self.meta_idx[idx], dtype=torch.long),
            "icd_seq": torch.from_numpy(icd),
            "lab_seq": torch.from_numpy(lab),
            "lab_mask": torch.from_numpy(lab_mask),
            "time_intervals": torch.from_numpy(dt_reverse),
            "elapsed_time": torch.from_numpy(dt_forward),
            "visit_mask": torch.from_numpy(visit_mask),
            "demo": torch.from_numpy(demo),
            "targets": torch.from_numpy(target),
            "target_masks": torch.from_numpy(target_mask),
            "survival_time": torch.tensor(survival_time, dtype=torch.float32),
            "survival_event": torch.tensor(survival_event, dtype=torch.float32),
            "hard_negative": torch.tensor(hard_negative, dtype=torch.float32),
            "hard_negative_tags": torch.from_numpy(hard_negative_tags),
            "target_like_features": torch.from_numpy(target_like_features),
            "recent_acute_indicator": torch.tensor(recent_acute, dtype=torch.float32),
            "has_any_note": torch.tensor(has_any_note, dtype=torch.float32),
            "rationale_text": rationale,
        }
        aux = self.auxiliary_targets[idx]
        sample["concept_targets"] = torch.from_numpy(aux["concept_targets"])
        sample["concept_mask"] = torch.from_numpy(aux["concept_mask"])
        sample["prior_targets"] = torch.from_numpy(aux["prior_targets"])
        sample["prior_mask"] = torch.from_numpy(aux["prior_mask"])
        if self.use_notes:
            if self.note_mode == "visit":
                sample["visit_note_texts"] = _build_visit_note_texts(
                    visits,
                    max_visits=self.max_visits,
                    note_sources=self.note_sources,
                    note_char_per_visit=self.note_char_per_visit,
                )
            else:
                sample["note_text"] = _build_patient_note_text(
                    visits,
                    note_sources=self.note_sources,
                    note_char_per_visit=self.note_char_per_visit,
                )
        return sample



def make_collate(
    tokenizer,
    max_reason_len: int = 2048,
    use_notes: bool = False,
    max_note_len: int = 1536,
    note_mode: str = "patient",
):
    def collate(batch):
        out = {
            "idx": torch.stack([sample["idx"] for sample in batch]),
            "icd_seq": torch.stack([sample["icd_seq"] for sample in batch]),
            "lab_seq": torch.stack([sample["lab_seq"] for sample in batch]),
            "lab_mask": torch.stack([sample["lab_mask"] for sample in batch]),
            "time_intervals": torch.stack([sample["time_intervals"] for sample in batch]),
            "elapsed_time": torch.stack([sample["elapsed_time"] for sample in batch]),
            "visit_mask": torch.stack([sample["visit_mask"] for sample in batch]),
            "demo": torch.stack([sample["demo"] for sample in batch]),
            "targets": torch.stack([sample["targets"] for sample in batch]),
            "target_masks": torch.stack([sample["target_masks"] for sample in batch]),
            "survival_time": torch.stack([sample["survival_time"] for sample in batch]),
            "survival_event": torch.stack([sample["survival_event"] for sample in batch]),
            "hard_negative": torch.stack([sample["hard_negative"] for sample in batch]),
            "hard_negative_tags": torch.stack([sample["hard_negative_tags"] for sample in batch]),
            "target_like_features": torch.stack([sample["target_like_features"] for sample in batch]),
            "recent_acute_indicator": torch.stack([sample["recent_acute_indicator"] for sample in batch]),
            "has_any_note": torch.stack([sample["has_any_note"] for sample in batch]),
            "concept_targets": torch.stack([sample["concept_targets"] for sample in batch]),
            "concept_mask": torch.stack([sample["concept_mask"] for sample in batch]),
            "prior_targets": torch.stack([sample["prior_targets"] for sample in batch]),
            "prior_mask": torch.stack([sample["prior_mask"] for sample in batch]),
        }
        texts = [sample["rationale_text"] for sample in batch]
        enc = tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=max_reason_len,
            return_tensors="pt",
        )
        out["reason_ids"] = enc["input_ids"]
        out["reason_mask"] = enc["attention_mask"]
        if use_notes:
            if str(note_mode).lower() == "visit":
                num_visits = out["icd_seq"].shape[1]
                visit_texts = []
                visit_present = []
                for sample in batch:
                    texts = list(sample.get("visit_note_texts", [""] * num_visits))
                    if len(texts) < num_visits:
                        texts.extend([""] * (num_visits - len(texts)))
                    elif len(texts) > num_visits:
                        texts = texts[:num_visits]
                    visit_texts.extend(texts)
                    visit_present.extend([1 if str(text).strip() else 0 for text in texts])
                note_enc = tokenizer(
                    visit_texts,
                    padding=True,
                    truncation=True,
                    max_length=max_note_len,
                    return_tensors="pt",
                )
                batch_size = len(batch)
                note_ids = note_enc["input_ids"].view(batch_size, num_visits, -1)
                note_mask = note_enc["attention_mask"].view(batch_size, num_visits, -1)
                present = torch.tensor(visit_present, dtype=note_mask.dtype).view(batch_size, num_visits, 1)
                out["note_ids"] = note_ids
                out["note_mask"] = note_mask * present
            else:
                note_texts = [sample.get("note_text", "") for sample in batch]
                note_enc = tokenizer(
                    note_texts,
                    padding=True,
                    truncation=True,
                    max_length=max_note_len,
                    return_tensors="pt",
                )
                out["note_ids"] = note_enc["input_ids"]
                out["note_mask"] = note_enc["attention_mask"]
        return out

    return collate


class CARERBenchmarkTrainer:
    def __init__(
        self,
        model,
        train_ds,
        val_ds,
        config,
        logger,
        fold_id,
        output_dir,
        tokenizer,
        model_name: str = "carer",
    ):
        self.model = model
        self.train_ds = train_ds
        self.val_ds = val_ds
        self.cfg = config
        self.logger = logger
        self.fold_id = fold_id
        self.model_name = model_name
        self.tokenizer = tokenizer

        train_cfg = config["training"]
        requested_device = str(train_cfg.get("device", "cuda")).lower()
        if requested_device == "cuda" and torch.cuda.is_available():
            self.device = torch.device("cuda")
        else:
            self.device = torch.device("cpu")
        self.model.to(self.device)

        self.out_dir = output_dir
        self.model_dir = os.path.join(output_dir, "models")
        self.pred_dir = os.path.join(output_dir, "predictions")
        self.res_dir = os.path.join(output_dir, "results")
        os.makedirs(self.model_dir, exist_ok=True)
        os.makedirs(self.pred_dir, exist_ok=True)
        os.makedirs(self.res_dir, exist_ok=True)

        self.batch_size = int(train_cfg["batch_size"])
        self.epochs = int(train_cfg["epochs"])
        self.patience = int(train_cfg.get("early_stopping_patience", train_cfg.get("patience", 10)))
        self.grad_clip = float(train_cfg.get("grad_clip", 1.0))
        self.num_workers = int(train_cfg.get("num_workers", 0))
        self.max_reason_tokens = int(train_cfg.get("max_reason_tokens", 2048))
        self.max_note_tokens = int(train_cfg.get("max_note_tokens", 1536))
        self.use_notes = bool(config["model"].get("use_notes", False))
        self.note_mode = str(config["model"].get("note_mode", "patient")).strip().lower()
        self.collate_fn = make_collate(
            tokenizer,
            max_reason_len=self.max_reason_tokens,
            use_notes=self.use_notes,
            max_note_len=self.max_note_tokens,
            note_mode=self.note_mode,
        )

        self.optimizer = AdamW(
            self.model.parameters(),
            lr=float(train_cfg["learning_rate"]),
            weight_decay=float(train_cfg.get("weight_decay", 1e-5)),
        )
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=self.epochs,
            eta_min=1e-6,
        )

        # pos_weight: explicit value > "auto" computed from train labels > none.
        pos_weight_cfg = train_cfg.get("pos_weight")
        pos_weight_value: float | None = None
        if pos_weight_cfg is not None:
            if isinstance(pos_weight_cfg, str) and pos_weight_cfg.lower() == "auto":
                labels = np.asarray(train_ds.labels, dtype=np.int64)
                n_pos = int((labels == 1).sum())
                n_neg = int((labels == 0).sum())
                if n_pos > 0:
                    pos_weight_value = float(n_neg) / float(n_pos)
            else:
                try:
                    pos_weight_value = float(pos_weight_cfg)
                except (TypeError, ValueError):
                    pos_weight_value = None
        if pos_weight_value is not None:
            self.logger.info(
                f"BCE pos_weight={pos_weight_value:.4f} (positives weighted up for class imbalance)"
            )
        self.criterion = CARERLoss(
            gamma=float(train_cfg.get("gamma", 0.1)),
            pos_weight=pos_weight_value,
        ).to(self.device)

        self.best_auc = -1.0
        self.best_state = None
        self.history = []
        self.start_epoch = 0
        self.patience_counter = 0
        self.resume_path = train_cfg.get("resume_path")

    def _compute_loss(self, out: dict, batch: dict) -> dict[str, torch.Tensor]:
        loss = self.criterion(out["logits"], batch["targets"], out["z_e"], out["z_r"])
        aux_total = torch.zeros_like(loss["total"])
        aux_terms = out.get("aux_loss_terms", {}) or {}
        aux_weights = out.get("aux_loss_weights", {}) or {}
        for name, raw_value in aux_terms.items():
            if raw_value is None:
                continue
            weighted_value = raw_value * float(aux_weights.get(name, 1.0))
            loss[f"aux_{name}"] = weighted_value
            aux_total = aux_total + weighted_value
        loss["aux"] = aux_total
        loss["total"] = loss["total"] + aux_total
        return loss

    def _get_loader(self, dataset, shuffle: bool = False):
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=shuffle,
            num_workers=self.num_workers,
            pin_memory=torch.cuda.is_available(),
            collate_fn=self.collate_fn,
        )

    def _move_batch(self, batch: dict) -> dict:
        return {
            key: value.to(self.device) if isinstance(value, torch.Tensor) else value
            for key, value in batch.items()
        }

    def _resolve_resume_path(self) -> str | None:
        """Pick a checkpoint to resume from.

        Priority: explicit `resume_path` (if it equals 'auto', auto-detect) >
        `<model_dir>/carer_fold_<id>_last.pth` > `<model_dir>/carer_fold_<id>_best.pth`.
        Returns None if no checkpoint should be loaded.
        """
        explicit = self.resume_path
        if explicit and explicit != "auto":
            return explicit if os.path.exists(explicit) else None
        if explicit is None:
            return None
        # explicit == 'auto' => prefer last.pth, else best.pth
        last_path = os.path.join(self.model_dir, f"carer_fold_{self.fold_id}_last.pth")
        best_path = os.path.join(self.model_dir, f"carer_fold_{self.fold_id}_best.pth")
        if os.path.exists(last_path):
            return last_path
        if os.path.exists(best_path):
            return best_path
        return None

    def _try_resume(self) -> None:
        path = self._resolve_resume_path()
        if not path:
            return
        # Checkpoints are saved by this trainer (trusted) and contain numpy
        # arrays from sklearn metrics (e.g. ConfusionMatrix), so weights_only
        # restricted unpickling cannot load them. Force the legacy mode.
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        if "model" not in ckpt:
            self.logger.warning(f"Checkpoint at {path} has no 'model' key — skipping resume.")
            return
        # Allow resuming across small model surgery (e.g. new heads added).
        missing, unexpected = self.model.load_state_dict(ckpt["model"], strict=False)
        if missing:
            self.logger.warning(f"Resume: missing keys ({len(missing)}) — first 3: {missing[:3]}")
        if unexpected:
            self.logger.warning(f"Resume: unexpected keys ({len(unexpected)}) — first 3: {unexpected[:3]}")

        # Optimizer / scheduler may not be present in older "best.pth" snapshots.
        if "optimizer" in ckpt:
            try:
                self.optimizer.load_state_dict(ckpt["optimizer"])
                self.logger.info("Resume: optimizer state restored.")
            except Exception as exc:
                self.logger.warning(f"Resume: failed to load optimizer state ({exc}); continuing fresh.")
        if "scheduler" in ckpt:
            try:
                self.scheduler.load_state_dict(ckpt["scheduler"])
                self.logger.info("Resume: scheduler state restored.")
            except Exception as exc:
                self.logger.warning(f"Resume: failed to load scheduler state ({exc}); continuing fresh.")

        last_epoch = int(ckpt.get("epoch", -1))
        self.start_epoch = last_epoch + 1
        # Track best AUC + best snapshot so resume runs do not overwrite a
        # better checkpoint with worse later epochs.
        ckpt_metrics = ckpt.get("metrics") or {}
        self.best_auc = float(
            ckpt.get("best_auc", ckpt_metrics.get("AUC", -1.0))
        )
        self.best_state = ckpt.get("best_state") or {
            "epoch": last_epoch,
            "model": ckpt["model"],
            "metrics": ckpt_metrics,
        }
        self.history = list(ckpt.get("history") or [])
        self.patience_counter = int(ckpt.get("patience_counter", 0))
        self.logger.info(
            f"Resumed from {path} | next_epoch={self.start_epoch} | "
            f"best_auc={self.best_auc:.4f} | history_len={len(self.history)}"
        )

    def _save_last_checkpoint(self, epoch: int, val_metrics: dict, patience_counter: int) -> None:
        """Persist a 'last' checkpoint after every epoch so we can resume cleanly."""
        last_path = os.path.join(self.model_dir, f"carer_fold_{self.fold_id}_last.pth")
        try:
            torch.save(
                {
                    "epoch": epoch,
                    "model": self.model.state_dict(),
                    "optimizer": self.optimizer.state_dict(),
                    "scheduler": self.scheduler.state_dict(),
                    "best_auc": self.best_auc,
                    "best_state": self.best_state,
                    "history": self.history,
                    "patience_counter": patience_counter,
                    "metrics": val_metrics,
                },
                last_path,
            )
        except Exception as exc:  # disk full / permission etc.
            self.logger.warning(f"Failed to save last checkpoint at {last_path}: {exc}")

    def train(self):
        train_loader = self._get_loader(self.train_ds, shuffle=True)
        val_loader = self._get_loader(self.val_ds, shuffle=False)

        self.logger.info(
            f"Fold {self.fold_id} | device={self.device} | train={len(self.train_ds)} | val={len(self.val_ds)}"
        )

        self._try_resume()
        patience_counter = self.patience_counter
        for epoch in range(self.start_epoch, self.epochs):
            self.model.train()
            total = cls = align = aux = 0.0
            num_batches = 0

            for batch in train_loader:
                batch = self._move_batch(batch)
                if epoch == self.start_epoch and num_batches == 0:
                    msg = [
                        f"First batch shapes | icd_seq={tuple(batch['icd_seq'].shape)}",
                        f"lab_seq={tuple(batch['lab_seq'].shape)}",
                        f"reason_ids={tuple(batch['reason_ids'].shape)}",
                    ]
                    if "note_ids" in batch:
                        msg.append(f"note_ids={tuple(batch['note_ids'].shape)}")
                    self.logger.info(" | ".join(msg))
                self.optimizer.zero_grad()
                out = self.model(batch)
                loss = self._compute_loss(out, batch)
                loss["total"].backward()
                if self.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                self.optimizer.step()

                total += float(loss["total"].item())
                cls += float(loss["cls"].item())
                align += float(loss["align"].item())
                aux += float(loss["aux"].item())
                num_batches += 1

            train_loss = total / max(num_batches, 1)
            train_cls = cls / max(num_batches, 1)
            train_align = align / max(num_batches, 1)
            train_aux = aux / max(num_batches, 1)
            val_metrics, val_loss = self.evaluate(val_loader)

            self.history.append(
                {
                    "epoch": epoch,
                    "train_loss": train_loss,
                    "train_cls": train_cls,
                    "train_align": train_align,
                    "train_aux": train_aux,
                    "val_loss": val_loss,
                    **val_metrics,
                }
            )
            self.logger.info(
                f"[Fold {self.fold_id}][Ep {epoch:02d}] "
                f"Train Loss: {train_loss:.4f} | Train Cls: {train_cls:.4f} | "
                f"Train Align: {train_align:.4f} | Train Aux: {train_aux:.4f} | "
                f"Val Loss: {val_loss:.4f} | "
                f"AUC: {val_metrics['AUC']:.4f} | F1: {val_metrics['F1']:.4f} | "
                f"Acc: {val_metrics['Accuracy']:.4f} | "
                f"Precision: {val_metrics['Precision']:.4f} | Recall: {val_metrics['Recall']:.4f}"
            )

            if val_metrics["AUC"] > self.best_auc:
                self.best_auc = val_metrics["AUC"]
                self.best_state = {
                    "epoch": epoch,
                    "model": self.model.state_dict(),
                    "metrics": val_metrics,
                }
                self._save_checkpoint()
                patience_counter = 0
            else:
                patience_counter += 1

            # Always save a 'last' checkpoint so a crash or preemption can be
            # resumed without losing optimizer/scheduler state.
            self._save_last_checkpoint(epoch, val_metrics, patience_counter)

            if patience_counter >= self.patience:
                self.logger.info(
                    f"Early stopping at epoch {epoch + 1} (patience={self.patience})"
                )
                break

            self.scheduler.step()

        if self.best_state:
            self.model.load_state_dict(self.best_state["model"])
        self._save_history()
        return self.best_auc

    @torch.no_grad()
    def evaluate(self, loader):
        self.model.eval()
        total_loss = 0.0
        all_scores = []
        all_labels = []

        for batch in loader:
            batch = self._move_batch(batch)
            out = self.model(batch)
            loss = self._compute_loss(out, batch)
            total_loss += float(loss["total"].item())

            scores = torch.sigmoid(out["logits"]).view(-1)
            all_scores.append(scores.cpu().numpy())
            all_labels.append(batch["targets"].view(-1).cpu().numpy().astype(np.int64))

        y_true = np.concatenate(all_labels) if all_labels else np.zeros((0,), dtype=np.int64)
        y_score = np.concatenate(all_scores) if all_scores else np.zeros((0,), dtype=np.float32)
        y_prob = np.stack([1.0 - y_score, y_score], axis=1) if len(y_score) else np.zeros((0, 2))
        y_pred = (y_score >= 0.5).astype(np.int64)
        metrics = compute_classification_metrics(y_true, y_pred, y_prob, num_classes=2)
        return metrics, total_loss / max(len(loader), 1)

    @torch.no_grad()
    def save_predictions(self, loader, meta_df: pd.DataFrame):
        self.model.eval()
        all_scores = []
        all_labels = []
        all_idxs = []

        for batch in loader:
            batch = self._move_batch(batch)
            out = self.model(batch)
            scores = torch.sigmoid(out["logits"]).view(-1)
            all_scores.append(scores.cpu().numpy())
            all_labels.extend(batch["targets"].view(-1).cpu().numpy().astype(np.int64).tolist())
            all_idxs.extend(batch["idx"].cpu().numpy().astype(np.int64).tolist())

        if not all_scores:
            return

        y_score = np.concatenate(all_scores)
        y_prob = np.stack([1.0 - y_score, y_score], axis=1)
        y_pred = (y_score >= 0.5).astype(np.int64)

        data = {
            "idx": all_idxs,
            "y_true": all_labels,
            "y_pred": y_pred.tolist(),
        }
        for col_idx, col_name in enumerate(probability_columns(2)):
            data[col_name] = y_prob[:, col_idx]
        df = pd.DataFrame(data)
        df = df.merge(meta_df, on="idx", how="left")
        out_path = os.path.join(self.pred_dir, f"preds_fold_{self.fold_id}.csv")
        df.to_csv(out_path, index=False)

    def _save_checkpoint(self):
        path = os.path.join(self.model_dir, f"{self.model_name}_fold_{self.fold_id}_best.pth")
        torch.save(self.best_state, path)
        self.logger.info(f"Saved best checkpoint to: {path}")

    def _save_history(self):
        hist_df = pd.DataFrame(self.history)
        hist_path = os.path.join(self.res_dir, f"history_fold_{self.fold_id}.csv")
        hist_df.to_csv(hist_path, index=False)

        if not self.best_state:
            return
        metrics = self.best_state["metrics"].copy()
        cm = metrics.pop("ConfusionMatrix", None)
        if cm is not None:
            self._save_confusion_matrix(cm)
        metrics_path = os.path.join(self.res_dir, f"metrics_fold_{self.fold_id}.json")
        with open(metrics_path, "w") as f:
            json.dump(metrics, f, indent=2)

    def _save_confusion_matrix(self, cm):
        cm_path = os.path.join(self.res_dir, f"confusion_matrix_fold_{self.fold_id}.csv")
        pd.DataFrame(cm, index=class_labels(2), columns=class_labels(2)).to_csv(cm_path)

        plt.figure(figsize=(4, 4))
        plt.imshow(cm, interpolation="nearest", cmap="Blues")
        plt.title(f"Confusion Matrix Fold {self.fold_id}")
        plt.colorbar()
        tick_marks = np.arange(2)
        plt.xticks(tick_marks, class_labels(2))
        plt.yticks(tick_marks, class_labels(2))
        plt.xlabel("Predicted")
        plt.ylabel("True")
        plt.tight_layout()
        img_path = os.path.join(self.res_dir, f"confusion_matrix_fold_{self.fold_id}.png")
        plt.savefig(img_path, dpi=200)
        plt.close()



class CARERMultiHorizonTrainer:
    def __init__(
        self,
        model,
        train_ds,
        val_ds,
        config,
        logger,
        fold_id,
        output_dir,
        tokenizer,
        horizon_keys: list[str],
        model_name: str = "carer",
    ):
        self.model = model
        self.train_ds = train_ds
        self.val_ds = val_ds
        self.cfg = config
        self.logger = logger
        self.fold_id = int(fold_id)
        self.output_dir = output_dir
        self.tokenizer = tokenizer
        self.horizon_keys = list(horizon_keys)
        self.model_name = model_name

        train_cfg = config["training"]
        requested_device = str(train_cfg.get("device", "cuda")).lower()
        self.device = torch.device("cuda" if requested_device == "cuda" and torch.cuda.is_available() else "cpu")
        self.model.to(self.device)

        self.model_dir = os.path.join(output_dir, "models")
        self.pred_dir = os.path.join(output_dir, "predictions")
        self.res_dir = os.path.join(output_dir, "results")
        os.makedirs(self.model_dir, exist_ok=True)
        os.makedirs(self.pred_dir, exist_ok=True)
        os.makedirs(self.res_dir, exist_ok=True)

        self.batch_size = int(train_cfg["batch_size"])
        self.epochs = int(train_cfg["epochs"])
        self.patience = int(train_cfg.get("early_stopping_patience", train_cfg.get("patience", 5)))
        self.grad_clip = float(train_cfg.get("grad_clip", 1.0))
        self.num_workers = int(train_cfg.get("num_workers", 0))
        self.max_reason_tokens = int(train_cfg.get("max_reason_tokens", 8))
        self.max_note_tokens = int(train_cfg.get("max_note_tokens", 384))
        self.use_notes = bool(config["model"].get("use_notes", False))
        self.note_mode = str(config["model"].get("note_mode", "patient")).strip().lower()
        self.selection_metric = str(train_cfg.get("selection_metric", "macro_AUPRC"))
        self.threshold = float(train_cfg.get("threshold", 0.5))
        self.gamma = float(train_cfg.get("gamma", 0.0))
        loss_cfg = dict(config.get("loss", {}) or {})
        model_cfg = dict(config.get("model", {}) or {})
        objective = str(loss_cfg.get("objective", "bce")).strip().lower()
        model_type = str(model_cfg.get("type", "")).strip().lower()
        self.additional_baseline_objective = (
            objective in {"discrete_hazard", "deephit_single"}
            or model_type in ADDITIONAL_BASELINE_TYPES
        )
        default_head = "bce" if model_type == "haced_rank_carer" else "survival"
        head_type = str(model_cfg.get("prediction_head", default_head)).strip().lower()
        self.use_survival_loss = objective in {"survival", "piecewise_exponential"} or (
            model_type in {"haced_surv_carer", "haced_rank_carer"}
            and head_type == "survival"
            and objective != "bce"
        )
        self.horizon_loss_weight = float(
            loss_cfg.get("horizon_loss_weight", train_cfg.get("horizon_loss_weight", 0.10 if self.use_survival_loss else 1.0))
        )
        horizon_days = list(config.get("task", {}).get("horizons_days", [7, 30, 90, 180, 365]))
        self.additional_objective = objective
        self.horizon_days = horizon_days
        self.deephit_alpha = float(loss_cfg.get("deephit_alpha", 0.2))
        self.deephit_sigma = float(loss_cfg.get("deephit_sigma", 0.1))
        self.survival_criterion = PiecewiseExponentialSurvivalLoss(horizon_days).to(self.device)
        self.collate_fn = make_collate(
            tokenizer,
            max_reason_len=self.max_reason_tokens,
            use_notes=self.use_notes,
            max_note_len=self.max_note_tokens,
            note_mode=self.note_mode,
        )

        pos_weight = None
        pos_weight_cfg = train_cfg.get("pos_weight", "auto")
        if isinstance(pos_weight_cfg, str) and pos_weight_cfg.lower() == "auto":
            pos_weight = compute_pos_weight(train_ds.labels, train_ds.label_masks)
            self.logger.info(f"Multi-horizon BCE pos_weight={pos_weight.round(4).tolist()}")
        elif pos_weight_cfg is not None:
            pos_weight = np.asarray(pos_weight_cfg, dtype=np.float32)
        self.criterion = MaskedMultiHorizonBCELoss(
            pos_weight=pos_weight,
            monotonic_weight=float(config.get("loss", {}).get("monotonic_weight", train_cfg.get("monotonic_weight", 0.0))),
        ).to(self.device)
        self.optimizer = AdamW(
            self.model.parameters(),
            lr=float(train_cfg["learning_rate"]),
            weight_decay=float(train_cfg.get("weight_decay", 1e-5)),
        )
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=max(int(self.epochs), 1),
            eta_min=float(train_cfg.get("eta_min", 1e-6)),
        )
        self.best_score = -1.0
        self.best_state = None
        self.history = []
        self.start_epoch = 0
        self.patience_counter = 0
        self.resume_path = train_cfg.get("resume_path")

    def _get_loader(self, dataset, shuffle: bool = False):
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=shuffle,
            num_workers=self.num_workers,
            pin_memory=torch.cuda.is_available(),
            collate_fn=self.collate_fn,
        )

    def _move_batch(self, batch: dict) -> dict:
        return {key: value.to(self.device) if isinstance(value, torch.Tensor) else value for key, value in batch.items()}

    def _snapshot_model_state(self) -> dict[str, torch.Tensor]:
        return {
            name: tensor.detach().cpu().clone()
            for name, tensor in self.model.state_dict().items()
        }

    def _resolve_resume_path(self) -> str | None:
        explicit = self.resume_path
        if explicit is None:
            return None
        if isinstance(explicit, str) and explicit.strip().lower() == "auto":
            last_path = os.path.join(self.model_dir, f"{self.model_name}_fold_{self.fold_id}_last.pth")
            best_path = os.path.join(self.model_dir, f"{self.model_name}_fold_{self.fold_id}_best.pth")
            if os.path.exists(last_path):
                return last_path
            if os.path.exists(best_path):
                return best_path
            return None
        explicit_path = str(explicit)
        return explicit_path if os.path.exists(explicit_path) else None

    def _try_resume(self) -> None:
        path = self._resolve_resume_path()
        if not path:
            if self.resume_path is not None:
                self.logger.warning(f"Resume requested, but no checkpoint found for fold {self.fold_id}.")
            return
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        if not isinstance(ckpt, dict) or "model" not in ckpt:
            self.logger.warning(f"Checkpoint at {path} has no 'model' key; skipping resume.")
            return

        missing, unexpected = self.model.load_state_dict(ckpt["model"], strict=False)
        if missing:
            self.logger.warning(f"Resume: missing keys ({len(missing)}) first={missing[:3]}")
        if unexpected:
            self.logger.warning(f"Resume: unexpected keys ({len(unexpected)}) first={unexpected[:3]}")

        optimizer_restored = False
        if "optimizer" in ckpt:
            try:
                self.optimizer.load_state_dict(ckpt["optimizer"])
                optimizer_restored = True
            except Exception as exc:
                self.logger.warning(f"Resume: could not restore optimizer state ({exc}); continuing with fresh optimizer.")
        scheduler_restored = False
        if "scheduler" in ckpt:
            try:
                self.scheduler.load_state_dict(ckpt["scheduler"])
                scheduler_restored = True
            except Exception as exc:
                self.logger.warning(f"Resume: could not restore scheduler state ({exc}); continuing with fresh scheduler.")

        last_epoch = int(ckpt.get("epoch", -1))
        self.start_epoch = max(last_epoch + 1, 0)
        metrics = ckpt.get("metrics") or {}
        self.best_state = ckpt.get("best_state") or {
            "epoch": last_epoch,
            "model": ckpt["model"],
            "metrics": metrics,
        }
        best_metrics = (self.best_state or {}).get("metrics") or metrics
        try:
            self.best_score = float(ckpt.get("best_score", metrics_for_selection(best_metrics, self.selection_metric)))
        except Exception:
            self.best_score = -1.0
        self.history = list(ckpt.get("history") or [])
        self.patience_counter = int(ckpt.get("patience_counter", 0))
        self.logger.info(
            f"Resumed from {path} | next_epoch={self.start_epoch} | "
            f"best_score={self.best_score:.4f} | history_len={len(self.history)} | "
            f"optimizer_restored={optimizer_restored} | scheduler_restored={scheduler_restored}"
        )

    def _save_last_checkpoint(self, epoch: int, val_metrics: dict, patience_counter: int) -> None:
        path = os.path.join(self.model_dir, f"{self.model_name}_fold_{self.fold_id}_last.pth")
        torch.save(
            {
                "epoch": int(epoch),
                "model": self.model.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "scheduler": self.scheduler.state_dict(),
                "best_score": float(self.best_score),
                "best_state": self.best_state,
                "history": self.history,
                "patience_counter": int(patience_counter),
                "metrics": val_metrics,
                "selection_metric": self.selection_metric,
                "horizon_keys": self.horizon_keys,
            },
            path,
        )

    def _compute_loss(self, out: dict, batch: dict) -> dict[str, torch.Tensor]:
        if self.additional_baseline_objective:
            return compute_additional_baseline_loss(
                out=out,
                batch=batch,
                objective=self.additional_objective,
                bce_criterion=self.criterion,
                horizon_days=self.horizon_days,
                deephit_alpha=self.deephit_alpha,
                deephit_sigma=self.deephit_sigma,
            )
        horizon_loss = self.criterion(out["logits"], batch["targets"].float(), batch["target_masks"].float())
        survival_loss = horizon_loss.new_zeros(())
        if self.use_survival_loss and "interval_hazard" in out:
            survival_loss = self.survival_criterion(
                out["interval_hazard"],
                batch["survival_time"].float(),
                batch["survival_event"].float(),
            )
            cls_loss = survival_loss + self.horizon_loss_weight * horizon_loss
        else:
            cls_loss = horizon_loss
        align_loss = cls_loss.new_zeros(())
        if self.gamma > 0 and "z_e" in out and "z_r" in out:
            align_loss = torch.mean(torch.square(out["z_e"] - out["z_r"]))
        aux_total = cls_loss.new_zeros(())
        loss = {
            "cls": cls_loss,
            "survival": survival_loss,
            "horizon": horizon_loss,
            "align": self.gamma * align_loss,
        }
        for name, raw_value in (out.get("aux_loss_terms", {}) or {}).items():
            if raw_value is None:
                continue
            weighted = raw_value * float((out.get("aux_loss_weights", {}) or {}).get(name, 1.0))
            loss[f"aux_{name}"] = weighted
            aux_total = aux_total + weighted
        loss["aux"] = aux_total
        loss["total"] = cls_loss + self.gamma * align_loss + aux_total
        return loss

    def train(self):
        train_loader = self._get_loader(self.train_ds, shuffle=True)
        val_loader = self._get_loader(self.val_ds, shuffle=False)
        self.logger.info(
            f"Fold {self.fold_id} | device={self.device} | train={len(self.train_ds)} | "
            f"val={len(self.val_ds)} | selection={self.selection_metric}"
        )
        self._try_resume()
        if self.start_epoch >= self.epochs:
            self.logger.info(
                f"Resume checkpoint already reached epoch {self.start_epoch}; "
                f"configured epochs={self.epochs}. Nothing left to train."
            )
            if self.best_state:
                self.model.load_state_dict(self.best_state["model"])
            self._save_history()
            return self.best_score

        patience_counter = self.patience_counter
        for epoch in range(self.start_epoch, self.epochs):
            self.model.train()
            total = cls = aux = align = 0.0
            num_batches = 0
            for batch in train_loader:
                batch = self._move_batch(batch)
                if epoch == self.start_epoch and num_batches == 0:
                    msg = [
                        f"First batch shapes | icd_seq={tuple(batch['icd_seq'].shape)}",
                        f"targets={tuple(batch['targets'].shape)}",
                    ]
                    if "note_ids" in batch:
                        msg.append(f"note_ids={tuple(batch['note_ids'].shape)}")
                    self.logger.info(" | ".join(msg))
                self.optimizer.zero_grad()
                out = self.model(batch)
                losses = self._compute_loss(out, batch)
                losses["total"].backward()
                if self.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                self.optimizer.step()
                total += float(losses["total"].item())
                cls += float(losses["cls"].item())
                align += float(losses["align"].item())
                aux += float(losses["aux"].item())
                num_batches += 1
            self.scheduler.step()
            train_loss = total / max(num_batches, 1)
            val_metrics, val_loss = self.evaluate(val_loader)
            score = metrics_for_selection(val_metrics, self.selection_metric)
            self.history.append(
                {
                    "epoch": epoch,
                    "train_loss": train_loss,
                    "train_cls": cls / max(num_batches, 1),
                    "train_align": align / max(num_batches, 1),
                    "train_aux": aux / max(num_batches, 1),
                    "val_loss": val_loss,
                    **val_metrics["macro"],
                }
            )
            self.logger.info(
                f"[Fold {self.fold_id}][Ep {epoch:02d}] train={train_loss:.4f} "
                f"val={val_loss:.4f} macro_AUPRC={val_metrics['macro']['macro_AUPRC']:.4f} "
                f"macro_AUC={val_metrics['macro']['macro_AUC']:.4f}"
            )
            if score > self.best_score:
                self.best_score = score
                self.best_state = {
                    "epoch": epoch,
                    "model": self._snapshot_model_state(),
                    "metrics": val_metrics,
                }
                self._save_checkpoint()
                patience_counter = 0
            else:
                patience_counter += 1
            self._save_last_checkpoint(epoch, val_metrics, patience_counter)
            if patience_counter >= self.patience:
                self.logger.info(f"Early stopping at epoch {epoch + 1} (patience={self.patience})")
                break
        if self.best_state:
            self.model.load_state_dict(self.best_state["model"])
        self._save_history()
        return self.best_score

    @torch.no_grad()
    def evaluate(self, loader):
        self.model.eval()
        total_loss = 0.0
        all_scores, all_labels, all_masks = [], [], []
        for batch in loader:
            batch = self._move_batch(batch)
            out = self.model(batch)
            loss = self._compute_loss(out, batch)
            total_loss += float(loss["total"].item())
            probs = out.get("probabilities")
            if probs is None:
                probs = torch.sigmoid(out["logits"])
            all_scores.append(probs.cpu().numpy())
            all_labels.append(batch["targets"].cpu().numpy())
            all_masks.append(batch["target_masks"].cpu().numpy())
        scores = np.vstack(all_scores) if all_scores else np.zeros((0, len(self.horizon_keys)), dtype=np.float32)
        labels = np.vstack(all_labels) if all_labels else np.zeros_like(scores)
        masks = np.vstack(all_masks) if all_masks else np.zeros_like(scores)
        metrics = compute_multihorizon_metrics(labels, masks, scores, self.horizon_keys, threshold=self.threshold)
        return metrics, total_loss / max(len(loader), 1)

    @torch.no_grad()
    def save_predictions(self, loader, meta_df: pd.DataFrame):
        self.model.eval()
        all_scores, all_labels, all_masks, all_idxs = [], [], [], []
        all_hazards, all_gates, all_pmfs = [], [], []
        for batch in loader:
            batch = self._move_batch(batch)
            out = self.model(batch)
            probs = out.get("probabilities")
            if probs is None:
                probs = torch.sigmoid(out["logits"])
            all_scores.append(probs.cpu().numpy())
            all_labels.append(batch["targets"].cpu().numpy())
            all_masks.append(batch["target_masks"].cpu().numpy())
            all_idxs.extend(batch["idx"].cpu().numpy().astype(np.int64).tolist())
            if "interval_hazard" in out:
                all_hazards.append(out["interval_hazard"].cpu().numpy())
            if "stream_gate" in out:
                all_gates.append(out["stream_gate"].cpu().numpy())
            if "pmf" in out:
                all_pmfs.append(out["pmf"].cpu().numpy())
        if not all_scores:
            return
        df = build_prediction_frame(
            idxs=np.asarray(all_idxs, dtype=np.int64),
            labels=np.vstack(all_labels),
            masks=np.vstack(all_masks),
            scores=np.vstack(all_scores),
            horizon_keys=self.horizon_keys,
            meta_df=meta_df,
            threshold=self.threshold,
        )
        if all_hazards:
            hazards = np.vstack(all_hazards)
            for h, key in enumerate(self.horizon_keys):
                df[f"hazard_{key}"] = hazards[:, h].astype(np.float32)
        if all_gates:
            gates = np.vstack(all_gates)
            for h, key in enumerate(self.horizon_keys):
                df[f"gate_chronic_{key}"] = gates[:, h, 0].astype(np.float32)
                df[f"gate_acute_{key}"] = gates[:, h, 1].astype(np.float32)
                df[f"gate_historical_{key}"] = gates[:, h, 2].astype(np.float32)
        if all_pmfs:
            pmfs = np.vstack(all_pmfs)
            for h, key in enumerate(self.horizon_keys):
                df[f"pmf_{key}"] = pmfs[:, h].astype(np.float32)
        df.to_csv(os.path.join(self.pred_dir, f"preds_fold_{self.fold_id}.csv"), index=False)

    def _save_checkpoint(self):
        path = os.path.join(self.model_dir, f"{self.model_name}_fold_{self.fold_id}_best.pth")
        torch.save(self.best_state, path)
        self.logger.info(f"Saved best checkpoint to: {path}")

    def _save_history(self):
        pd.DataFrame(self.history).to_csv(os.path.join(self.res_dir, f"history_fold_{self.fold_id}.csv"), index=False)
        if self.best_state:
            save_multihorizon_metrics(self.best_state["metrics"], self.res_dir, prefix="val", fold_id=self.fold_id)

def build_carer_model(
    config: dict,
    num_icd_codes: int,
    num_lab_items: int,
    demo_input_dim: int,
    output_dim: int | None = None,
):
    model_cfg = config["model"]
    model_type = str(model_cfg.get("type", "carer")).strip().lower()
    if model_type in ADDITIONAL_BASELINE_TYPES:
        return build_additional_baseline_model(
            config=config,
            num_icd_codes=num_icd_codes,
            num_lab_items=num_lab_items,
            demo_input_dim=demo_input_dim,
            output_dim=int(output_dim if output_dim is not None else model_cfg.get("output_dim", 1)),
        )
    pretrained_kwargs = dict(model_cfg.get("pretrained_kwargs", {}) or {})
    common_kwargs = dict(
        num_icd_codes=num_icd_codes,
        num_lab_items=num_lab_items,
        demo_input_dim=demo_input_dim,
        num_classes=int(output_dim if output_dim is not None else model_cfg.get("output_dim", 1)),
        embed_dim=int(model_cfg.get("icd_embed_dim", 64)),
        hidden_dim=int(model_cfg.get("hidden_dim", 256)),
        dropout=float(model_cfg.get("dropout", 0.3)),
        longformer_name=str(model_cfg["clinical_longformer"]),
        use_notes=bool(model_cfg.get("use_notes", False)),
        max_visits=int(config["data"].get("max_visits", 50)),
        freeze_reason_layers=int(model_cfg.get("freeze_reason_layers", 9)),
        pretrained_kwargs=pretrained_kwargs,
    )
    if model_type == "haced_ts_carer":
        prediction_head = str(model_cfg.get("prediction_head", "bce"))
        return HACEDTemporallySeparatedCARERModel(
            **common_kwargs,
            time_attn_dim=int(model_cfg.get("time_attn_dim", common_kwargs["embed_dim"])),
            transformer_heads=int(model_cfg.get("transformer_heads", 4)),
            transformer_layers=int(model_cfg.get("transformer_layers", 1)),
            use_rationale=bool(config.get("rationale", {}).get("enabled", False)),
            horizon_days=list(config.get("task", {}).get("horizons_days", [7, 30, 90, 180, 365])),
            prediction_head=prediction_head,
            hist_feature_dim=int(model_cfg.get("hist_feature_dim", len(TARGET_LIKE_FEATURE_NAMES))),
            acute_window_days=float(model_cfg.get("acute_window_days", 90.0)),
            chronic_window_days=float(model_cfg.get("chronic_window_days", 90.0)),
            expert_dropout_prob=float(model_cfg.get("expert_dropout_prob", 0.0)),
            gate_hidden_dim=model_cfg.get("gate_hidden_dim"),
            note_contrastive_weight=float(config["training"].get("note_contrastive_weight", 0.0)),
            temporal_age_weight=float(config["training"].get("temporal_age_weight", 0.0)),
            historical_cf_weight=0.0,
            pair_ranking_weight=float(config["training"].get("pair_ranking_weight", 0.0)),
            gate_prior_weight=0.0,
            decorrelation_weight=float(config["training"].get("decorrelation_weight", 0.0)),
            smoothness_weight=float(config["training"].get("smoothness_weight", 0.0)),
            contrastive_temperature=float(config["training"].get("contrastive_temperature", 0.10)),
            recent_window_days=float(config["training"].get("recent_window_days", 90.0)),
            age_shift_days=float(config["training"].get("age_shift_days", 180.0)),
            age_margin=float(config["training"].get("age_margin", 0.01)),
            short_margin=float(config["training"].get("short_margin", 0.01)),
            hist_neg_tau=float(config["training"].get("hist_neg_tau", 0.05)),
            hist_inv_weight=float(config["training"].get("hist_inv_weight", 0.25)),
            hist_pos_weight=float(config["training"].get("hist_pos_weight", 0.25)),
            pair_margin=float(config["training"].get("pair_margin", 0.02)),
            pair_ranking_horizons=config["training"].get("pair_ranking_horizons", None),
            initial_hazard_bias=float(config["training"].get("initial_hazard_bias", -8.0)),
        )
    if model_type in {"haced_surv_carer", "haced_rank_carer"}:
        prediction_head = str(
            model_cfg.get(
                "prediction_head",
                "bce" if model_type == "haced_rank_carer" else "survival",
            )
        )
        return HACEDSurvCARERModel(
            **common_kwargs,
            time_attn_dim=int(model_cfg.get("time_attn_dim", common_kwargs["embed_dim"])),
            transformer_heads=int(model_cfg.get("transformer_heads", 4)),
            transformer_layers=int(model_cfg.get("transformer_layers", 1)),
            use_rationale=bool(config.get("rationale", {}).get("enabled", False)),
            horizon_days=list(config.get("task", {}).get("horizons_days", [7, 30, 90, 180, 365])),
            prediction_head=prediction_head,
            hist_feature_dim=int(model_cfg.get("hist_feature_dim", len(TARGET_LIKE_FEATURE_NAMES))),
            use_evidence_decomposition=bool(model_cfg.get("use_evidence_decomposition", True)),
            use_chronic_stream=bool(model_cfg.get("use_chronic_stream", True)),
            use_acute_stream=bool(model_cfg.get("use_acute_stream", True)),
            use_historical_stream=bool(model_cfg.get("use_historical_stream", True)),
            note_contrastive_weight=float(config["training"].get("note_contrastive_weight", 0.05)),
            temporal_age_weight=float(config["training"].get("temporal_age_weight", 0.05)),
            historical_cf_weight=float(config["training"].get("historical_cf_weight", 0.05)),
            pair_ranking_weight=float(config["training"].get("pair_ranking_weight", 0.05)),
            gate_prior_weight=float(config["training"].get("gate_prior_weight", 0.01)),
            decorrelation_weight=float(config["training"].get("decorrelation_weight", 0.01)),
            smoothness_weight=float(config["training"].get("smoothness_weight", 0.001)),
            contrastive_temperature=float(config["training"].get("contrastive_temperature", 0.10)),
            recent_window_days=float(config["training"].get("recent_window_days", 90.0)),
            age_shift_days=float(config["training"].get("age_shift_days", 180.0)),
            age_margin=float(config["training"].get("age_margin", 0.01)),
            short_margin=float(config["training"].get("short_margin", 0.01)),
            hist_neg_tau=float(config["training"].get("hist_neg_tau", 0.05)),
            hist_inv_weight=float(config["training"].get("hist_inv_weight", 0.25)),
            hist_pos_weight=float(config["training"].get("hist_pos_weight", 0.25)),
            pair_margin=float(config["training"].get("pair_margin", 0.02)),
            pair_ranking_horizons=config["training"].get("pair_ranking_horizons", None),
            initial_hazard_bias=float(config["training"].get("initial_hazard_bias", -8.0)),
        )
    if model_type == "chrono_concept_carer":
        return ChronoConceptCARERModel(
            **common_kwargs,
            time_attn_dim=int(model_cfg.get("time_attn_dim", common_kwargs["embed_dim"])),
            transformer_heads=int(model_cfg.get("transformer_heads", 4)),
            transformer_layers=int(model_cfg.get("transformer_layers", 1)),
            use_rationale=bool(config.get("rationale", {}).get("enabled", True)),
            concept_names=list(model_cfg.get("concept_names", CHRONO_CONCEPT_NAMES)),
            use_concept_bottleneck=bool(model_cfg.get("use_concept_bottleneck", True)),
            use_dual_timescale=bool(model_cfg.get("use_dual_timescale", True)),
            use_prior_alignment=bool(model_cfg.get("use_prior_alignment", True)),
            use_chronic_branch=bool(model_cfg.get("use_chronic_branch", True)),
            use_acute_branch=bool(model_cfg.get("use_acute_branch", True)),
            concept_loss_weight=float(config["training"].get("concept_loss_weight", 0.15)),
            prior_loss_weight=float(config["training"].get("prior_loss_weight", 0.10)),
            gate_loss_weight=float(config["training"].get("gate_loss_weight", 0.01)),
        )
    if model_type == "latent_temporal_evidence_carer":
        return LatentTemporalEvidenceCARERModel(
            **common_kwargs,
            time_attn_dim=int(model_cfg.get("time_attn_dim", common_kwargs["embed_dim"])),
            transformer_heads=int(model_cfg.get("transformer_heads", 4)),
            transformer_layers=int(model_cfg.get("transformer_layers", 1)),
            use_rationale=bool(config.get("rationale", {}).get("enabled", False)),
            use_persistent_stream=bool(model_cfg.get("use_persistent_stream", True)),
            use_episodic_stream=bool(model_cfg.get("use_episodic_stream", True)),
            visit_note_contrastive_weight=float(
                config["training"].get("visit_note_contrastive_weight", 0.10)
            ),
            timeline_contrastive_weight=float(
                config["training"].get("timeline_contrastive_weight", 0.10)
            ),
            smoothness_weight=float(config["training"].get("smoothness_weight", 0.01)),
            sparsity_weight=float(config["training"].get("sparsity_weight", 0.01)),
            decorrelation_weight=float(config["training"].get("decorrelation_weight", 0.01)),
            contrastive_temperature=float(
                config["training"].get("contrastive_temperature", 0.10)
            ),
            timeline_margin=float(config["training"].get("timeline_margin", 0.10)),
            use_horizon_conditioned_gate=bool(model_cfg.get("use_horizon_conditioned_gate", False)),
            horizon_days=list(config.get("task", {}).get("horizons_days", [])),
        )
    if model_type == "timeaware_grounded_carer":
        return TimeAwareGroundedCARERModel(
            **common_kwargs,
            time_attn_dim=int(model_cfg.get("time_attn_dim", common_kwargs["embed_dim"])),
            transformer_heads=int(model_cfg.get("transformer_heads", 4)),
            transformer_layers=int(model_cfg.get("transformer_layers", 1)),
            use_rationale=bool(config.get("rationale", {}).get("enabled", True)),
        )
    return CARERModel(
        **common_kwargs,
        use_rationale=bool(config.get("rationale", {}).get("enabled", True)),
    )


def _build_demo_vector(visit: dict) -> np.ndarray:
    demo = visit.get("demographics", {}) if visit else {}
    age = float(demo.get("age", 0) or 0) / 100.0
    sex = str(demo.get("sex", demo.get("gender", "")) or "").upper().strip()
    if sex == "M":
        sex_vec = np.array([1.0, 0.0], dtype=np.float32)
    elif sex == "F":
        sex_vec = np.array([0.0, 1.0], dtype=np.float32)
    else:
        sex_vec = np.array([0.0, 0.0], dtype=np.float32)
    race = str(demo.get("race", "OTHER") or "OTHER").upper().strip()
    if race not in CANONICAL_RACE_CATEGORIES:
        race = "OTHER"
    race_vec = np.zeros((len(CANONICAL_RACE_CATEGORIES),), dtype=np.float32)
    race_vec[CANONICAL_RACE_CATEGORIES.index(race)] = 1.0
    return np.concatenate([np.array([age], dtype=np.float32), sex_vec, race_vec], axis=0)


def _parse_timestamp(value):
    if value in (None, "", np.nan):
        return None
    try:
        ts = pd.to_datetime(value)
    except Exception:
        return None
    if pd.isna(ts):
        return None
    return ts
