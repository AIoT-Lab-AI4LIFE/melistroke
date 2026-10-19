from __future__ import annotations

import json
import os
import re
import time
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset

from src.haced.clinical_features import (
    build_features, check_contract, days, feature_names, m1_mode, number, timestamp, validate_stats,
)

from src.haced.data import (
    CANONICAL_RACE_CATEGORIES,
    load_icd_vocab,
    resolve_patients_path,
    resolve_lab_names,
    truncate_visits,
)
from src.haced.multihorizon import (
    MaskedMultiHorizonBCELoss,
    build_prediction_frame,
    compute_multihorizon_metrics,
    compute_pos_weight,
    is_multihorizon_config,
    metrics_for_selection,
    resolve_horizon_keys,
    resolve_horizon_values,
    save_multihorizon_metrics,
)
from src.haced.metrics import (
    class_labels,
    compute_classification_metrics,
    probability_columns,
)
from src.haced.model import HACEDModel
from src.haced.sampling import HardNegativePairBatchSampler, ContextHorizonPairBatchSampler
from src.haced.m2 import GuardedAPSelector, accumulation_batches, history_context, null_logits, proper_nll
from src.haced.event_time import fit_event_time_contract, interval_supervision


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
class LoadedHACEDBundle:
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
    note_text_key: str = "notes",
) -> str:
    if note_text_key not in {"notes", "notes_vi"}:
        raise ValueError(f"Unsupported note_text_key={note_text_key!r}.")
    if note_text_key == "notes_vi" and note_text_key not in visit:
        raise ValueError("Vietnamese-note run encountered a visit without notes_vi; refusing English fallback.")
    if note_text_key == "notes" and visit.get("clinical_notes"):
        text = str(visit.get("clinical_notes", "")).strip()
        if note_char_per_visit is not None and note_char_per_visit > 0 and len(text) > note_char_per_visit:
            return text[:note_char_per_visit].rstrip() + "..."
        return text

    notes = visit.get(note_text_key, {}) or {}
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
    note_text_key: str = "notes",
) -> str:
    blocks: list[str] = []
    for visit_idx, visit in enumerate(visits, start=1):
        note = _visit_note_text(
            visit,
            note_sources=note_sources,
            note_char_per_visit=note_char_per_visit,
            note_text_key=note_text_key,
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
    note_text_key: str = "notes",
) -> list[str]:
    texts = [""] * int(max_visits)
    for visit_idx, visit in enumerate(visits[:max_visits]):
        texts[visit_idx] = _visit_note_text(
            visit,
            note_sources=note_sources,
            note_char_per_visit=note_char_per_visit,
            note_text_key=note_text_key,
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
    note_text_key: str = "notes",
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
        note_text_key=note_text_key,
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


def resolve_lab_stats(
    config: dict,
    train_records,
    lab_names: list[str],
    value_key: str = "value",
):
    """Use an optional source-domain normalization artifact, otherwise fit stats.

    Zero-shot and MIMIC-initialised runs must retain the source preprocessing
    scale.  Scratch runs omit ``data.lab_stats_json`` and fit statistics on the
    internal training partition as before.
    """

    stats_path = dict(config.get("data", {})).get("lab_stats_json")
    if not stats_path:
        return compute_lab_stats(train_records, lab_names, value_key=value_key)
    path = Path(str(stats_path))
    if not path.exists():
        raise FileNotFoundError(f"Configured lab_stats_json not found: {path}")
    with path.open(encoding="utf-8") as handle:
        payload = json.load(handle)
    expected_names = [str(name) for name in lab_names]
    actual_names = [str(name) for name in payload.get("lab_names", [])]
    if actual_names != expected_names:
        raise ValueError(
            f"Lab-stat artifact names do not match config: artifact={actual_names} "
            f"config={expected_names}"
        )
    artifact_key = str(payload.get("value_key", value_key))
    if artifact_key != str(value_key):
        raise ValueError(
            f"Lab-stat value_key mismatch: artifact={artifact_key} current={value_key}"
        )
    mean = np.asarray(payload.get("mean"), dtype=np.float32)
    std = np.asarray(payload.get("std"), dtype=np.float32)
    counts = np.asarray(payload.get("counts", np.zeros(len(expected_names))), dtype=np.int64)
    if mean.shape != (len(expected_names),) or std.shape != mean.shape or counts.shape != mean.shape:
        raise ValueError(f"Malformed lab-stat artifact: {path}")
    std = std.copy()
    std[std < 1e-6] = 1.0
    return mean, std, counts


class LazyRecordStore(Sequence):
    """Records parsed from the JSONL on demand instead of held in RAM.

    ``load_haced_bundle`` used to keep every record as a Python dict. On the eICU
    mortality cohort that is 35.7 GB for 358,664 records -- measured, not
    estimated -- which on a shared box trips the OOM guard before the first epoch
    finishes. The derived tensors are tiny; it is the raw JSON objects that are
    huge, and each one is touched only when its sample is drawn.

    So the loader keeps a byte offset per record and re-reads the line on access.
    Cost is one ``json.loads`` per ``__getitem__`` (~0.2 ms for a 25 KB record);
    benefit is that the store drops to ~3 MB of offsets. It also makes
    ``num_workers > 0`` cheap again: forking no longer copies a 35 GB object
    graph, only the offset array.

    ``truncate_visits`` runs on access rather than being cached, so the three
    ``__*__`` keys the eager loader injected stay identical.
    """

    def __init__(self, path, offsets, max_visits: int, visit_truncation: str,
                 index_map=None):
        self.path = str(path)
        self.offsets = np.asarray(offsets, dtype=np.int64)
        self.max_visits = int(max_visits)
        self.visit_truncation = str(visit_truncation)
        self.index_map = None if index_map is None else np.asarray(index_map, dtype=np.int64)
        self._handle = None
        self._handle_pid = None

    def __len__(self) -> int:
        return len(self.offsets) if self.index_map is None else len(self.index_map)

    def _file(self):
        # Opened lazily and kept PER PROCESS. __getstate__ covers the spawn path,
        # but a DataLoader on Linux forks by default, and fork inherits an already
        # open handle instead of pickling. Several workers then seek and read the
        # same descriptor, so one worker moves the offset out from under another
        # and readline() returns a fragment or the wrong record. Comparing the pid
        # forces a private handle in each worker.
        pid = os.getpid()
        if self._handle is None or self._handle.closed or self._handle_pid != pid:
            self._handle = open(self.path, "rb")
            self._handle_pid = pid
        return self._handle

    def __getitem__(self, idx):
        if isinstance(idx, slice):
            return [self[i] for i in range(*idx.indices(len(self)))]
        pos = int(idx)
        if pos < 0:
            pos += len(self)
        row = pos if self.index_map is None else int(self.index_map[pos])
        handle = self._file()
        handle.seek(int(self.offsets[row]))
        rec = json.loads(handle.readline().decode("utf-8"))
        visits_all = list(rec.get("input_visits", []))
        visits = truncate_visits(visits_all, max_visits=self.max_visits,
                                 mode=self.visit_truncation)
        rec["__input_visits_truncated__"] = visits
        rec["__history_length_full__"] = len(visits_all)
        rec["__history_length_used__"] = len(visits)
        return rec

    def subset(self, indices) -> "LazyRecordStore":
        """View over a subset. Selecting a fold must not materialise it."""
        indices = np.asarray(indices, dtype=np.int64)
        base = indices if self.index_map is None else self.index_map[indices]
        return LazyRecordStore(self.path, self.offsets, self.max_visits,
                               self.visit_truncation, index_map=base)

    def __getstate__(self):
        # File handles do not survive pickling to a DataLoader worker.
        state = self.__dict__.copy()
        state["_handle"] = None
        state["_handle_pid"] = None
        return state


def select_records_view(records, indices):
    """Fold selection that stays lazy when the store is lazy."""
    if hasattr(records, "subset"):
        return records.subset(indices)
    return [records[int(i)] for i in np.asarray(indices, dtype=np.int64)]


def load_haced_bundle(config: dict) -> LoadedHACEDBundle:
    data_cfg = dict(config.get("data", {}))
    patients_path = resolve_patients_path(config)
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
        raise ValueError("HACED requires data.max_visits or preprocess.max_visits.")
    max_visits = int(max_visits)

    visit_truncation = str(data_cfg.get("visit_truncation", "head")).lower()
    if visit_truncation not in {"head", "tail"}:
        raise ValueError(
            f"Unsupported data.visit_truncation='{visit_truncation}'. Choose from {{'head', 'tail'}}."
        )

    lab_names = resolve_lab_names(config)
    if not lab_names:
        raise ValueError("HACED requires data.lab_names or preprocess.lab_items.")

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

    meta_rows: list[dict] = []
    y_values: list = []
    y_mask_values: list = []
    groups: list[int] = []

    # Byte offsets, not objects: see LazyRecordStore for why.
    offsets: list[int] = []
    with Path(patients_path).open("rb") as f:
        line_no = 0
        while True:
            offset = f.tell()
            line = f.readline()
            if not line:
                break
            line_no += 1
            raw = line.strip()
            if not raw:
                continue
            rec = json.loads(raw.decode("utf-8"))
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

            row_idx = len(offsets)
            patient_id = int(rec["patient_id"])
            index_visit = dict(rec.get("index_visit") or rec.get("label_visit") or {})
            index_time = rec.get("index_time") or index_visit.get("admit_time")

            offsets.append(offset)

            meta_rows.append(
                {
                    "idx": row_idx,
                    "sample_id": str(rec.get("sample_id") or f"{patient_id}_{index_visit.get('visit_id', -1)}"),
                    "patient_id": patient_id,
                    "subject_id": patient_id,
                    "hospital_id": rec.get("hospital_id"),
                    "hospital_stay_id": rec.get("hospital_stay_id"),
                    "index_hours": rec.get("index_hours"),
                    "hadm_id": int(index_visit.get("visit_id", rec.get("index_visit_id", -1)) or -1),
                    "index_time": index_time,
                    "admittime": index_visit.get("admit_time", index_time),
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
            if max_samples is not None and len(offsets) >= max_samples:
                break

    if not offsets:
        raise ValueError(f"No usable records found in: {patients_path}")

    records = LazyRecordStore(
        patients_path,
        offsets,
        max_visits=max_visits,
        visit_truncation=visit_truncation,
    )
    lab_value_key = _detect_lab_value_key(records)

    return LoadedHACEDBundle(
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


class HACEDDataset(Dataset):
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
        note_text_key: str = "notes",
        note_mode: str = "patient",
        horizon_days: list[int] | tuple[int, ...] | None = None,
        time_unit: str = "days",
        visit_time_key: str = "admit_time",
        icd_source_prefix_size: int | None = None,
        activate_other_for_residual_icd: bool = False,
        hard_negative_candidates: np.ndarray | None = None,
        m1_features: str = "off",
        m1_stats: dict | None = None,
        pair_context_features: bool = False,
        event_time_supervision: bool = False,
    ):
        self.records = records
        self.m1_features = str(m1_features)
        self.m1_feature_names = feature_names(self.m1_features, lab_names)
        self.m1_stats = m1_stats
        self.pair_context_features = bool(pair_context_features)
        self.event_time_supervision = bool(event_time_supervision)
        if self.m1_features == "time_struct":
            validate_stats(m1_stats or {})
        self.labels = np.asarray(labels)
        if self.labels.ndim == 1:
            self.labels = self.labels.astype(np.int64)
        else:
            self.labels = self.labels.astype(np.float32)
        self.label_masks = None if label_masks is None else np.asarray(label_masks).astype(np.float32)
        self.meta_idx = np.asarray(meta_idx, dtype=np.int64)
        self.hard_negative_candidates = (
            None if hard_negative_candidates is None else np.asarray(hard_negative_candidates, dtype=bool)
        )
        if self.hard_negative_candidates is not None and self.hard_negative_candidates.shape != (len(records),):
            raise ValueError("hard_negative_candidates must have one flag per record.")
        self.icd_name_to_idx = {code: i for i, code in enumerate(icd_codes)}
        self.include_icd_other_bucket = bool(include_icd_other_bucket)
        self.other_icd_idx = len(icd_codes) if self.include_icd_other_bucket else None
        self.num_codes = len(icd_codes) + (1 if self.include_icd_other_bucket else 0)
        self.icd_source_prefix_size = (
            None if icd_source_prefix_size in (None, 0) else int(icd_source_prefix_size)
        )
        self.activate_other_for_residual_icd = bool(activate_other_for_residual_icd)
        if (
            self.icd_source_prefix_size is not None
            and not 0 < self.icd_source_prefix_size <= len(icd_codes)
        ):
            raise ValueError(
                "icd_source_prefix_size must be within the configured ICD vocabulary: "
                f"prefix={self.icd_source_prefix_size} vocab={len(icd_codes)}"
            )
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
        if note_text_key not in {"notes", "notes_vi"}:
            raise ValueError(f"Unsupported note_text_key={note_text_key!r}.")
        self.note_text_key = note_text_key
        self.note_char_per_visit = (
            None if note_char_per_visit in (None, 0) else int(note_char_per_visit)
        )
        self.note_mode = str(note_mode).strip().lower()
        if self.note_mode not in {"patient", "visit"}:
            raise ValueError(
                f"Unsupported note_mode='{self.note_mode}'. Choose from {{'patient', 'visit'}}."
            )
        self.horizon_days = list(horizon_days or [7, 30, 90, 180, 365])
        # MIMIC visits are admissions days apart; the eICU cohorts are time
        # windows hours apart, where a day-resolution gap quantises to 0/1 and
        # destroys the temporal signal the acute stream depends on.
        self.time_unit = str(time_unit).strip().lower()
        if self.m1_features != "off" and self.time_unit != "days":
            raise ValueError("M1 currently supports day-based admission cohorts only.")
        if self.time_unit not in {"days", "hours"}:
            raise ValueError(
                f"Unsupported time_unit='{time_unit}'. Choose from {{'days', 'hours'}}."
            )
        self.visit_time_key = str(visit_time_key).strip()
        if self.visit_time_key not in {"admit_time", "discharge_time"}:
            raise ValueError(
                "visit_time_key must be 'admit_time' or 'discharge_time', "
                f"got {visit_time_key!r}."
            )

    def __len__(self):
        return len(self.records)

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
                    # A hybrid transfer view retains the source checkpoint's
                    # binary OTHER signal while exposing target-native residual
                    # columns.  Residual projection weights are zero at transfer
                    # initialisation, so this makes the expanded model exactly
                    # reproduce the source representation before fine-tuning.
                    if (
                        self.activate_other_for_residual_icd
                        and self.icd_source_prefix_size is not None
                        and code_idx >= self.icd_source_prefix_size
                    ):
                        has_other_icd = True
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
                note_text_key=self.note_text_key,
            )
            visit_time = visit.get(self.visit_time_key)
            if not visit_time and self.visit_time_key == "discharge_time":
                # Completed encounters normally have outTime. For a historical
                # encounter missing it, its admission is the only defensible
                # available timestamp; the index encounter itself is required
                # to have a discharge time by the post-discharge builder.
                visit_time = visit.get("admit_time")
            dates.append(_parse_timestamp(visit_time))

        hourly = self.time_unit == "hours"
        gap_default = 6.0 if hourly else 30.0

        def _elapsed(later, earlier) -> float:
            delta = later - earlier
            # Day mode keeps Timedelta.days so MIMIC runs stay bit-identical.
            if hourly:
                return max(0.0, delta.total_seconds() / 3600.0)
            return float(max(0, delta.days))

        for i in range(1, nv):
            if dates[i] is not None and dates[i - 1] is not None:
                dt_forward[i, 0] = _elapsed(dates[i], dates[i - 1])
            else:
                dt_forward[i, 0] = gap_default

        if nv >= 1 and dates[nv - 1] is not None:
            for i in range(nv):
                if dates[i] is not None:
                    dt_reverse[i, 0] = _elapsed(dates[nv - 1], dates[i])
                else:
                    dt_reverse[i, 0] = float(gap_default * (nv - 1 - i))

        demo = _build_demo_vector(visits[-1] if visits else {})
        m1_array = None
        if self.m1_features != "off":
            extra, index = build_features(
                p, visits, self.m1_features, self.m1_stats, list(self.lab_name2idx), self.lab_std,
            )
            m1_array = np.zeros((t_max, len(self.m1_feature_names)), dtype=np.float32)
            m1_array[:nv] = extra
            # Keep fractional days and anchor recency to the requested index,
            # not the last historical encounter. Legacy tensors stay untouched.
            for i, visit in enumerate(visits):
                dt_reverse[i, 0] = days(index, timestamp(visit[self.visit_time_key]))
                if i:
                    dt_forward[i, 0] = days(timestamp(visit[self.visit_time_key]),
                                             timestamp(visits[i - 1][self.visit_time_key]))
            age = number((visits[-1].get("demographics") or {}).get("age"))
            if age is not None and 0 <= age <= 120:
                demo[0] = (age + days(index, timestamp(visits[-1]["admit_time"])) / 365.25) / 100.
        if self.labels.ndim == 1:
            target = np.array([self.labels[idx]], dtype=np.float32)
            target_mask = np.ones_like(target, dtype=np.float32)
        else:
            target = np.asarray(self.labels[idx], dtype=np.float32)
            if self.label_masks is None:
                target_mask = np.ones_like(target, dtype=np.float32)
            else:
                target_mask = np.asarray(self.label_masks[idx], dtype=np.float32)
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
                    note_text_key=self.note_text_key,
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
            "hard_negative": torch.tensor(hard_negative, dtype=torch.float32),
            "hard_negative_tags": torch.from_numpy(hard_negative_tags),
            "target_like_features": torch.from_numpy(target_like_features),
            "recent_acute_indicator": torch.tensor(recent_acute, dtype=torch.float32),
            "has_any_note": torch.tensor(has_any_note, dtype=torch.float32),
            "rationale_text": rationale,
        }
        if self.use_notes:
            if self.note_mode == "visit":
                sample["visit_note_texts"] = _build_visit_note_texts(
                    visits,
                    max_visits=self.max_visits,
                    note_sources=self.note_sources,
                    note_char_per_visit=self.note_char_per_visit,
                    note_text_key=self.note_text_key,
                )
            else:
                sample["note_text"] = _build_patient_note_text(
                    visits,
                    note_sources=self.note_sources,
                    note_char_per_visit=self.note_char_per_visit,
                    note_text_key=self.note_text_key,
                )
        if m1_array is not None:
            sample["m1_features"] = torch.from_numpy(m1_array)
        if self.pair_context_features:
            sample["pair_context"] = torch.tensor(history_context(p, self.max_visits))
            sample["pair_patient_id"] = patient_id
        if self.event_time_supervision:
            interval_y, interval_m = interval_supervision(p, target, target_mask, self.horizon_days)
            sample["interval_targets"] = torch.from_numpy(interval_y)
            sample["interval_masks"] = torch.from_numpy(interval_m)
        return sample



def make_collate(
    tokenizer,
    max_reason_len: int = 2048,
    use_notes: bool = False,
    max_note_len: int = 1536,
    note_mode: str = "patient",
    max_note_chunks: int = 1,
    note_word_segmenter: str = "none",
):
    if max_note_chunks < 1:
        raise ValueError("max_note_chunks must be positive.")
    if max_note_chunks > 1 and str(note_mode).lower() != "visit":
        raise ValueError("Chunked notes require note_mode='visit'.")
    segmenter = str(note_word_segmenter).strip().lower()
    if segmenter not in {"none", "underthesea"}:
        raise ValueError(f"Unsupported note_word_segmenter={segmenter!r}.")
    if segmenter == "underthesea":
        try:
            from underthesea import word_tokenize
        except ImportError as exc:
            raise ImportError(
                "PhoBERT word segmentation requires underthesea; install requirements.txt."
            ) from exc
    else:
        word_tokenize = None

    def prepare_note(text: str) -> str:
        return word_tokenize(text, format="text") if word_tokenize is not None and text else text

    if max_note_chunks > 1:
        special_count = tokenizer.num_special_tokens_to_add(pair=False)
        payload_len = max_note_len - special_count
        if payload_len < 1:
            raise ValueError("max_note_len must exceed tokenizer special-token count.")
        build_specials = getattr(tokenizer, "build_inputs_with_special_tokens", None)
        if build_specials is None:
            # Some transformers releases omit this legacy XLM-R tokenizer API.
            cls_id, sep_id = tokenizer.cls_token_id, tokenizer.sep_token_id
            if special_count != 2 or cls_id is None or sep_id is None:
                raise ValueError("Unsupported tokenizer single-sequence special-token template.")
            build_specials = lambda ids: [cls_id, *ids, sep_id]

        @lru_cache(maxsize=16384)
        def encode_chunks(text: str) -> tuple[tuple[int, ...], ...]:
            if not text.strip():
                return ()
            # The full sequence is tokenized only to make chunks; the backbone
            # never receives more than max_note_len tokens per forward call.
            token_ids = tokenizer.encode(
                prepare_note(text), add_special_tokens=False, verbose=False,
            )
            chunks = [token_ids[i:i + payload_len] for i in range(0, len(token_ids), payload_len)]
            if len(chunks) > max_note_chunks:
                head = (max_note_chunks + 1) // 2
                chunks = chunks[:head] + chunks[-(max_note_chunks - head):]
            return tuple(tuple(build_specials(chunk)) for chunk in chunks)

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
            "hard_negative": torch.stack([sample["hard_negative"] for sample in batch]),
            "hard_negative_tags": torch.stack([sample["hard_negative_tags"] for sample in batch]),
            "target_like_features": torch.stack([sample["target_like_features"] for sample in batch]),
            "recent_acute_indicator": torch.stack([sample["recent_acute_indicator"] for sample in batch]),
            "has_any_note": torch.stack([sample["has_any_note"] for sample in batch]),
        }
        if "m1_features" in batch[0]:
            out["m1_features"] = torch.stack([sample["m1_features"] for sample in batch])
        if "pair_context" in batch[0]:
            out["pair_context"] = torch.stack([sample["pair_context"] for sample in batch])
            out["pair_patient_id"] = [sample["pair_patient_id"] for sample in batch]
        if "interval_targets" in batch[0]:
            out["interval_targets"] = torch.stack([sample["interval_targets"] for sample in batch])
            out["interval_masks"] = torch.stack([sample["interval_masks"] for sample in batch])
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
                batch_size = len(batch)
                if max_note_chunks == 1:
                    note_enc = tokenizer(
                        [prepare_note(text) for text in visit_texts],
                        padding=True,
                        truncation=True,
                        max_length=max_note_len,
                        return_tensors="pt",
                    )
                    note_ids = note_enc["input_ids"].view(batch_size, num_visits, -1)
                    note_mask = note_enc["attention_mask"].view(batch_size, num_visits, -1)
                    present = torch.tensor(visit_present, dtype=note_mask.dtype).view(batch_size, num_visits, 1)
                    out["note_ids"] = note_ids
                    out["note_mask"] = note_mask * present
                else:
                    all_chunks = [encode_chunks(text) for text in visit_texts]
                    used_chunks = max((len(chunks) for chunks in all_chunks), default=0) or 1
                    used_length = max((len(chunk) for chunks in all_chunks for chunk in chunks), default=0) or 1
                    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
                    note_ids = torch.full(
                        (batch_size, num_visits, used_chunks, used_length), pad_id, dtype=torch.long,
                    )
                    note_mask = torch.zeros_like(note_ids)
                    for flat_idx, chunks in enumerate(all_chunks):
                        b_idx, v_idx = divmod(flat_idx, num_visits)
                        for c_idx, chunk in enumerate(chunks):
                            note_ids[b_idx, v_idx, c_idx, :len(chunk)] = torch.tensor(chunk, dtype=torch.long)
                            note_mask[b_idx, v_idx, c_idx, :len(chunk)] = 1
                    out["note_ids"] = note_ids
                    out["note_mask"] = note_mask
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


class HACEDTrainer:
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

        self.event_time_contract = None
        if getattr(self.model, "event_time_head", None) is not None:
            self.event_time_contract = fit_event_time_contract(train_ds, self.model.horizon_days)
            self.model.event_time_head.initialize_from_train(self.event_time_contract)
            from src.haced.clinical_features import file_sha, save_json
            save_json(Path(self.res_dir) / f"event_time_contract_fold_{self.fold_id}.json", {
                **self.event_time_contract,
                "cohort_sha256": file_sha(config["data"]["patients_jsonl"]),
                "train_idx": train_ds.meta_idx.tolist(),
            })
            self.logger.info(f"Event-time TRAIN support={self.event_time_contract['observed']} | "
                             f"positive={self.event_time_contract['positive']}")

        self.batch_size = int(train_cfg["batch_size"])
        self.epochs = int(train_cfg["epochs"])
        self.patience = int(train_cfg.get("early_stopping_patience", train_cfg.get("patience", 5)))
        self.grad_clip = float(train_cfg.get("grad_clip", 1.0))
        self.num_workers = int(train_cfg.get("num_workers", 0))
        self.max_reason_tokens = int(train_cfg.get("max_reason_tokens", 8))
        self.max_note_tokens = int(train_cfg.get("max_note_tokens", 384))
        self.max_note_chunks = int(train_cfg.get("max_note_chunks", 1))
        self.use_notes = bool(config["model"].get("use_notes", False))
        self.note_mode = str(config["model"].get("note_mode", "patient")).strip().lower()
        self.selection_metric = str(train_cfg.get("selection_metric", "macro_AUPRC"))
        self.threshold = float(train_cfg.get("threshold", 0.5))
        self.gamma = float(train_cfg.get("gamma", 0.0))
        loss_cfg = dict(config.get("loss", {}) or {})
        self.collate_fn = make_collate(
            tokenizer,
            max_reason_len=self.max_reason_tokens,
            use_notes=self.use_notes,
            max_note_len=self.max_note_tokens,
            note_mode=self.note_mode,
            max_note_chunks=self.max_note_chunks,
            note_word_segmenter=str(config["model"].get("note_word_segmenter", "none")),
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
            monotonic_weight=float(loss_cfg.get("monotonic_weight", train_cfg.get("monotonic_weight", 0.0))),
        ).to(self.device)
        backbone_lr = train_cfg.get("note_encoder_learning_rate")
        if backbone_lr is None:
            # Preserve the legacy optimizer layout for old checkpoint resumes.
            parameter_groups = list(self.model.parameters())
        else:
            backbone = [p for name, p in self.model.named_parameters()
                        if name.startswith("note_enc.model.") and p.requires_grad]
            other = [p for name, p in self.model.named_parameters()
                     if not name.startswith("note_enc.model.") and p.requires_grad]
            parameter_groups = [
                {"params": other, "lr": float(train_cfg["learning_rate"])},
                {"params": backbone, "lr": float(backbone_lr)},
            ]
        self.optimizer = AdamW(
            parameter_groups,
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
        self.m2_enabled = bool(train_cfg.get("m2_enabled", False))
        self.accumulation_steps = int(train_cfg.get("gradient_accumulation_steps", 1))
        self.encoder_warmup_epochs = int(train_cfg.get("encoder_warmup_epochs", 0))
        if self.accumulation_steps < 1 or self.encoder_warmup_epochs < 0:
            raise ValueError("Invalid accumulation steps/warmup epochs.")
        self._encoder_params = [] if getattr(model, "note_enc", None) is None else [
            p for p in model.note_enc.model.parameters() if p.requires_grad]
        self.selector = None
        self.null_val_nll = None
        if train_cfg.get("checkpoint_selection") == "ap_nll_guard":
            z = np.broadcast_to(null_logits(train_ds.labels, train_ds.label_masks), val_ds.labels.shape)
            self.null_val_nll = proper_nll(z, val_ds.labels, val_ds.label_masks)
            self.selector = GuardedAPSelector(self.null_val_nll * float(train_cfg.get("nll_guard_ratio", 1.05)))
        self.m2_protocol = None
        if self.m2_enabled:
            self.m2_protocol = {"version": "haced_m2_v1", "training": {
                k: v for k, v in train_cfg.items() if k not in {
                    "resume_path", "log_every_batches", "num_workers", "persistent_workers", "device"}},
                "loss": dict(config.get("loss", {})), "fold_seed_offset": config["cv"].get("fold_seed_offset")}
            if train_cfg.get("m2r_enabled"):
                # M2R protocols also protect non-parameter architectural flags
                # and fitted TRAIN-only event-time statistics on resume.
                self.m2_protocol.update(model=dict(config["model"]), event_time=self.event_time_contract)

    def _set_encoder_phase(self, epoch):
        if not self._encoder_params or not self.encoder_warmup_epochs:
            return
        frozen = epoch < self.encoder_warmup_epochs
        for p in self._encoder_params:
            p.requires_grad_(not frozen)
        self.model.note_enc.freeze = frozen
        self.model.note_enc.train(self.model.training)

    def _get_loader(self, dataset, shuffle: bool = False):
        strategy = str(self.cfg["training"].get("batch_sampler", "random")).lower()
        if strategy not in {"random", "hard_negative_pairs", "context_horizon_pairs"}:
            raise ValueError(f"Unsupported training.batch_sampler={strategy!r}.")
        if shuffle and dataset is self.train_ds and strategy == "context_horizon_pairs":
            if not dataset.pair_context_features or self.model.pair_ranking_mode != "context_logit":
                raise ValueError("context_horizon_pairs requires context_logit loss/metadata.")
            sampler = ContextHorizonPairBatchSampler(
                dataset.labels, dataset.label_masks,
                [history_context(r, dataset.max_visits) for r in dataset.records],
                [r["patient_id"] for r in dataset.records], self.batch_size,
                self.model.pair_ranking_horizons,
                seed=int(self.cfg["cv"].get("random_state", 42)) + self.fold_id - 1)
            len(sampler)
            self.logger.info(f"Context/horizon pairs | {sampler.stats}")
            return DataLoader(dataset, batch_sampler=sampler, num_workers=self.num_workers,
                              pin_memory=self.device.type == "cuda", collate_fn=self.collate_fn,
                              persistent_workers=bool(self.cfg["training"].get("persistent_workers", False))
                              and self.num_workers > 0)
        if shuffle and dataset is self.train_ds and strategy == "hard_negative_pairs":
            if not isinstance(self.model, HACEDModel):
                raise ValueError("hard_negative_pairs requires HACED.")
            if self.model.pair_ranking_weight < 0:
                raise ValueError("pair_ranking_weight must be nonnegative.")
            if self.model.pair_ranking_weight == 0 and not bool(
                self.cfg["training"].get("allow_unweighted_hard_negative_pairs", False)
            ):
                raise ValueError(
                    "hard_negative_pairs with pair_ranking_weight=0 requires "
                    "training.allow_unweighted_hard_negative_pairs=true "
                    "(for a controlled ranking-loss ablation)."
                )
            candidates = dataset.hard_negative_candidates
            if candidates is None:
                candidates = np.asarray([
                    bool((r.get("hard_negative_tags") or {}).get("hard_negative_candidate", False))
                    for r in dataset.records
                ], dtype=bool)
            sampler = HardNegativePairBatchSampler(
                dataset.labels, dataset.label_masks, candidates, self.batch_size,
                self.model.pair_ranking_horizons,
                seed=int(self.cfg["cv"].get("random_state", 42)) + self.fold_id - 1,
            )
            len(sampler)
            self.logger.info(f"Hard-negative pair batches | {sampler.stats}")
            return DataLoader(dataset, batch_sampler=sampler, num_workers=self.num_workers,
                              pin_memory=self.device.type == "cuda", collate_fn=self.collate_fn,
                              persistent_workers=bool(self.cfg["training"].get("persistent_workers", False))
                              and self.num_workers > 0)
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=shuffle,
            num_workers=self.num_workers,
            pin_memory=self.device.type == "cuda",
            collate_fn=self.collate_fn,
            persistent_workers=bool(self.cfg["training"].get("persistent_workers", False))
            and self.num_workers > 0,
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

        if self.m2_enabled:
            if ckpt.get("m2_protocol") != self.m2_protocol:
                raise ValueError("M2 resume training protocol changed; use a new run instead.")
            if "optimizer" not in ckpt or "scheduler" not in ckpt or "rng_state" not in ckpt:
                raise ValueError("Exact M2 resume needs the last checkpoint, not best weights only.")
            if self.selector is not None:
                self.selector.load_state_dict(ckpt["selector"])

        if self.train_ds.m1_features != "off":
            check_contract(ckpt.get("m1_contract"), self.train_ds.m1_provenance)
        missing, unexpected = self.model.load_state_dict(
            ckpt["model"], strict=self.train_ds.m1_features != "off",
        )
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
                if self.m2_enabled:
                    raise
                self.logger.warning(f"Resume: could not restore optimizer state ({exc}); continuing with fresh optimizer.")
        scheduler_restored = False
        if "scheduler" in ckpt:
            try:
                self.scheduler.load_state_dict(ckpt["scheduler"])
                scheduler_restored = True
            except Exception as exc:
                if self.m2_enabled:
                    raise
                self.logger.warning(f"Resume: could not restore scheduler state ({exc}); continuing with fresh scheduler.")

        last_epoch = int(ckpt.get("epoch", -1))
        self.start_epoch = max(last_epoch + 1, 0)
        metrics = ckpt.get("metrics") or {}
        self.best_state = ckpt.get("best_state") or {
            "epoch": last_epoch,
            "model": ckpt["model"],
            "metrics": metrics,
        }
        if self.train_ds.m1_features != "off":
            self.best_state.setdefault("m1_contract", ckpt["m1_contract"])
        best_metrics = (self.best_state or {}).get("metrics") or metrics
        try:
            self.best_score = float(ckpt.get("best_score", metrics_for_selection(best_metrics, self.selection_metric)))
        except Exception:
            self.best_score = -1.0
        self.history = list(ckpt.get("history") or [])
        self.patience_counter = int(ckpt.get("patience_counter", 0))
        if self.m2_enabled:
            rng = ckpt["rng_state"]
            random.setstate(rng["python"])
            np.random.set_state(rng["numpy"])
            torch.set_rng_state(rng["torch"].cpu())
            if self.device.type == "cuda" and rng["cuda"] is not None:
                torch.cuda.set_rng_state_all([s.cpu() for s in rng["cuda"]])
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
                "m1_contract": getattr(self.train_ds, "m1_provenance", None),
                **({"event_time_contract": self.event_time_contract} if self.event_time_contract else {}),
                **({"m2_protocol": self.m2_protocol,
                    "selector": self.selector.state_dict() if self.selector else None,
                    "rng_state": {"python": random.getstate(), "numpy": np.random.get_state(),
                                  "torch": torch.get_rng_state(),
                                  "cuda": torch.cuda.get_rng_state_all() if self.device.type == "cuda" else None}}
                   if self.m2_enabled else {}),
            },
            path,
        )

    def _compute_loss(self, out: dict, batch: dict) -> dict[str, torch.Tensor]:
        horizon_loss = self.criterion(out["logits"], batch["targets"].float(), batch["target_masks"].float())
        cls_loss = horizon_loss
        align_loss = cls_loss.new_zeros(())
        if self.gamma > 0 and "z_e" in out and "z_r" in out:
            align_loss = torch.mean(torch.square(out["z_e"] - out["z_r"]))
        aux_total = cls_loss.new_zeros(())
        loss = {
            "cls": cls_loss,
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
        if self.start_epoch >= self.epochs or (self.m2_enabled and self.patience_counter >= self.patience):
            self.logger.info(
                f"Resume checkpoint reached epoch {self.start_epoch} or early stopping; "
                f"configured epochs={self.epochs}. Nothing left to train."
            )
            if self.best_state:
                self.model.load_state_dict(self.best_state["model"])
            self._save_history()
            return self.best_score

        patience_counter = self.patience_counter
        progress_every = int(self.cfg.get("training", {}).get("log_every_batches", 0))
        for epoch in range(self.start_epoch, self.epochs):
            if hasattr(train_loader.batch_sampler, "set_epoch"):
                train_loader.batch_sampler.set_epoch(epoch)
                if self.m2_enabled:
                    len(train_loader.batch_sampler)
                    self.logger.info(f"Pair epoch {epoch}: {getattr(train_loader.batch_sampler, 'stats', {})}")
            self.model.train()
            self._set_encoder_phase(epoch)
            total = cls = aux = align = 0.0
            num_batches = 0
            pair_batches = 0
            pair_loss_total = 0.0
            event_loss_total = recurrence_loss_total = 0.0
            optimizer_steps = 0
            epoch_started = time.perf_counter()
            for batch, micro_weight, window_start, window_end in accumulation_batches(train_loader, self.accumulation_steps):
                batch = self._move_batch(batch)
                if epoch == self.start_epoch and num_batches == 0:
                    msg = [
                        f"First batch shapes | icd_seq={tuple(batch['icd_seq'].shape)}",
                        f"targets={tuple(batch['targets'].shape)}",
                    ]
                    if "note_ids" in batch:
                        msg.append(f"note_ids={tuple(batch['note_ids'].shape)}")
                    self.logger.info(" | ".join(msg))
                if window_start:
                    self.optimizer.zero_grad(set_to_none=True)
                out = self.model(batch)
                losses = self._compute_loss(out, batch)
                if not bool(torch.isfinite(losses["total"])):
                    raise FloatingPointError(f"Nonfinite training loss at epoch={epoch}, batch={num_batches}.")
                pair_value = losses.get("aux_hard_negative_pair")
                if "aux_event_time_likelihood" in losses:
                    event_loss_total += float(losses["aux_event_time_likelihood"].detach())
                if "aux_recurrence_balanced" in losses:
                    recurrence_loss_total += float(losses["aux_recurrence_balanced"].detach())
                if pair_value is not None:
                    pair_batches += int(float(pair_value.detach()) > 0)
                    pair_loss_total += float(pair_value.detach())
                (losses["total"] * micro_weight).backward()
                # A finite forward loss can still yield nonfinite gradients.
                # Reject them before clipping/AdamW can corrupt the weights.
                if window_end:
                    try:
                        torch.nn.utils.clip_grad_norm_(
                            self.model.parameters(),
                            self.grad_clip if self.grad_clip > 0 else float("inf"),
                            error_if_nonfinite=True,
                        )
                    except RuntimeError as exc:
                        if "non-finite" not in str(exc):
                            raise
                        raise FloatingPointError(
                            f"Nonfinite training gradients at epoch={epoch}, batch={num_batches}; "
                            "optimizer step was not applied."
                        ) from exc
                    self.optimizer.step()
                    optimizer_steps += 1
                total += float(losses["total"].item())
                cls += float(losses["cls"].item())
                align += float(losses["align"].item())
                aux += float(losses["aux"].item())
                num_batches += 1
                if progress_every > 0 and (num_batches == 1 or num_batches % progress_every == 0):
                    elapsed = time.perf_counter() - epoch_started
                    seconds_per_batch = elapsed / num_batches
                    eta = seconds_per_batch * (len(train_loader) - num_batches)
                    self.logger.info(
                        f"[Fold {self.fold_id}][Ep {epoch:02d}] train batch "
                        f"{num_batches}/{len(train_loader)} | loss={total / num_batches:.4f} | "
                        f"sec/batch={seconds_per_batch:.3f} | train_ETA={eta / 60:.1f} min"
                    )
            self.scheduler.step()
            train_loss = total / max(num_batches, 1)
            val_metrics, val_loss = self.evaluate(val_loader)
            score = metrics_for_selection(val_metrics, self.selection_metric)
            improved = (self.selector.consider(score, val_metrics["macro"]["macro_NLL"])
                        if self.selector else score > self.best_score)
            self.history.append(
                {
                    "epoch": epoch,
                    "train_loss": train_loss,
                    "train_cls": cls / max(num_batches, 1),
                    "train_align": align / max(num_batches, 1),
                    "train_aux": aux / max(num_batches, 1),
                    "train_hard_negative_pair": pair_loss_total / max(num_batches, 1),
                    "train_hard_negative_pair_batches": pair_batches,
                    **({"train_event_time_likelihood": event_loss_total / max(num_batches, 1),
                        "train_recurrence_balanced": recurrence_loss_total / max(num_batches, 1)}
                       if self.cfg["training"].get("m2r_enabled") else {}),
                    **({"optimizer_steps": optimizer_steps,
                        "encoder_frozen": epoch < self.encoder_warmup_epochs,
                        "null_val_NLL": self.null_val_nll,
                        "nll_limit": self.selector.limit if self.selector else None,
                        "checkpoint_qualified": self.selector.qualified if self.selector else None,
                        "checkpoint_updated": improved} if self.m2_enabled else {}),
                    "val_loss": val_loss,
                    **val_metrics["macro"],
                }
            )
            self.logger.info(
                f"[Fold {self.fold_id}][Ep {epoch:02d}] train={train_loss:.4f} "
                f"val={val_loss:.4f} macro_AUPRC={val_metrics['macro']['macro_AUPRC']:.4f} "
                f"macro_AUC={val_metrics['macro']['macro_AUC']:.4f}"
            )
            if self.m2_enabled:
                self.logger.info(f"M2 | NLL={val_metrics['macro']['macro_NLL']:.4f} | "
                                 f"guard={self.selector.limit if self.selector else None} | "
                                 f"selected={improved} | optimizer_steps={optimizer_steps}")
            if improved:
                self.best_score = score
                self.best_state = {
                    "epoch": epoch,
                    "model": self._snapshot_model_state(),
                    "metrics": val_metrics,
                }
                if self.train_ds.m1_features != "off":
                    self.best_state["m1_contract"] = self.train_ds.m1_provenance
                if self.m2_enabled:
                    self.best_state["m2_protocol"] = self.m2_protocol
                    self.best_state["selector"] = self.selector.state_dict() if self.selector else None
                if self.event_time_contract is not None:
                    self.best_state["event_time_contract"] = self.event_time_contract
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
        if self.selector is not None and not self.selector.qualified:
            self.logger.warning(
                "No epoch satisfied the validation NLL guard; using the lowest-NLL fallback. "
                "This checkpoint is not a guarded-selection success."
            )
        self._save_history()
        return self.best_score

    @torch.no_grad()
    def evaluate(self, loader):
        self.model.eval()
        total_loss = 0.0
        all_scores, all_labels, all_masks = [], [], []
        all_logits = []
        progress_every = int((self.cfg.get("_evaluation", {}) or {}).get(
            "log_every_batches", self.cfg.get("training", {}).get("log_every_batches", 0)
        ))
        for batch_idx, batch in enumerate(loader, start=1):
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
            if self.m2_enabled:
                all_logits.append(out["logits"].cpu().numpy())
            if progress_every > 0 and batch_idx % progress_every == 0:
                total_batches = len(loader) if hasattr(loader, "__len__") else "?"
                self.logger.info(
                    f"Evaluation progress: batch {batch_idx}/{total_batches} | "
                    f"samples={batch_idx * self.batch_size}"
                )
        scores = np.vstack(all_scores) if all_scores else np.zeros((0, len(self.horizon_keys)), dtype=np.float32)
        labels = np.vstack(all_labels) if all_labels else np.zeros_like(scores)
        masks = np.vstack(all_masks) if all_masks else np.zeros_like(scores)
        metrics = compute_multihorizon_metrics(labels, masks, scores, self.horizon_keys, threshold=self.threshold)
        if all_logits:
            metrics["macro"]["macro_NLL"] = proper_nll(np.vstack(all_logits), labels, masks)
        return metrics, total_loss / max(len(loader), 1)

    @torch.no_grad()
    def save_predictions(self, loader, meta_df: pd.DataFrame):
        self.model.eval()
        all_scores, all_labels, all_masks, all_idxs = [], [], [], []
        all_hazards, all_gates, all_pmfs = [], [], []
        all_logits, all_text_gates = [], []
        all_atom, all_event_logits = [], []
        export_logits = bool(self.cfg["training"].get("export_logits", False) or
                             (self.cfg.get("_evaluation", {}) or {}).get("export_logits", False))
        progress_every = int((self.cfg.get("_evaluation", {}) or {}).get(
            "log_every_batches", self.cfg.get("training", {}).get("log_every_batches", 0)
        ))
        for batch_idx, batch in enumerate(loader, start=1):
            batch = self._move_batch(batch)
            out = self.model(batch)
            probs = out.get("probabilities")
            if probs is None:
                probs = torch.sigmoid(out["logits"])
            all_scores.append(probs.cpu().numpy())
            all_labels.append(batch["targets"].cpu().numpy())
            all_masks.append(batch["target_masks"].cpu().numpy())
            all_idxs.extend(batch["idx"].cpu().numpy().astype(np.int64).tolist())
            if export_logits:
                all_logits.append(out["logits"].cpu().numpy())
            if "event_time_logits" in out:
                all_event_logits.append(out["event_time_logits"].cpu().numpy())
                all_atom.append(out["index_event_probability"].cpu().numpy())
            if "text_fusion_gate" in out:
                mask = batch["visit_mask"].float()
                gate = (out["text_fusion_gate"] * mask).sum(1) / mask.sum(1).clamp_min(1)
                all_text_gates.append(gate.cpu().numpy())
            if "interval_hazard" in out:
                all_hazards.append(out["interval_hazard"].cpu().numpy())
            if "stream_gate" in out:
                all_gates.append(out["stream_gate"].cpu().numpy())
            if "pmf" in out:
                all_pmfs.append(out["pmf"].cpu().numpy())
            if progress_every > 0 and batch_idx % progress_every == 0:
                total_batches = len(loader) if hasattr(loader, "__len__") else "?"
                self.logger.info(
                    f"Prediction progress: batch {batch_idx}/{total_batches} | "
                    f"samples={batch_idx * self.batch_size}"
                )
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
        if all_logits:
            for h, key in enumerate(self.horizon_keys):
                df[f"logit_{key}"] = np.vstack(all_logits)[:, h]
        if all_text_gates:
            df["mean_text_fusion_gate"] = np.concatenate(all_text_gates)
        if all_atom:
            df["prob_index_event"] = np.concatenate(all_atom)
            event_logits = np.vstack(all_event_logits)
            df["logit_index_event"] = event_logits[:, 0]
            for h, key in enumerate(self.horizon_keys):
                df[f"conditional_logit_{key}"] = event_logits[:, h + 1]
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

def build_haced_model(
    config: dict,
    num_icd_codes: int,
    num_lab_items: int,
    demo_input_dim: int,
    output_dim: int | None = None,
):
    """Build the single public HACED architecture."""
    model_cfg = config["model"]
    if str(model_cfg.get("type", "haced")).strip().lower() != "haced":
        raise ValueError("This package exposes only model.type='haced'.")

    num_classes = int(output_dim if output_dim is not None else model_cfg.get("num_classes", 5))
    if model_cfg.get("fusion_mode") == "controlled" and model_cfg.get("note_mode", "patient") != "visit":
        raise ValueError("Controlled fusion requires model.note_mode='visit'.")
    return HACEDModel(
        num_icd_codes=num_icd_codes,
        num_lab_items=num_lab_items,
        demo_input_dim=demo_input_dim,
        num_classes=num_classes,
        embed_dim=int(model_cfg.get("icd_embed_dim", 64)),
        hidden_dim=int(model_cfg.get("hidden_dim", 256)),
        dropout=float(model_cfg.get("dropout", 0.3)),
        longformer_name=str(model_cfg.get("note_encoder_name") or model_cfg["clinical_longformer"]),
        use_notes=bool(model_cfg.get("use_notes", False)),
        max_visits=int(config["data"].get("max_visits", 50)),
        freeze_reason_layers=int(model_cfg.get("freeze_reason_layers", 9)),
        note_encoder_trainable_layers=int(model_cfg.get("note_encoder_trainable_layers", 0)),
        time_attn_dim=int(model_cfg.get("time_attn_dim", 64)),
        transformer_heads=int(model_cfg.get("transformer_heads", 4)),
        transformer_layers=int(model_cfg.get("transformer_layers", 1)),
        use_rationale=bool(config.get("rationale", {}).get("enabled", False)),
        horizon_days=resolve_horizon_values(config),
        prediction_head=str(model_cfg.get("prediction_head", "bce")),
        hist_feature_dim=int(model_cfg.get("hist_feature_dim", len(TARGET_LIKE_FEATURE_NAMES))),
        use_evidence_decomposition=bool(model_cfg.get("use_evidence_decomposition", True)),
        use_chronic_stream=bool(model_cfg.get("use_chronic_stream", True)),
        use_acute_stream=bool(model_cfg.get("use_acute_stream", True)),
        use_historical_stream=bool(model_cfg.get("use_historical_stream", False)),
        note_contrastive_weight=float(config["training"].get("note_contrastive_weight", 0.0)),
        temporal_age_weight=float(config["training"].get("temporal_age_weight", 0.0)),
        historical_cf_weight=0.0,
        pair_ranking_weight=float(config["training"].get("pair_ranking_weight", 0.05)),
        gate_prior_weight=float(config["training"].get("gate_prior_weight", 0.01)),
        decorrelation_weight=float(config["training"].get("decorrelation_weight", 0.0)),
        smoothness_weight=float(config["training"].get("smoothness_weight", 0.0)),
        pair_margin=float(config["training"].get("pair_margin", 0.02)),
        pair_ranking_horizons=config["training"].get("pair_ranking_horizons", "all"),
        pretrained_kwargs=dict(model_cfg.get("pretrained_kwargs", {}) or {}),
        m1_feature_dim=len(feature_names(m1_mode(config), config["data"].get("lab_names", []))),
        fusion_mode=str(model_cfg.get("fusion_mode", "legacy")),
        note_modality_dropout=float(model_cfg.get("note_modality_dropout", 0.15)),
        modality_aux_weight=float(config["training"].get("modality_aux_weight", 0.0)),
        pair_ranking_mode=str(config["training"].get("pair_ranking_mode", "legacy")),
        event_time_width=int(model_cfg.get("event_time_width", 64)),
        event_time_dropout=float(model_cfg.get("event_time_dropout", .15)),
        event_time_loss_weight=float(config["training"].get("event_time_loss_weight", 0.0)),
        recurrence_loss_weight=float(config["training"].get("recurrence_loss_weight", 0.0)),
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
