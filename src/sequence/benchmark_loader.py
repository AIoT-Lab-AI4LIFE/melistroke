from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.sequence.multihorizon import is_multihorizon_config, resolve_horizon_keys


CANONICAL_RACE_CATEGORIES = ["WHITE", "BLACK", "ASIAN", "HISPANIC", "OTHER"]
DEFAULT_OMR_FEATURE_NAMES = [
    "systolic_bp",
    "diastolic_bp",
    "bmi",
    "weight",
    "height",
    "egfr",
]


@dataclass
class LoadedSequenceBenchmark:
    data_format: str
    X_seq: np.ndarray
    X_static: np.ndarray | None
    lengths: np.ndarray
    y_raw: np.ndarray
    groups: np.ndarray
    meta_df: pd.DataFrame
    feature_meta: dict | None
    note_texts: np.ndarray | None
    visit_ids: np.ndarray | None
    source_key: str
    y_masks: np.ndarray | None = None
    label_keys: list[str] | None = None
    sample_ids: np.ndarray | None = None


def load_sequence_benchmark(config: dict) -> LoadedSequenceBenchmark:
    data_cfg = dict(config.get("data", {}))
    data_format = str(data_cfg.get("format", "legacy_sequence_npz")).lower()
    if data_format == "legacy_sequence_npz":
        return _load_legacy_sequence_npz(config)
    if data_format == "carer_jsonl_benchmark":
        return _load_carer_jsonl_benchmark(config)
    raise ValueError(
        f"Unsupported data.format='{data_format}'. "
        "Choose from {'legacy_sequence_npz', 'carer_jsonl_benchmark'}."
    )


def resolve_carer_patients_path(config: dict) -> Path:
    data_cfg = dict(config.get("data", {}))
    paths_cfg = dict(config.get("paths", {}))
    patients_path = data_cfg.get("patients_jsonl")
    if not patients_path:
        output_dir = paths_cfg.get("output")
        if output_dir:
            patients_path = str(Path(output_dir) / "patients_with_docs.jsonl")
    if not patients_path:
        raise ValueError(
            "data.patients_jsonl must be set when data.format=carer_jsonl_benchmark."
        )
    path = Path(patients_path)
    if not path.exists():
        raise FileNotFoundError(f"patients_jsonl not found: {path}")
    return path


def resolve_lab_names(config: dict) -> list[str]:
    data_cfg = dict(config.get("data", {}))
    if data_cfg.get("lab_names"):
        return [str(name) for name in data_cfg["lab_names"]]
    preprocess = config.get("preprocess", {})
    lab_items = preprocess.get("lab_items", [])
    return [str(item["name"]) for item in lab_items if "name" in item]


def resolve_omr_feature_names(config: dict) -> list[str]:
    data_cfg = dict(config.get("data", {}))
    if data_cfg.get("omr_feature_names"):
        return [str(name) for name in data_cfg["omr_feature_names"]]
    return list(DEFAULT_OMR_FEATURE_NAMES)


def load_icd_vocab(icd_vocab_path: str | None, patients_path: Path) -> dict[str, int]:
    if icd_vocab_path:
        path = Path(icd_vocab_path)
        if not path.exists():
            raise FileNotFoundError(f"icd_vocab_json not found: {path}")
        with path.open() as f:
            raw = json.load(f)
        return {str(code): int(idx) for code, idx in raw.items()}

    cache_path = patients_path.with_name("icd_vocab.json")
    if cache_path.exists():
        with cache_path.open() as f:
            raw = json.load(f)
        return {str(code): int(idx) for code, idx in raw.items()}

    code_counter: dict[str, int] = {}
    with patients_path.open() as f:
        for line in f:
            raw = line.strip()
            if not raw:
                continue
            rec = json.loads(raw)
            for visit in rec.get("input_visits", []):
                for code in _visit_icd_codes(visit):
                    key = str(code).strip()
                    if not key:
                        continue
                    code_counter[key] = code_counter.get(key, 0) + 1
    ranked = sorted(code_counter.items(), key=lambda item: (-item[1], item[0]))
    vocab = {code: idx for idx, (code, _) in enumerate(ranked)}
    try:
        with cache_path.open("w") as f:
            json.dump(vocab, f, indent=2)
    except OSError:
        pass
    return vocab


def truncate_visits(visits: list[dict], max_visits: int | None, mode: str) -> list[dict]:
    if max_visits is None or len(visits) <= max_visits:
        return list(visits)
    if mode == "tail":
        return list(visits[-max_visits:])
    return list(visits[:max_visits])


def _load_legacy_sequence_npz(config: dict) -> LoadedSequenceBenchmark:
    paths_cfg = config["paths"]
    npz = np.load(paths_cfg["sequence_npz"], allow_pickle=True)
    x_seq = np.asarray(npz["X_seq"]).astype(np.float32)
    x_static = (
        np.asarray(npz["X_static"]).astype(np.float32)
        if "X_static" in npz.files
        else None
    )
    lengths = np.asarray(npz["lengths"]).astype(np.int64)
    y_raw = np.asarray(npz["y"]).astype(np.int64)
    groups = np.asarray(npz["subject_id"]).astype(np.int64)

    meta_df = pd.read_csv(paths_cfg["meta_csv"])
    if "idx" not in meta_df.columns:
        meta_df["idx"] = np.arange(len(meta_df), dtype=np.int64)

    feature_meta = _load_json_if_exists(paths_cfg.get("feature_meta_json"))
    return LoadedSequenceBenchmark(
        data_format="legacy_sequence_npz",
        X_seq=x_seq,
        X_static=x_static,
        lengths=lengths,
        y_raw=y_raw,
        groups=groups,
        meta_df=meta_df,
        feature_meta=feature_meta,
        note_texts=None,
        visit_ids=None,
        source_key=str(paths_cfg["sequence_npz"]),
    )


def _load_carer_jsonl_benchmark(config: dict) -> LoadedSequenceBenchmark:
    data_cfg = dict(config.get("data", {}))
    patients_path = resolve_carer_patients_path(config)

    label_key = str(data_cfg.get("label_key", config.get("training", {}).get("task", "stroke")))
    multihorizon = is_multihorizon_config(config)
    label_keys = resolve_horizon_keys(config) if multihorizon else [label_key]
    if not multihorizon and int(config.get("task", {}).get("num_classes", 2)) != 2:
        raise ValueError(
            "carer_jsonl_benchmark supports non-binary labels only when "
            "task.type='multi_horizon' or data.label_keys is set."
        )
    drop_all_zero_mask = bool(data_cfg.get("drop_all_zero_mask", multihorizon))
    max_samples = data_cfg.get("max_samples")
    max_samples = None if max_samples in (None, 0) else int(max_samples)

    max_visits = data_cfg.get("max_visits")
    if max_visits is None:
        max_visits = config.get("preprocess", {}).get("max_visits")
    max_visits = None if max_visits is None else int(max_visits)
    visit_truncation = str(data_cfg.get("visit_truncation", "head")).lower()
    if visit_truncation not in {"head", "tail"}:
        raise ValueError(
            f"Unsupported data.visit_truncation='{visit_truncation}'. Choose from {'head', 'tail'}."
        )

    lab_names = resolve_lab_names(config)
    if not lab_names:
        raise ValueError(
            "carer_jsonl_benchmark requires data.lab_names or preprocess.lab_items to be set."
        )
    lab_name_to_idx = {name: i for i, name in enumerate(lab_names)}

    icd_vocab_path = data_cfg.get("icd_vocab_json")
    if not icd_vocab_path:
        for candidate_name in ("icd_vocab.json", "icd9_vocab.json"):
            candidate = patients_path.with_name(candidate_name)
            if candidate.exists():
                icd_vocab_path = str(candidate)
                break
    icd_vocab = load_icd_vocab(icd_vocab_path, patients_path)
    all_icd_codes = [code for code, _ in sorted(icd_vocab.items(), key=lambda item: int(item[1]))]
    max_icd_codes = data_cfg.get("max_icd_codes", 256)
    max_icd_codes = None if max_icd_codes in (None, 0) else int(max_icd_codes)
    include_icd_other_bucket = bool(data_cfg.get("include_icd_other_bucket", True))
    icd_codes = list(all_icd_codes if max_icd_codes is None else all_icd_codes[:max_icd_codes])
    icd_name_to_idx = {code: i for i, code in enumerate(icd_codes)}
    other_icd_idx = len(icd_codes) if include_icd_other_bucket else None

    include_delta_days = bool(data_cfg.get("include_delta_days", True))
    include_lab_mask = bool(data_cfg.get("include_lab_mask_features", True))
    include_omr_features = bool(data_cfg.get("include_omr_features", True))
    include_omr_mask = bool(data_cfg.get("include_omr_mask_features", True))
    include_static_demo = bool(data_cfg.get("include_static_demo", True))
    omr_feature_names = resolve_omr_feature_names(config) if include_omr_features else []
    omr_name_to_idx = {name: i for i, name in enumerate(omr_feature_names)}

    dynamic_names: list[str] = []
    if include_delta_days:
        dynamic_names.append("delta_days")
    dynamic_names.extend([f"icd::{code}" for code in icd_codes])
    if include_icd_other_bucket:
        dynamic_names.append("icd::OTHER")
    dynamic_names.extend([f"lab::{name}" for name in lab_names])
    if include_lab_mask:
        dynamic_names.extend([f"lab_mask::{name}" for name in lab_names])
    if include_omr_features:
        dynamic_names.extend([f"omr::{name}" for name in omr_feature_names])
    if include_omr_mask:
        dynamic_names.extend([f"omr_mask::{name}" for name in omr_feature_names])

    static_names: list[str] = []
    if include_static_demo:
        static_names.extend(["age_norm", "sex_male", "sex_female"])
        static_names.extend([f"race::{race}" for race in CANONICAL_RACE_CATEGORIES])

    records = []
    max_len = 0
    with patients_path.open() as f:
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
                label_values = [int(labels_obj[key]) for key in label_keys]
                mask_values = [int(mask_obj.get(key, 1)) for key in label_keys]
                if drop_all_zero_mask and sum(mask_values) == 0:
                    continue
                rec["__label_values__"] = label_values
                rec["__label_masks__"] = mask_values
            else:
                label_value = labels_obj.get(label_key)
                if label_value is None:
                    raise ValueError(
                        f"Missing labels.{label_key} in {patients_path} at line {line_no}"
                    )
            visits_all = list(rec.get("input_visits", []))
            visits = truncate_visits(visits_all, max_visits=max_visits, mode=visit_truncation)
            if not visits:
                continue
            rec["__input_visits_truncated__"] = visits
            rec["__history_length_full__"] = len(visits_all)
            rec["__history_length_used__"] = len(visits)
            records.append(rec)
            if len(visits) > max_len:
                max_len = len(visits)
            if max_samples is not None and len(records) >= max_samples:
                break

    if not records:
        raise ValueError(f"No usable records found in: {patients_path}")

    n_samples = len(records)
    dyn_dim = len(dynamic_names)
    static_dim = len(static_names)

    x_seq = np.zeros((n_samples, max_len, dyn_dim), dtype=np.float32)
    lengths = np.zeros((n_samples,), dtype=np.int64)
    if multihorizon:
        y_raw = np.zeros((n_samples, len(label_keys)), dtype=np.int64)
        y_masks = np.zeros((n_samples, len(label_keys)), dtype=np.int64)
    else:
        y_raw = np.zeros((n_samples,), dtype=np.int64)
        y_masks = None
    groups = np.zeros((n_samples,), dtype=np.int64)
    sample_ids = np.full((n_samples,), "", dtype=object)
    x_static = np.zeros((n_samples, static_dim), dtype=np.float32) if static_dim > 0 else None
    note_texts = np.full((n_samples, max_len), "", dtype=object)
    visit_ids = np.full((n_samples, max_len), -1, dtype=np.int64)
    meta_rows = []

    for row_idx, rec in enumerate(records):
        patient_id = int(rec["patient_id"])
        visits = rec["__input_visits_truncated__"]
        index_visit = dict(rec.get("index_visit") or rec.get("label_visit") or {})
        lengths[row_idx] = len(visits)
        if multihorizon:
            y_raw[row_idx] = np.asarray(rec["__label_values__"], dtype=np.int64)
            y_masks[row_idx] = np.asarray(rec["__label_masks__"], dtype=np.int64)
        else:
            y_raw[row_idx] = int(rec["labels"][label_key])
        groups[row_idx] = patient_id
        sample_ids[row_idx] = str(rec.get("sample_id") or f"{patient_id}_{index_visit.get('visit_id', -1)}")

        prev_admit = None
        for t, visit in enumerate(visits):
            dyn_offset = 0
            admit_time = _parse_admit_date(visit.get("admit_time"))
            if include_delta_days:
                delta_days = _compute_delta_days(prev_admit, admit_time)
                x_seq[row_idx, t, dyn_offset] = delta_days
                dyn_offset += 1
                prev_admit = admit_time

            has_other_icd = False
            for code in _visit_icd_codes(visit):
                icd_idx = icd_name_to_idx.get(str(code).strip())
                if icd_idx is not None:
                    x_seq[row_idx, t, dyn_offset + icd_idx] = 1.0
                else:
                    has_other_icd = True
            if include_icd_other_bucket and has_other_icd and other_icd_idx is not None:
                x_seq[row_idx, t, dyn_offset + other_icd_idx] = 1.0
            dyn_offset += len(icd_codes) + (1 if include_icd_other_bucket else 0)

            for lab_item in _visit_lab_items(visit):
                lab_idx = lab_name_to_idx.get(str(lab_item.get("name", "")).strip())
                if lab_idx is None:
                    continue
                value = _parse_numeric(lab_item.get("value"))
                if value is None:
                    continue
                x_seq[row_idx, t, dyn_offset + lab_idx] = value
            dyn_offset += len(lab_names)

            if include_lab_mask:
                for lab_item in _visit_lab_items(visit):
                    lab_idx = lab_name_to_idx.get(str(lab_item.get("name", "")).strip())
                    if lab_idx is None:
                        continue
                    value = _parse_numeric(lab_item.get("value"))
                    if value is None:
                        continue
                    x_seq[row_idx, t, dyn_offset + lab_idx] = 1.0
                dyn_offset += len(lab_names)

            if include_omr_features or include_omr_mask:
                omr_map = _build_omr_feature_map(visit)
                if include_omr_features:
                    for name, value in omr_map.items():
                        omr_idx = omr_name_to_idx.get(name)
                        if omr_idx is None or value is None:
                            continue
                        x_seq[row_idx, t, dyn_offset + omr_idx] = value
                    dyn_offset += len(omr_feature_names)
                if include_omr_mask:
                    for name, value in omr_map.items():
                        omr_idx = omr_name_to_idx.get(name)
                        if omr_idx is None or value is None:
                            continue
                        x_seq[row_idx, t, dyn_offset + omr_idx] = 1.0
                    dyn_offset += len(omr_feature_names)

            note_texts[row_idx, t] = _visit_note_text(visit)
            visit_ids[row_idx, t] = int(visit.get("visit_id", -1) or -1)

        if x_static is not None:
            x_static[row_idx] = _build_static_demo_vector(visits[-1], include_static_demo)

        meta_row = {
            "idx": row_idx,
            "sample_id": str(sample_ids[row_idx]),
            "patient_id": patient_id,
            "subject_id": patient_id,
            "hadm_id": int(index_visit.get("visit_id", rec.get("index_visit_id", -1)) or -1),
            "admittime": index_visit.get("admit_time", rec.get("index_time")),
            "subset_split": rec.get("subset_split", rec.get("split")),
            "history_length": int(rec["__history_length_used__"]),
            "history_length_full": int(rec["__history_length_full__"]),
        }
        if multihorizon:
            for h_idx, key in enumerate(label_keys):
                meta_row[f"label_{key}"] = int(y_raw[row_idx, h_idx])
                meta_row[f"mask_{key}"] = int(y_masks[row_idx, h_idx])
        else:
            meta_row[f"label_{label_key}"] = int(rec["labels"][label_key])
        for tag_name, tag_value in (rec.get("hard_negative_tags", {}) or {}).items():
            meta_row[f"tag_{tag_name}"] = bool(tag_value)
        meta_rows.append(meta_row)

    meta_df = pd.DataFrame(meta_rows)
    feature_meta = {
        "dyn_feature_names": dynamic_names,
        "static_feature_names": static_names,
        "structured_schema": str(records[0].get("schema_version", "stroke_prediction_standard_v1")),
        "label_key": label_key,
        "label_keys": label_keys,
        "multihorizon": multihorizon,
        "visit_truncation": visit_truncation,
        "max_visits": max_visits,
        "max_icd_codes": max_icd_codes,
        "include_icd_other_bucket": include_icd_other_bucket,
        "include_omr_features": include_omr_features,
        "include_omr_mask_features": include_omr_mask,
        "omr_feature_names": omr_feature_names,
        "full_icd_vocab_size": len(all_icd_codes),
    }
    return LoadedSequenceBenchmark(
        data_format="carer_jsonl_benchmark",
        X_seq=x_seq,
        X_static=x_static,
        lengths=lengths,
        y_raw=y_raw,
        groups=groups,
        meta_df=meta_df,
        feature_meta=feature_meta,
        note_texts=note_texts,
        visit_ids=visit_ids,
        source_key=str(patients_path),
        y_masks=y_masks,
        label_keys=label_keys,
        sample_ids=sample_ids,
    )


def _visit_icd_codes(visit: dict) -> list[str]:
    if "diagnoses_icd" in visit:
        return [str(item.get("code", "")).strip() for item in visit.get("diagnoses_icd", []) if item.get("code")]
    return [str(code).strip() for code in visit.get("icd9_codes", []) if str(code).strip()]


def _visit_lab_items(visit: dict) -> list[dict]:
    if "labs" in visit:
        return list(visit.get("labs", []))
    return list(visit.get("lab_values", []))


def _visit_note_text(visit: dict) -> str:
    if "notes" in visit:
        notes = visit.get("notes", {}) or {}
        parts = []
        discharge = str(notes.get("discharge", "") or "").strip()
        radiology = str(notes.get("radiology", "") or "").strip()
        if discharge:
            parts.append("[discharge]\n" + discharge)
        if radiology:
            parts.append("[radiology]\n" + radiology)
        return "\n\n".join(parts)
    return str(visit.get("clinical_notes", "") or "")


def _build_omr_feature_map(visit: dict) -> dict[str, float | None]:
    omr = visit.get("omr", []) or []
    out = {name: None for name in DEFAULT_OMR_FEATURE_NAMES}
    for item in omr:
        name = str(item.get("name", "")).strip().lower()
        raw_value = item.get("value")
        if name == "blood_pressure":
            systolic, diastolic = _parse_bp_pair(raw_value)
            out["systolic_bp"] = systolic
            out["diastolic_bp"] = diastolic
        elif name == "bmi":
            out["bmi"] = _parse_numeric(raw_value)
        elif name == "weight":
            out["weight"] = _parse_numeric(raw_value)
        elif name == "height":
            out["height"] = _parse_numeric(raw_value)
        elif name == "egfr":
            out["egfr"] = _parse_numeric(raw_value)
    return out


def _parse_bp_pair(value) -> tuple[float | None, float | None]:
    if value is None:
        return None, None
    text = str(value).strip()
    if "/" not in text:
        return None, None
    left, right = text.split("/", 1)
    return _parse_numeric(left), _parse_numeric(right)


def _parse_numeric(value) -> float | None:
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


def _load_json_if_exists(path: str | None) -> dict | None:
    if not path:
        return None
    path_obj = Path(path)
    if not path_obj.exists():
        return None
    with path_obj.open("r") as f:
        return json.load(f)


def _parse_admit_date(value: str | None) -> pd.Timestamp | None:
    if value in (None, "", np.nan):
        return None
    try:
        ts = pd.to_datetime(value)
    except Exception:
        return None
    if pd.isna(ts):
        return None
    return ts


def _compute_delta_days(prev_admit: pd.Timestamp | None, cur_admit: pd.Timestamp | None) -> float:
    if prev_admit is None or cur_admit is None:
        return 0.0 if prev_admit is None else 30.0
    return float(max(0, (cur_admit - prev_admit).days))


def _build_static_demo_vector(visit: dict, include_static_demo: bool) -> np.ndarray:
    if not include_static_demo:
        return np.zeros((0,), dtype=np.float32)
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
