from __future__ import annotations

import csv
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

from src.sequence.mimiciv_stroke_v2 import (
    DEFAULT_HORIZONS,
    available_history_visits,
    build_core_visits,
    build_lab_index,
    build_note_bank,
    build_omr_index,
    build_prescription_index,
    build_visit_object,
    compact_dict,
    finalize_label_stats,
    is_afib_code,
    is_atherosclerosis_code,
    is_diabetes_code,
    is_heart_failure_code,
    is_hypertension_code,
    is_renal_code,
    iso_or_none,
    json_default,
    make_patient_splits,
    make_visit_end_frame,
    normalize_icd_code,
    normalize_icd_version,
    percentile,
    read_csv_table,
    split_name_for_pid,
    update_label_stats,
    validate_raw_schema,
)


TARGET_LIKE_FEATURE_NAMES = (
    "target_icd_family",
    "prior_or_sequelae_icd",
    "traumatic_intracranial_hemorrhage",
    "note_target_mention",
    "note_ruleout_language",
    "focal_neuro_symptom",
)

EVENT_HARD_NEGATIVE_TAG_NAMES = (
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


AMI_MENTION_RE = re.compile(
    r"\b("
    r"myocardial infarction|heart attack|stemi|nstemi|"
    r"acute coronary syndrome|acs"
    r")\b",
    re.IGNORECASE,
)
AMI_RULEOUT_RE = re.compile(
    r"("
    r"\b(r/o|rule out|ruled out|concern for|evaluate for|evaluation for|workup for)\b.{0,120}"
    r"\b(myocardial infarction|heart attack|stemi|nstemi|acute coronary syndrome|acs)\b"
    r"|"
    r"\b(myocardial infarction|heart attack|stemi|nstemi|acute coronary syndrome|acs)\b.{0,120}"
    r"\b(rule out|ruled out|negative|no evidence|unlikely)\b"
    r")",
    re.IGNORECASE | re.DOTALL,
)
AMI_SIGNAL_RE = re.compile(
    r"\b("
    r"chest pain|angina|troponin|ischemia|ischemic changes|"
    r"st[- ]?elevation|st[- ]?depression|t wave inversion"
    r")\b",
    re.IGNORECASE,
)

AKI_MENTION_RE = re.compile(
    r"\b("
    r"acute kidney injury|acute renal failure|acute tubular necrosis|aki|atn"
    r")\b",
    re.IGNORECASE,
)
AKI_RULEOUT_RE = re.compile(
    r"("
    r"\b(r/o|rule out|ruled out|concern for|evaluate for|evaluation for|workup for)\b.{0,120}"
    r"\b(acute kidney injury|acute renal failure|acute tubular necrosis|aki|atn)\b"
    r"|"
    r"\b(acute kidney injury|acute renal failure|acute tubular necrosis|aki|atn)\b.{0,120}"
    r"\b(rule out|ruled out|negative|no evidence|unlikely|resolved)\b"
    r")",
    re.IGNORECASE | re.DOTALL,
)
AKI_SIGNAL_RE = re.compile(
    r"\b("
    r"creatinine|bun|blood urea nitrogen|oliguria|anuria|"
    r"renal function|nephrotoxic|rising cr|worsening renal"
    r")\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class TaskSpec:
    name: str
    label_prefix: str
    target_name: str
    schema_version: str
    description: str
    icd10_target_prefixes: tuple[str, ...]
    icd9_target_prefixes: tuple[str, ...]
    icd10_prior_or_related_prefixes: tuple[str, ...]
    icd9_prior_or_related_prefixes: tuple[str, ...]
    icd10_non_target_mimic_prefixes: tuple[str, ...]
    icd9_non_target_mimic_prefixes: tuple[str, ...]
    mention_re: re.Pattern[str]
    ruleout_re: re.Pattern[str]
    signal_re: re.Pattern[str]
    icd_target_rules: dict[str, Any]
    target_like_slot_notes: dict[str, str]


@dataclass(frozen=True)
class EventBuildConfig:
    task: str
    mimiciv_hosp_root: Path
    mimiciv_note_root: Path
    output_dir: Path
    horizons: tuple[int, ...] = DEFAULT_HORIZONS
    min_history_visits: int = 1
    max_history_visits: int = 50
    max_patients: int | None = None
    max_samples: int | None = None
    max_note_chars_per_source: int | None = 2000
    chunksize: int = 200_000
    seed: int = 42
    train_ratio: float = 0.70
    val_ratio: float = 0.10
    censoring_policy: str = "observed_only"
    include_notes: bool = True
    include_labs: bool = True
    include_omr: bool = True
    include_prescriptions: bool = False
    require_history_discharge_before_index: bool = True
    filter_labs_after_discharge: bool = True


AMI_SPEC = TaskSpec(
    name="ami",
    label_prefix="ami",
    target_name="acute_myocardial_infarction",
    schema_version="ami_prediction_standard_v2_1",
    description=(
        "Predict target ICD-coded acute myocardial infarction admissions from completed "
        "prior MIMIC-IV admissions."
    ),
    icd10_target_prefixes=("I21", "I22"),
    icd9_target_prefixes=("410",),
    icd10_prior_or_related_prefixes=("I20", "I24", "I25", "Z951", "Z955"),
    icd9_prior_or_related_prefixes=("411", "412", "413", "414", "V4581", "V4582"),
    icd10_non_target_mimic_prefixes=("I20", "I24"),
    icd9_non_target_mimic_prefixes=("411", "413"),
    mention_re=AMI_MENTION_RE,
    ruleout_re=AMI_RULEOUT_RE,
    signal_re=AMI_SIGNAL_RE,
    icd_target_rules={
        "icd10": {
            "target": ["I21 acute myocardial infarction", "I22 subsequent myocardial infarction"],
            "related_not_target": [
                "I20 angina pectoris",
                "I24 other acute ischemic heart disease",
                "I25 chronic ischemic heart disease including I25.2 old MI",
                "Z95.1 CABG status",
                "Z95.5 coronary angioplasty implant/graft status",
            ],
        },
        "icd9": {
            "target": ["410 acute myocardial infarction"],
            "related_not_target": [
                "411 other acute/subacute ischemic heart disease",
                "412 old myocardial infarction",
                "413 angina pectoris",
                "414 chronic ischemic heart disease",
                "V45.81 aortocoronary bypass status",
                "V45.82 percutaneous transluminal coronary angioplasty status",
            ],
        },
    },
    target_like_slot_notes={
        "target_icd_family": "AMI target ICD in a completed history admission: ICD-10 I21/I22 or ICD-9 410.",
        "prior_or_sequelae_icd": "Non-target prior/chronic coronary disease or coronary procedure status.",
        "traumatic_intracranial_hemorrhage": (
            "Legacy feature slot reused for non-target acute coronary mimic/complication codes "
            "such as angina or other acute ischemic heart disease."
        ),
        "note_target_mention": "History note mentions AMI/MI/STEMI/NSTEMI/ACS.",
        "note_ruleout_language": "History note contains rule-out or no-evidence AMI language.",
        "focal_neuro_symptom": "Legacy feature slot reused for AMI symptom/evidence text such as chest pain or troponin.",
    },
)

AKI_SPEC = TaskSpec(
    name="aki",
    label_prefix="aki",
    target_name="acute_kidney_injury",
    schema_version="aki_prediction_standard_v2_1",
    description=(
        "Predict target ICD-coded acute kidney injury admissions from completed prior "
        "MIMIC-IV admissions."
    ),
    icd10_target_prefixes=("N17",),
    icd9_target_prefixes=("584",),
    icd10_prior_or_related_prefixes=("N18", "N19", "Z992"),
    icd9_prior_or_related_prefixes=("585", "586", "V4511", "V56"),
    icd10_non_target_mimic_prefixes=("N18", "N19", "Z992"),
    icd9_non_target_mimic_prefixes=("585", "586", "V4511", "V56"),
    mention_re=AKI_MENTION_RE,
    ruleout_re=AKI_RULEOUT_RE,
    signal_re=AKI_SIGNAL_RE,
    icd_target_rules={
        "icd10": {
            "target": ["N17 acute kidney failure"],
            "related_not_target": [
                "N18 chronic kidney disease",
                "N19 unspecified kidney failure",
                "Z99.2 dependence on renal dialysis",
            ],
        },
        "icd9": {
            "target": ["584 acute kidney failure"],
            "related_not_target": [
                "585 chronic kidney disease",
                "586 renal failure unspecified",
                "V45.11 renal dialysis status",
                "V56 dialysis care",
            ],
        },
    },
    target_like_slot_notes={
        "target_icd_family": "AKI target ICD in a completed history admission: ICD-10 N17 or ICD-9 584.",
        "prior_or_sequelae_icd": "Non-target chronic kidney disease, renal failure, or dialysis status ICD.",
        "traumatic_intracranial_hemorrhage": (
            "Legacy feature slot reused for renal mimic/chronic burden ICD rather than stroke hemorrhage."
        ),
        "note_target_mention": "History note mentions AKI, acute renal failure, or acute tubular necrosis.",
        "note_ruleout_language": "History note contains rule-out, no-evidence, unlikely, or resolved AKI language.",
        "focal_neuro_symptom": "Legacy feature slot reused for AKI renal-function signal text.",
    },
)

TASK_SPECS = {
    AMI_SPEC.name: AMI_SPEC,
    AKI_SPEC.name: AKI_SPEC,
}


def get_task_spec(task: str) -> TaskSpec:
    key = str(task).strip().lower()
    if key not in TASK_SPECS:
        raise ValueError(f"Unsupported task={task!r}. Choose from: {sorted(TASK_SPECS)}")
    return TASK_SPECS[key]


def has_prefix(code: str, prefixes: tuple[str, ...]) -> bool:
    return any(code.startswith(prefix) for prefix in prefixes)


def classify_event_code(code: Any, version: Any, spec: TaskSpec | str) -> dict[str, Any]:
    if isinstance(spec, str):
        spec = get_task_spec(spec)
    raw = normalize_icd_code(code)
    ver = normalize_icd_version(version)
    out = {
        "is_target_event": False,
        "is_prior_or_related_event": False,
        "is_non_target_mimic_or_complication": False,
        "event_group": None,
    }
    if not raw or ver is None:
        return out

    if ver == 10:
        out["is_target_event"] = has_prefix(raw, spec.icd10_target_prefixes)
        out["is_prior_or_related_event"] = (not out["is_target_event"]) and has_prefix(
            raw,
            spec.icd10_prior_or_related_prefixes,
        )
        out["is_non_target_mimic_or_complication"] = has_prefix(raw, spec.icd10_non_target_mimic_prefixes)
    else:
        out["is_target_event"] = has_prefix(raw, spec.icd9_target_prefixes)
        out["is_prior_or_related_event"] = (not out["is_target_event"]) and has_prefix(
            raw,
            spec.icd9_prior_or_related_prefixes,
        )
        out["is_non_target_mimic_or_complication"] = has_prefix(raw, spec.icd9_non_target_mimic_prefixes)

    if out["is_target_event"]:
        out["event_group"] = spec.target_name
    elif out["is_prior_or_related_event"]:
        out["event_group"] = "prior_or_related"
    elif out["is_non_target_mimic_or_complication"]:
        out["event_group"] = "non_target_mimic_or_complication"
    return out


def build_event_diagnosis_indexes(cfg: EventBuildConfig, spec: TaskSpec, eligible_subjects: set[int]):
    d_icd = read_csv_table(
        cfg.mimiciv_hosp_root,
        "d_icd_diagnoses.csv",
        usecols=["icd_code", "icd_version", "long_title"],
    )
    title_lookup = {
        (normalize_icd_code(row.icd_code), normalize_icd_version(row.icd_version)): str(row.long_title)
        for row in d_icd.itertuples(index=False)
    }
    diagnoses = read_csv_table(
        cfg.mimiciv_hosp_root,
        "diagnoses_icd.csv",
        usecols=["subject_id", "hadm_id", "seq_num", "icd_code", "icd_version"],
    )
    diagnoses = diagnoses[diagnoses["subject_id"].isin(eligible_subjects)].dropna(
        subset=["hadm_id", "icd_code", "icd_version"]
    )
    diagnoses["subject_id"] = diagnoses["subject_id"].astype(int)
    diagnoses["hadm_id"] = diagnoses["hadm_id"].astype(int)
    diagnoses["seq_num"] = pd.to_numeric(diagnoses["seq_num"], errors="coerce")
    diagnoses["icd_version"] = diagnoses["icd_version"].astype(int)
    diagnoses["icd_code_norm"] = diagnoses["icd_code"].map(normalize_icd_code)
    diagnoses = diagnoses.sort_values(["subject_id", "hadm_id", "seq_num", "icd_version", "icd_code_norm"])

    diag_by_hadm: dict[tuple[int, int], list[dict[str, Any]]] = defaultdict(list)
    events_by_subject: dict[int, list[dict[str, Any]]] = defaultdict(list)
    event_group_counts = Counter()
    target_code_counts = Counter()
    related_code_counts = Counter()

    target_flag_key = f"is_target_{spec.label_prefix}"
    related_flag_key = f"is_prior_or_related_{spec.label_prefix}"
    mimic_flag_key = f"is_non_target_mimic_or_complication_{spec.label_prefix}"

    for row in diagnoses.itertuples(index=False):
        pid = int(row.subject_id)
        hadm = int(row.hadm_id)
        version = int(row.icd_version)
        code = str(row.icd_code_norm)
        title = title_lookup.get((code, version), code)
        info = classify_event_code(code, version, spec)
        rec = compact_dict(
            {
                "code": f"{version}:{code}",
                "raw_code": str(row.icd_code),
                "icd_version": version,
                "name": title,
                "seq_num": int(row.seq_num) if not pd.isna(row.seq_num) else None,
                "event_task": spec.name,
                "event_group": info["event_group"],
                "is_target_event": bool(info["is_target_event"]),
                target_flag_key: bool(info["is_target_event"]),
                "is_prior_or_related_event": bool(info["is_prior_or_related_event"]),
                related_flag_key: bool(info["is_prior_or_related_event"]),
                "is_non_target_mimic_or_complication": bool(info["is_non_target_mimic_or_complication"]),
                mimic_flag_key: bool(info["is_non_target_mimic_or_complication"]),
            }
        )
        diag_by_hadm[(pid, hadm)].append(rec)
        if info["is_target_event"]:
            events_by_subject[pid].append(
                {
                    "hadm_id": hadm,
                    "event_group": info["event_group"],
                    "code": rec["code"],
                    "name": title,
                }
            )
            event_group_counts[str(info["event_group"])] += 1
            target_code_counts[rec["code"]] += 1
        elif info["is_prior_or_related_event"]:
            related_code_counts[rec["code"]] += 1
    diagnosis_stats = {
        "event_group_counts": dict(event_group_counts),
        "target_code_counts": dict(target_code_counts.most_common(100)),
        "related_code_counts": dict(related_code_counts.most_common(100)),
    }
    return diag_by_hadm, events_by_subject, diagnosis_stats


def event_records_for_patient(
    visits: list[dict[str, Any]],
    events_by_subject: dict[int, list[dict[str, Any]]],
) -> list[dict[str, Any]]:
    pid = int(visits[0]["subject_id"]) if visits else -1
    admit_lookup = {int(v["hadm_id"]): v["admittime"] for v in visits}
    by_hadm: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for rec in events_by_subject.get(pid, []):
        by_hadm[int(rec["hadm_id"])].append(rec)
    events = []
    for hadm, rows in by_hadm.items():
        if hadm not in admit_lookup:
            continue
        events.append(
            {
                "hadm_id": int(hadm),
                "event_time": admit_lookup[hadm],
                "event_groups": sorted({str(r["event_group"]) for r in rows if r.get("event_group")}),
                "codes": sorted({str(r["code"]) for r in rows}),
            }
        )
    return sorted(events, key=lambda rec: (rec["event_time"], rec["hadm_id"]))


def first_event_on_or_after(events: list[dict[str, Any]], index_time: pd.Timestamp) -> dict[str, Any] | None:
    for event in events:
        event_time = event["event_time"]
        if pd.notna(event_time) and event_time >= index_time:
            return event
    return None


def compute_event_horizon_labels(
    index_time: pd.Timestamp,
    event_time: pd.Timestamp | None,
    censor_time: pd.Timestamp | None,
    horizons: Iterable[int],
    *,
    label_prefix: str,
    censoring_policy: str = "observed_only",
) -> tuple[dict[str, int], dict[str, int]]:
    labels: dict[str, int] = {}
    masks: dict[str, int] = {}
    for h in horizons:
        key = f"{label_prefix}_{int(h)}d"
        horizon_time = index_time + pd.Timedelta(days=int(h))
        has_event = event_time is not None and pd.notna(event_time) and index_time <= event_time <= horizon_time
        labels[key] = int(bool(has_event))
        if has_event or censoring_policy == "assume_negative":
            masks[key] = 1
        else:
            masks[key] = int(censor_time is not None and pd.notna(censor_time) and censor_time >= horizon_time)
    return labels, masks


def _visit_note_text(visit: dict[str, Any]) -> str:
    return "\n".join(text for text in (visit.get("notes", {}) or {}).values() if text)


def diagnosis_feature_flags(history_visits: list[dict[str, Any]], spec: TaskSpec) -> dict[str, bool]:
    flags = {
        "prior_target_event": False,
        "prior_related_event": False,
        "non_target_mimic_or_complication": False,
        "hypertension": False,
        "diabetes": False,
        "afib_or_heart_failure": False,
        "atherosclerotic_burden": False,
        "renal_burden": False,
    }
    for visit in history_visits:
        for dx in visit.get("diagnoses_icd", []) or []:
            version = normalize_icd_version(dx.get("icd_version"))
            code = normalize_icd_code(dx.get("raw_code") or str(dx.get("code", "")).split(":")[-1])
            info = classify_event_code(code, version, spec)
            flags["prior_target_event"] = flags["prior_target_event"] or bool(info["is_target_event"])
            flags["prior_related_event"] = flags["prior_related_event"] or bool(info["is_prior_or_related_event"])
            flags["non_target_mimic_or_complication"] = flags["non_target_mimic_or_complication"] or bool(
                info["is_non_target_mimic_or_complication"]
            )
            flags["hypertension"] = flags["hypertension"] or is_hypertension_code(code, version)
            flags["diabetes"] = flags["diabetes"] or is_diabetes_code(code, version)
            flags["afib_or_heart_failure"] = (
                flags["afib_or_heart_failure"] or is_afib_code(code, version) or is_heart_failure_code(code, version)
            )
            flags["atherosclerotic_burden"] = flags["atherosclerotic_burden"] or is_atherosclerosis_code(code, version)
            flags["renal_burden"] = flags["renal_burden"] or is_renal_code(code, version)
    return flags


def text_feature_flags(history_visits: list[dict[str, Any]], spec: TaskSpec) -> dict[str, bool]:
    all_text = "\n".join(_visit_note_text(visit) for visit in history_visits)
    return {
        "note_mentions_target_but_no_target": bool(spec.mention_re.search(all_text)),
        "target_ruleout_language": bool(spec.ruleout_re.search(all_text)),
        "target_symptom_or_lab_signal": bool(spec.signal_re.search(all_text)),
    }


def hard_negative_tags(history_visits: list[dict[str, Any]], labels: dict[str, int], spec: TaskSpec) -> dict[str, bool]:
    dx_flags = diagnosis_feature_flags(history_visits, spec)
    text_flags = text_feature_flags(history_visits, spec)
    if spec.name == "aki":
        chronic_components = [
            dx_flags["renal_burden"],
            dx_flags["diabetes"],
            dx_flags["afib_or_heart_failure"],
            dx_flags["hypertension"],
        ]
    else:
        chronic_components = [
            dx_flags["hypertension"],
            dx_flags["diabetes"],
            dx_flags["afib_or_heart_failure"],
            dx_flags["atherosclerotic_burden"],
            dx_flags["renal_burden"],
        ]
    tags = {
        "prior_target_event": dx_flags["prior_target_event"],
        "prior_related_event": dx_flags["prior_related_event"],
        "target_ruleout_language": text_flags["target_ruleout_language"],
        "target_symptom_or_lab_signal": text_flags["target_symptom_or_lab_signal"],
        "note_mentions_target_but_no_target": text_flags["note_mentions_target_but_no_target"],
        "high_chronic_risk_burden": sum(bool(v) for v in chronic_components) >= 2,
        "cardiovascular_burden": (
            dx_flags["hypertension"]
            or dx_flags["diabetes"]
            or dx_flags["afib_or_heart_failure"]
            or dx_flags["atherosclerotic_burden"]
        ),
        "renal_burden": dx_flags["renal_burden"],
    }
    any_observed_positive = any(int(v) == 1 for v in labels.values())
    tags["hard_negative_candidate"] = any(tags.values()) and not any_observed_positive
    return tags


def target_like_features_for_visit(visit: dict[str, Any], spec: TaskSpec) -> dict[str, float]:
    dx_flags = diagnosis_feature_flags([visit], spec)
    text_flags = text_feature_flags([visit], spec)
    return {
        "target_icd_family": float(dx_flags["prior_target_event"]),
        "prior_or_sequelae_icd": float(dx_flags["prior_related_event"]),
        "traumatic_intracranial_hemorrhage": float(dx_flags["non_target_mimic_or_complication"]),
        "note_target_mention": float(text_flags["note_mentions_target_but_no_target"]),
        "note_ruleout_language": float(text_flags["target_ruleout_language"]),
        "focal_neuro_symptom": float(text_flags["target_symptom_or_lab_signal"]),
    }


def init_label_stats(horizons: Iterable[int], label_prefix: str) -> dict[str, Any]:
    keys = [f"{label_prefix}_{int(h)}d" for h in horizons]
    return {
        "samples_total": 0,
        "horizons": {key: {"total": 0, "observed": 0, "positive": 0} for key in keys},
        "splits": {
            split: {
                "samples": 0,
                "horizons": {key: {"total": 0, "observed": 0, "positive": 0} for key in keys},
            }
            for split in ("train", "val", "test")
        },
        "hard_negative_tags": Counter(),
    }


def build_mimiciv_event_dataset(cfg: EventBuildConfig) -> dict[str, Any]:
    if cfg.censoring_policy not in {"observed_only", "assume_negative"}:
        raise ValueError("censoring_policy must be one of: observed_only, assume_negative")
    spec = get_task_spec(cfg.task)
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    schema = validate_raw_schema(cfg)  # type: ignore[arg-type]

    patient_visits, censor_by_subject, dod_by_subject = build_core_visits(cfg)  # type: ignore[arg-type]
    eligible_subjects = set(patient_visits)
    diag_by_hadm, events_by_subject, diagnosis_stats = build_event_diagnosis_indexes(cfg, spec, eligible_subjects)
    visit_end_frame = make_visit_end_frame(patient_visits)
    lab_by_hadm, lab_filter_stats = build_lab_index(cfg, eligible_subjects, visit_end_frame)  # type: ignore[arg-type]
    omr_by_subject = build_omr_index(cfg, eligible_subjects)  # type: ignore[arg-type]
    med_by_hadm = build_prescription_index(cfg, eligible_subjects)  # type: ignore[arg-type]
    note_bank = build_note_bank(cfg, eligible_subjects)  # type: ignore[arg-type]
    splits = make_patient_splits(sorted(eligible_subjects), cfg)  # type: ignore[arg-type]

    split_sample_ids = {"train": [], "val": [], "test": []}
    split_patient_ids = {key: sorted(values) for key, values in splits.items()}
    label_stats = init_label_stats(cfg.horizons, spec.label_prefix)
    label_keys = [f"{spec.label_prefix}_{int(h)}d" for h in cfg.horizons]

    audit = {
        "schema_version": spec.schema_version,
        "task": spec.name,
        "sources": {
            "mimiciv_hosp_root": str(cfg.mimiciv_hosp_root),
            "mimiciv_note_root": str(cfg.mimiciv_note_root),
        },
        "raw_schema_columns": schema,
        "config": {
            "task": spec.name,
            "horizons": list(cfg.horizons),
            "min_history_visits": cfg.min_history_visits,
            "max_history_visits": cfg.max_history_visits,
            "max_patients": cfg.max_patients,
            "max_samples": cfg.max_samples,
            "max_note_chars_per_source": cfg.max_note_chars_per_source,
            "censoring_policy": cfg.censoring_policy,
            "include_notes": cfg.include_notes,
            "include_labs": cfg.include_labs,
            "include_omr": cfg.include_omr,
            "include_prescriptions": cfg.include_prescriptions,
            "require_history_discharge_before_index": cfg.require_history_discharge_before_index,
            "filter_labs_after_discharge": cfg.filter_labs_after_discharge,
        },
        "eligible_subjects": len(eligible_subjects),
        "candidate_samples_considered": 0,
        "samples_skipped_insufficient_available_history": 0,
        "samples_written": 0,
        "leakage": {
            "input_visit_time_violations": 0,
            "input_visit_discharge_time_violations": 0,
            "note_leakage_violations": 0,
            "lab_future_violations": 0,
            "notes_excluded_after_index": 0,
        },
        "feature_filtering": {
            "lab_filtering": lab_filter_stats,
        },
        "history_availability": {
            "required_history_discharge_before_index": cfg.require_history_discharge_before_index,
            "excluded_history_visit_placements": Counter(),
        },
        "history_length": [],
        "note_coverage": {"samples_with_any_note": 0, "visits_with_any_note": 0, "input_visits_total": 0},
        "diagnosis_task_stats": diagnosis_stats,
    }

    manifest = {
        "schema_version": spec.schema_version,
        "task": {
            "name": f"{spec.name}_multihorizon_history_to_index",
            "target": spec.target_name,
            "description": spec.description,
            "label_prefix": spec.label_prefix,
            "label_keys": label_keys,
            "horizons_days": list(cfg.horizons),
            "sample_unit": "index_admission",
            "input_rule": "all input visits must have admittime and dischtime strictly before index_time",
            "diagnosis_rule": "history ICD diagnoses are included only from completed admissions with dischtime before index_time",
            "lab_rule": "lab events are aggregated only when charttime is on or before the source admission dischtime; history lab aggregates must remain before index_time",
            "omr_rule": "OMR snapshots use the latest chartdate on or before each history visit admittime",
            "note_rule": "notes are included only when storetime if present else charttime is strictly before index_time",
            "label_rule": (
                f"{spec.target_name} event is first target ICD-coded admission with admittime in "
                "[index_time, index_time + horizon]; the index admission itself is never used as input."
            ),
            "censoring_policy": cfg.censoring_policy,
        },
        "icd_target_rules": spec.icd_target_rules,
        "target_like_features": {
            "names": list(TARGET_LIKE_FEATURE_NAMES),
            "slot_notes": spec.target_like_slot_notes,
        },
        "hard_negative_tags": list(EVENT_HARD_NEGATIVE_TAG_NAMES),
    }

    hard_tags_path = cfg.output_dir / "hard_negative_tags.csv"
    samples_path = cfg.output_dir / "patients_multihorizon.jsonl"
    hard_fieldnames = ["sample_id", "patient_id", "index_visit_id", "split"] + list(EVENT_HARD_NEGATIVE_TAG_NAMES)

    with samples_path.open("w") as samples_f, hard_tags_path.open("w", newline="") as hard_f:
        hard_writer = csv.DictWriter(hard_f, fieldnames=hard_fieldnames)
        hard_writer.writeheader()
        stop = False
        for pid in sorted(patient_visits):
            visits = sorted(patient_visits[pid], key=lambda v: (v["admittime"], v["hadm_id"]))
            events = event_records_for_patient(visits, events_by_subject)
            split_name = split_name_for_pid(pid, splits)
            censor_time = censor_by_subject.get(pid)
            for index_pos in range(cfg.min_history_visits, len(visits)):
                index_visit = visits[index_pos]
                index_time = pd.Timestamp(index_visit["admittime"])
                audit["candidate_samples_considered"] += 1
                available_history, excluded_reasons = available_history_visits(
                    visits[:index_pos],
                    index_time,
                    cfg,  # type: ignore[arg-type]
                )
                for reason, count in excluded_reasons.items():
                    audit["history_availability"]["excluded_history_visit_placements"][reason] += int(count)
                if len(available_history) < cfg.min_history_visits:
                    audit["samples_skipped_insufficient_available_history"] += 1
                    continue

                history_raw = available_history[-cfg.max_history_visits :]
                input_visits = []
                sample_leakage = {
                    "excluded_notes_after_index": 0,
                    "lab_future_violations": 0,
                    "input_visit_time_violations": 0,
                    "input_visit_discharge_time_violations": 0,
                }
                for hist_visit in history_raw:
                    if pd.Timestamp(hist_visit["admittime"]) >= index_time:
                        sample_leakage["input_visit_time_violations"] += 1
                    discharge_time = pd.to_datetime(hist_visit.get("dischtime"), errors="coerce")
                    if cfg.require_history_discharge_before_index and (
                        pd.isna(discharge_time) or discharge_time >= index_time
                    ):
                        sample_leakage["input_visit_discharge_time_violations"] += 1
                    visit_obj, leak_counts = build_visit_object(
                        hist_visit,
                        index_time,
                        diag_by_hadm,
                        lab_by_hadm,
                        med_by_hadm,
                        omr_by_subject,
                        note_bank,
                        cfg,  # type: ignore[arg-type]
                    )
                    visit_obj["target_like_features"] = target_like_features_for_visit(visit_obj, spec)
                    sample_leakage["excluded_notes_after_index"] += leak_counts["excluded_notes_after_index"]
                    sample_leakage["lab_future_violations"] += leak_counts["lab_future_violations"]
                    input_visits.append(visit_obj)

                first_event = first_event_on_or_after(events, index_time)
                event_time = first_event["event_time"] if first_event is not None else None
                labels, masks = compute_event_horizon_labels(
                    index_time,
                    event_time,
                    censor_time,
                    cfg.horizons,
                    label_prefix=spec.label_prefix,
                    censoring_policy=cfg.censoring_policy,
                )
                tags = hard_negative_tags(input_visits, labels, spec)
                sample_id = f"{spec.label_prefix}_{pid}_{int(index_visit['hadm_id'])}"

                record = {
                    "schema_version": spec.schema_version,
                    "task": spec.name,
                    "sample_id": sample_id,
                    "patient_id": int(pid),
                    "subject_id": int(pid),
                    "index_visit_id": int(index_visit["hadm_id"]),
                    "index_time": iso_or_none(index_time),
                    "history_start_time": iso_or_none(history_raw[0]["admittime"]) if history_raw else None,
                    "history_end_time": iso_or_none(history_raw[-1]["dischtime"]) if history_raw else None,
                    "history_length": len(input_visits),
                    "input_visits": input_visits,
                    "index_visit": {
                        "visit_id": int(index_visit["hadm_id"]),
                        "admit_time": iso_or_none(index_visit["admittime"]),
                        "discharge_time": iso_or_none(index_visit["dischtime"]),
                        "demographics": {
                            "age": int(index_visit["age"]),
                            "sex": index_visit["sex"],
                            "race": index_visit["race"],
                        },
                    },
                    "labels": labels,
                    "label_masks": masks,
                    "event": {
                        "target": spec.target_name,
                        "first_event_time": iso_or_none(event_time),
                        "first_event_visit_id": int(first_event["hadm_id"]) if first_event else None,
                        "first_event_groups": first_event.get("event_groups", []) if first_event else [],
                        "first_event_codes": first_event.get("codes", []) if first_event else [],
                        "days_to_event": (
                            float((event_time - index_time).total_seconds() / 86400.0)
                            if event_time is not None and pd.notna(event_time)
                            else None
                        ),
                    },
                    "followup": {
                        "censor_time": iso_or_none(censor_time),
                        "dod": iso_or_none(dod_by_subject.get(pid)),
                    },
                    "hard_negative_tags": tags,
                    "split": split_name,
                }
                samples_f.write(json.dumps(record, default=json_default) + "\n")
                split_sample_ids[split_name].append(sample_id)
                hard_writer.writerow(
                    {
                        "sample_id": sample_id,
                        "patient_id": int(pid),
                        "index_visit_id": int(index_visit["hadm_id"]),
                        "split": split_name,
                        **{key: int(bool(tags.get(key, False))) for key in hard_fieldnames[4:]},
                    }
                )

                update_label_stats(label_stats, split_name, labels, masks, tags)
                audit["samples_written"] += 1
                audit["history_length"].append(len(input_visits))
                audit["leakage"]["notes_excluded_after_index"] += sample_leakage["excluded_notes_after_index"]
                audit["leakage"]["lab_future_violations"] += sample_leakage["lab_future_violations"]
                audit["leakage"]["input_visit_time_violations"] += sample_leakage["input_visit_time_violations"]
                audit["leakage"]["input_visit_discharge_time_violations"] += sample_leakage[
                    "input_visit_discharge_time_violations"
                ]
                audit["note_coverage"]["input_visits_total"] += len(input_visits)
                sample_has_note = False
                for visit in input_visits:
                    if any((visit.get("notes") or {}).values()):
                        sample_has_note = True
                        audit["note_coverage"]["visits_with_any_note"] += 1
                if sample_has_note:
                    audit["note_coverage"]["samples_with_any_note"] += 1

                if cfg.max_samples is not None and audit["samples_written"] >= cfg.max_samples:
                    stop = True
                    break
            if stop:
                break

    audit["history_length_summary"] = {
        "min": int(min(audit["history_length"])) if audit["history_length"] else 0,
        "median": percentile(audit["history_length"], 50),
        "p75": percentile(audit["history_length"], 75),
        "p95": percentile(audit["history_length"], 95),
        "max": int(max(audit["history_length"])) if audit["history_length"] else 0,
    }
    del audit["history_length"]
    if audit["samples_written"]:
        audit["note_coverage"]["sample_note_coverage"] = (
            audit["note_coverage"]["samples_with_any_note"] / audit["samples_written"]
        )
    if audit["note_coverage"]["input_visits_total"]:
        audit["note_coverage"]["visit_note_coverage"] = (
            audit["note_coverage"]["visits_with_any_note"] / audit["note_coverage"]["input_visits_total"]
        )

    with (cfg.output_dir / "split.json").open("w") as f:
        json.dump({"samples": split_sample_ids, "patients": split_patient_ids}, f, indent=2)
    with (cfg.output_dir / "dataset_manifest.json").open("w") as f:
        json.dump(manifest, f, indent=2)
    final_stats = finalize_label_stats(label_stats)
    with (cfg.output_dir / "label_stats.json").open("w") as f:
        json.dump(final_stats, f, indent=2)
    with (cfg.output_dir / "leakage_audit.json").open("w") as f:
        json.dump(audit, f, indent=2)
    with (cfg.output_dir / "cohort_manifest.md").open("w") as f:
        f.write(render_event_cohort_manifest(manifest, audit, final_stats))
    return {"audit": audit, "label_stats": final_stats, "manifest": manifest}


def render_event_cohort_manifest(manifest: dict[str, Any], audit: dict[str, Any], label_stats: dict[str, Any]) -> str:
    lines = [
        f"# {manifest['task']['target']} Prediction Standard v2.1 Cohort",
        "",
        "## Task",
        "",
        f"- Target: `{manifest['task']['target']}`",
        f"- Label keys: `{manifest['task']['label_keys']}`",
        f"- Horizons: `{manifest['task']['horizons_days']}` days",
        f"- Sample unit: `{manifest['task']['sample_unit']}`",
        f"- Input rule: {manifest['task']['input_rule']}",
        f"- Note rule: {manifest['task']['note_rule']}",
        f"- Label rule: {manifest['task']['label_rule']}",
        f"- Censoring policy: `{manifest['task']['censoring_policy']}`",
        "",
        "## Counts",
        "",
        f"- Eligible subjects: {audit['eligible_subjects']}",
        f"- Candidate samples considered: {audit.get('candidate_samples_considered', audit['samples_written'])}",
        f"- Samples skipped for insufficient available history: {audit.get('samples_skipped_insufficient_available_history', 0)}",
        f"- Samples written: {audit['samples_written']}",
        f"- History length summary: {audit['history_length_summary']}",
        f"- Note coverage: {audit['note_coverage']}",
        f"- Lab filtering: {audit.get('feature_filtering', {}).get('lab_filtering', {})}",
        f"- Excluded history visit placements: {dict(audit.get('history_availability', {}).get('excluded_history_visit_placements', {}))}",
        "",
        "## Label Statistics",
        "",
        "| Horizon | Total | Observed | Positive | Prevalence observed |",
        "|---|---:|---:|---:|---:|",
    ]
    for key, stats in label_stats["horizons"].items():
        lines.append(
            f"| {key} | {stats['total']} | {stats['observed']} | {stats['positive']} | "
            f"{stats['prevalence_observed']:.6f} |"
        )
    lines.extend(
        [
            "",
            "## Leakage Audit",
            "",
            f"- Input visit admit-time violations: {audit['leakage']['input_visit_time_violations']}",
            f"- Input visit discharge-time violations: {audit['leakage'].get('input_visit_discharge_time_violations', 0)}",
            f"- Lab future violations: {audit['leakage']['lab_future_violations']}",
            f"- Note leakage violations: {audit['leakage']['note_leakage_violations']}",
            f"- Notes excluded after index: {audit['leakage']['notes_excluded_after_index']}",
            "",
            "## ICD Target Rules",
            "",
            "```json",
            json.dumps(manifest["icd_target_rules"], indent=2),
            "```",
            "",
            "## Task-Specific Target-Like Feature Slots",
            "",
            "```json",
            json.dumps(manifest["target_like_features"], indent=2),
            "```",
            "",
        ]
    )
    return "\n".join(lines)
