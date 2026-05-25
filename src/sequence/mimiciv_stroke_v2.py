from __future__ import annotations

import csv
import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd


DEFAULT_HORIZONS = (7, 30, 90, 180, 365)
SCHEMA_VERSION = "stroke_prediction_standard_v2_1"

DEFAULT_LAB_ITEMS = {
    "glucose": (50931,),
    "hba1c": (50852,),
    "creatinine": (50912,),
    "blood_urea_nitrogen": (51006,),
    "total_cholesterol": (50907,),
    "ldl_c": (50905, 50906),
    "hdl_c": (50904,),
    "triglycerides": (51000,),
    "pt": (51274,),
    "inr": (51237,),
    "aptt": (51275,),
    "hemoglobin": (51222,),
    "platelet_count": (51265,),
    "white_blood_cells": (51301,),
    "c_reactive_protein": (50889,),
}

DEFAULT_OMR_NAMES = {
    "blood_pressure": (
        "Blood Pressure",
        "Blood Pressure Sitting",
        "Blood Pressure Standing (1 min)",
        "Blood Pressure Standing (3 mins)",
        "Blood Pressure Standing",
        "Blood Pressure Lying",
    ),
    "bmi": ("BMI (kg/m2)", "BMI"),
    "weight": ("Weight (Lbs)", "Weight"),
    "height": ("Height (Inches)", "Height"),
    "egfr": ("eGFR",),
}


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


def table_path(root: str | Path, filename: str) -> Path:
    root = Path(root)
    direct = root / filename
    if direct.exists():
        return direct
    gz = root / f"{filename}.gz"
    if gz.exists():
        return gz
    raise FileNotFoundError(f"Cannot find {filename} or {filename}.gz under {root}")


def read_csv_table(
    root: str | Path,
    filename: str,
    *,
    usecols: list[str] | None = None,
    chunksize: int | None = None,
):
    path = table_path(root, filename)
    return pd.read_csv(
        path,
        usecols=usecols,
        compression="infer",
        low_memory=False,
        chunksize=chunksize,
    )


def validate_schema(root: str | Path, filename: str, required: Iterable[str]) -> list[str]:
    path = table_path(root, filename)
    header = pd.read_csv(path, compression="infer", nrows=0).columns.tolist()
    missing = sorted(set(required) - set(header))
    if missing:
        raise ValueError(f"{path} missing required columns: {missing}; header={header}")
    return header


def normalize_icd_code(code: Any) -> str:
    return str(code or "").strip().upper().replace(".", "").replace(" ", "")


def normalize_icd_version(version: Any) -> int | None:
    try:
        value = int(version)
    except (TypeError, ValueError):
        return None
    return value if value in {9, 10} else None


def is_icd10_prefix(code: str, prefixes: tuple[str, ...]) -> bool:
    return any(code.startswith(prefix) for prefix in prefixes)


def is_icd9_prefix(code: str, prefixes: tuple[str, ...]) -> bool:
    return any(code.startswith(prefix) for prefix in prefixes)


def is_icd9_ischemic_occlusion(code: str) -> bool:
    return code.startswith(("433", "434")) and len(code) >= 5 and code[4] == "1"


def classify_stroke_code(code: Any, version: Any, *, include_i64: bool = True) -> dict[str, Any]:
    raw = normalize_icd_code(code)
    ver = normalize_icd_version(version)
    out = {
        "is_target_stroke": False,
        "stroke_subtype": None,
        "is_tia": False,
        "is_prior_or_sequelae": False,
        "is_traumatic_intracranial_hemorrhage": False,
    }
    if not raw or ver is None:
        return out

    if ver == 10:
        if is_icd10_prefix(raw, ("I60", "I61", "I62")):
            out["is_target_stroke"] = True
            out["stroke_subtype"] = "hemorrhagic"
        elif raw.startswith("I63"):
            out["is_target_stroke"] = True
            out["stroke_subtype"] = "ischemic"
        elif include_i64 and raw.startswith("I64"):
            out["is_target_stroke"] = True
            out["stroke_subtype"] = "unspecified"
        elif raw.startswith("G45"):
            out["is_tia"] = True
        elif raw.startswith(("I69", "Z8673")):
            out["is_prior_or_sequelae"] = True
        elif raw.startswith(("S063", "S064", "S065", "S066")):
            out["is_traumatic_intracranial_hemorrhage"] = True
        return out

    if is_icd9_prefix(raw, ("430", "431", "432")):
        out["is_target_stroke"] = True
        out["stroke_subtype"] = "hemorrhagic"
    elif is_icd9_ischemic_occlusion(raw) or raw.startswith("436"):
        out["is_target_stroke"] = True
        out["stroke_subtype"] = "ischemic"
    elif raw.startswith("435"):
        out["is_tia"] = True
    elif raw.startswith("438") or raw == "V1254":
        out["is_prior_or_sequelae"] = True
    elif raw.startswith(("851", "852", "853")):
        out["is_traumatic_intracranial_hemorrhage"] = True
    return out


def is_hypertension_code(code: str, version: int | None) -> bool:
    return (version == 10 and code.startswith(("I10", "I11", "I12", "I13", "I15", "I16"))) or (
        version == 9 and code.startswith(("401", "402", "403", "404", "405"))
    )


def is_diabetes_code(code: str, version: int | None) -> bool:
    return (version == 10 and code.startswith(("E08", "E09", "E10", "E11", "E13"))) or (
        version == 9 and code.startswith("250")
    )


def is_afib_code(code: str, version: int | None) -> bool:
    return (version == 10 and code.startswith("I48")) or (version == 9 and code.startswith("42731"))


def is_heart_failure_code(code: str, version: int | None) -> bool:
    return (version == 10 and code.startswith("I50")) or (version == 9 and code.startswith("428"))


def is_atherosclerosis_code(code: str, version: int | None) -> bool:
    return (
        version == 10
        and code.startswith(("I21", "I22", "I24", "I25", "I70", "I73"))
    ) or (
        version == 9
        and code.startswith(("410", "411", "412", "413", "414", "440", "4439"))
    )


def is_renal_code(code: str, version: int | None) -> bool:
    return (version == 10 and code.startswith(("N17", "N18", "N19"))) or (
        version == 9 and code.startswith(("584", "585", "586"))
    )


def parse_horizons(value: str | Iterable[int]) -> tuple[int, ...]:
    if isinstance(value, str):
        parts = [part.strip() for part in value.split(",") if part.strip()]
        horizons = tuple(int(part) for part in parts)
    else:
        horizons = tuple(int(v) for v in value)
    if not horizons or any(h <= 0 for h in horizons):
        raise ValueError(f"Invalid horizons: {value}")
    return tuple(sorted(set(horizons)))


def iso_or_none(value: Any) -> str | None:
    if value is None or pd.isna(value):
        return None
    return pd.Timestamp(value).strftime("%Y-%m-%d %H:%M:%S")


def date_or_none(value: Any) -> str | None:
    if value is None or pd.isna(value):
        return None
    return pd.Timestamp(value).strftime("%Y-%m-%d")


def json_default(obj: Any):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (pd.Timestamp,)):
        return iso_or_none(obj)
    raise TypeError(f"Object of type {type(obj)!r} is not JSON serializable")


def compact_dict(values: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in values.items() if v not in (None, "", [], {})}


def compute_horizon_labels(
    index_time: pd.Timestamp,
    event_time: pd.Timestamp | None,
    censor_time: pd.Timestamp | None,
    horizons: Iterable[int],
    *,
    censoring_policy: str = "observed_only",
) -> tuple[dict[str, int], dict[str, int]]:
    labels: dict[str, int] = {}
    masks: dict[str, int] = {}
    for h in horizons:
        key = f"stroke_{int(h)}d"
        horizon_time = index_time + pd.Timedelta(days=int(h))
        has_event = event_time is not None and pd.notna(event_time) and index_time <= event_time <= horizon_time
        labels[key] = int(bool(has_event))
        if has_event or censoring_policy == "assume_negative":
            masks[key] = 1
        else:
            masks[key] = int(censor_time is not None and pd.notna(censor_time) and censor_time >= horizon_time)
    return labels, masks


@dataclass(frozen=True)
class BuildConfig:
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
    include_i64: bool = True
    require_history_discharge_before_index: bool = True
    filter_labs_after_discharge: bool = True


def validate_raw_schema(cfg: BuildConfig) -> dict[str, list[str]]:
    hosp = cfg.mimiciv_hosp_root
    note = cfg.mimiciv_note_root
    schema = {
        "admissions": validate_schema(
            hosp,
            "admissions.csv",
            [
                "subject_id",
                "hadm_id",
                "admittime",
                "dischtime",
                "deathtime",
                "admission_type",
                "admission_location",
                "discharge_location",
                "insurance",
                "language",
                "marital_status",
                "race",
                "hospital_expire_flag",
            ],
        ),
        "patients": validate_schema(
            hosp,
            "patients.csv",
            ["subject_id", "gender", "anchor_age", "anchor_year", "dod"],
        ),
        "diagnoses_icd": validate_schema(
            hosp,
            "diagnoses_icd.csv",
            ["subject_id", "hadm_id", "seq_num", "icd_code", "icd_version"],
        ),
        "d_icd_diagnoses": validate_schema(
            hosp,
            "d_icd_diagnoses.csv",
            ["icd_code", "icd_version", "long_title"],
        ),
    }
    if cfg.include_labs:
        schema["labevents"] = validate_schema(
            hosp,
            "labevents.csv",
            ["subject_id", "hadm_id", "itemid", "charttime", "valuenum", "valueuom"],
        )
    if cfg.include_omr:
        schema["omr"] = validate_schema(
            hosp,
            "omr.csv",
            ["subject_id", "chartdate", "seq_num", "result_name", "result_value"],
        )
    if cfg.include_prescriptions:
        schema["prescriptions"] = validate_schema(
            hosp,
            "prescriptions.csv",
            ["subject_id", "hadm_id", "starttime", "stoptime", "drug", "drug_type", "route"],
        )
    if cfg.include_notes:
        for source in ("discharge", "radiology"):
            schema[source] = validate_schema(
                note,
                f"{source}.csv",
                ["note_id", "subject_id", "hadm_id", "note_type", "note_seq", "charttime", "storetime", "text"],
            )
    return schema


def build_core_visits(cfg: BuildConfig):
    admissions = read_csv_table(
        cfg.mimiciv_hosp_root,
        "admissions.csv",
        usecols=[
            "subject_id",
            "hadm_id",
            "admittime",
            "dischtime",
            "deathtime",
            "admission_type",
            "admission_location",
            "discharge_location",
            "insurance",
            "language",
            "marital_status",
            "race",
            "hospital_expire_flag",
        ],
    ).rename(
        columns={
            "subject_id": "subject_id",
            "hadm_id": "hadm_id",
            "admittime": "admittime",
            "dischtime": "dischtime",
            "deathtime": "deathtime",
        }
    )
    patients = read_csv_table(
        cfg.mimiciv_hosp_root,
        "patients.csv",
        usecols=["subject_id", "gender", "anchor_age", "anchor_year", "dod"],
    )

    admissions["admittime"] = pd.to_datetime(admissions["admittime"], errors="coerce")
    admissions["dischtime"] = pd.to_datetime(admissions["dischtime"], errors="coerce")
    admissions["deathtime"] = pd.to_datetime(admissions["deathtime"], errors="coerce")
    admissions = admissions.dropna(subset=["subject_id", "hadm_id", "admittime"]).copy()
    admissions["subject_id"] = admissions["subject_id"].astype(int)
    admissions["hadm_id"] = admissions["hadm_id"].astype(int)

    patients["subject_id"] = patients["subject_id"].astype(int)
    patients["anchor_age"] = pd.to_numeric(patients["anchor_age"], errors="coerce").fillna(0)
    patients["anchor_year"] = pd.to_numeric(patients["anchor_year"], errors="coerce").fillna(0)
    patients["dod"] = pd.to_datetime(patients["dod"], errors="coerce")

    merged = admissions.merge(patients, on="subject_id", how="left")
    admit_year = merged["admittime"].dt.year.fillna(0).astype(int)
    anchor_year = merged["anchor_year"].fillna(admit_year)
    merged["age"] = (merged["anchor_age"].fillna(0) + (admit_year - anchor_year)).clip(0, 90).astype(int)
    merged["gender"] = merged["gender"].astype(str).str.upper().str.strip()
    merged["race"] = merged["race"].astype(str).str.upper().str.strip()
    merged = merged.sort_values(["subject_id", "admittime", "hadm_id"])

    patient_visits: dict[int, list[dict[str, Any]]] = defaultdict(list)
    censor_by_subject: dict[int, pd.Timestamp] = {}
    dod_by_subject: dict[int, pd.Timestamp | None] = {}

    for row in merged.itertuples(index=False):
        pid = int(row.subject_id)
        visit = {
            "subject_id": pid,
            "hadm_id": int(row.hadm_id),
            "admittime": row.admittime,
            "dischtime": row.dischtime,
            "deathtime": row.deathtime,
            "admission_type": getattr(row, "admission_type"),
            "admission_location": getattr(row, "admission_location"),
            "discharge_location": getattr(row, "discharge_location"),
            "insurance": getattr(row, "insurance"),
            "language": getattr(row, "language"),
            "marital_status": getattr(row, "marital_status"),
            "race": row.race,
            "sex": row.gender,
            "age": int(row.age),
            "hospital_expire_flag": (
                int(row.hospital_expire_flag) if not pd.isna(row.hospital_expire_flag) else None
            ),
        }
        patient_visits[pid].append(visit)
        candidates = [row.admittime, row.dischtime, row.deathtime, row.dod]
        last_time = max([pd.Timestamp(v) for v in candidates if v is not None and pd.notna(v)])
        censor_by_subject[pid] = max(censor_by_subject.get(pid, last_time), last_time)
        dod_by_subject[pid] = row.dod if pd.notna(row.dod) else dod_by_subject.get(pid)

    eligible = sorted(pid for pid, visits in patient_visits.items() if len(visits) > cfg.min_history_visits)
    if cfg.max_patients is not None:
        eligible = eligible[: cfg.max_patients]
    eligible_set = set(eligible)
    patient_visits = {pid: visits for pid, visits in patient_visits.items() if pid in eligible_set}
    censor_by_subject = {pid: value for pid, value in censor_by_subject.items() if pid in eligible_set}
    dod_by_subject = {pid: value for pid, value in dod_by_subject.items() if pid in eligible_set}
    return patient_visits, censor_by_subject, dod_by_subject


def build_diagnosis_indexes(cfg: BuildConfig, eligible_subjects: set[int]):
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
    stroke_events_by_subject: dict[int, list[dict[str, Any]]] = defaultdict(list)
    subtype_counts = Counter()

    for row in diagnoses.itertuples(index=False):
        pid = int(row.subject_id)
        hadm = int(row.hadm_id)
        version = int(row.icd_version)
        code = str(row.icd_code_norm)
        title = title_lookup.get((code, version), code)
        info = classify_stroke_code(code, version, include_i64=cfg.include_i64)
        rec = compact_dict(
            {
                "code": f"{version}:{code}",
                "raw_code": str(row.icd_code),
                "icd_version": version,
                "name": title,
                "seq_num": int(row.seq_num) if not pd.isna(row.seq_num) else None,
                "stroke_subtype": info["stroke_subtype"],
                "is_target_stroke": bool(info["is_target_stroke"]),
                "is_tia": bool(info["is_tia"]),
                "is_prior_or_sequelae": bool(info["is_prior_or_sequelae"]),
                "is_traumatic_intracranial_hemorrhage": bool(info["is_traumatic_intracranial_hemorrhage"]),
            }
        )
        diag_by_hadm[(pid, hadm)].append(rec)
        if info["is_target_stroke"]:
            stroke_events_by_subject[pid].append(
                {"hadm_id": hadm, "subtype": info["stroke_subtype"], "code": rec["code"], "name": title}
            )
            subtype_counts[str(info["stroke_subtype"])] += 1
    return diag_by_hadm, stroke_events_by_subject, subtype_counts


def make_visit_end_frame(patient_visits: dict[int, list[dict[str, Any]]]) -> pd.DataFrame:
    rows = []
    for pid, visits in patient_visits.items():
        for visit in visits:
            rows.append(
                {
                    "subject_id": int(pid),
                    "hadm_id": int(visit["hadm_id"]),
                    "dischtime": pd.to_datetime(visit.get("dischtime"), errors="coerce"),
                }
            )
    return pd.DataFrame(rows, columns=["subject_id", "hadm_id", "dischtime"])


def build_lab_index(
    cfg: BuildConfig,
    eligible_subjects: set[int],
    visit_end_frame: pd.DataFrame | None = None,
) -> tuple[dict[tuple[int, int], list[dict[str, Any]]], dict[str, int]]:
    stats = {
        "candidate_lab_rows": 0,
        "lab_rows_excluded_after_discharge": 0,
        "lab_rows_kept": 0,
        "lab_concepts_aggregated": 0,
    }
    if not cfg.include_labs:
        return {}, stats
    if cfg.filter_labs_after_discharge and visit_end_frame is None:
        raise ValueError("visit_end_frame is required when filter_labs_after_discharge=True")

    itemid_to_name = {
        int(itemid): lab_name
        for lab_name, itemids in DEFAULT_LAB_ITEMS.items()
        for itemid in itemids
    }
    selected_itemids = set(itemid_to_name)
    lab_rows: dict[tuple[int, int, str], list[dict[str, Any]]] = defaultdict(list)

    reader = read_csv_table(
        cfg.mimiciv_hosp_root,
        "labevents.csv",
        usecols=["subject_id", "hadm_id", "itemid", "charttime", "valuenum", "valueuom"],
        chunksize=cfg.chunksize,
    )
    for chunk in reader:
        chunk = chunk[
            chunk["subject_id"].isin(eligible_subjects)
            & chunk["itemid"].isin(selected_itemids)
            & chunk["hadm_id"].notna()
            & chunk["valuenum"].notna()
        ].copy()
        if chunk.empty:
            continue
        chunk["subject_id"] = chunk["subject_id"].astype(int)
        chunk["hadm_id"] = chunk["hadm_id"].astype(int)
        chunk["itemid"] = chunk["itemid"].astype(int)
        chunk["charttime"] = pd.to_datetime(chunk["charttime"], errors="coerce")
        stats["candidate_lab_rows"] += int(len(chunk))

        if cfg.filter_labs_after_discharge:
            before = len(chunk)
            chunk = chunk.merge(visit_end_frame, on=["subject_id", "hadm_id"], how="left")
            available = (
                chunk["charttime"].notna()
                & chunk["dischtime"].notna()
                & (chunk["charttime"] <= chunk["dischtime"])
            )
            stats["lab_rows_excluded_after_discharge"] += int(before - int(available.sum()))
            chunk = chunk[available].copy()
            if chunk.empty:
                continue

        chunk["lab_name"] = chunk["itemid"].map(itemid_to_name)
        stats["lab_rows_kept"] += int(len(chunk))
        for row in chunk.itertuples(index=False):
            lab_rows[(int(row.subject_id), int(row.hadm_id), str(row.lab_name))].append(
                {
                    "value": float(row.valuenum),
                    "unit": str(row.valueuom) if not pd.isna(row.valueuom) else None,
                    "itemid": int(row.itemid),
                    "charttime": row.charttime,
                }
            )

    lab_by_hadm: dict[tuple[int, int], list[dict[str, Any]]] = defaultdict(list)
    for (pid, hadm, name), rows in lab_rows.items():
        values = [r["value"] for r in rows if not math.isnan(r["value"])]
        if not values:
            continue
        charttimes = [r["charttime"] for r in rows if pd.notna(r["charttime"])]
        units = [r["unit"] for r in rows if r.get("unit")]
        itemids = sorted({int(r["itemid"]) for r in rows})
        lab_by_hadm[(pid, hadm)].append(
            compact_dict(
                {
                    "name": name,
                    "value": round(float(np.median(values)), 6),
                    "unit": units[0] if units else None,
                    "itemids": itemids,
                    "aggregation": "median",
                    "n_measurements": len(values),
                    "first_charttime": iso_or_none(min(charttimes)) if charttimes else None,
                    "last_charttime": iso_or_none(max(charttimes)) if charttimes else None,
                }
            )
        )
    for key in list(lab_by_hadm):
        lab_by_hadm[key] = sorted(lab_by_hadm[key], key=lambda rec: rec["name"])
    stats["lab_concepts_aggregated"] = int(sum(len(values) for values in lab_by_hadm.values()))
    return lab_by_hadm, stats


def build_omr_index(cfg: BuildConfig, eligible_subjects: set[int]):
    if not cfg.include_omr:
        return {}
    raw_to_name = {
        raw: concept
        for concept, raw_names in DEFAULT_OMR_NAMES.items()
        for raw in raw_names
    }
    reader = read_csv_table(
        cfg.mimiciv_hosp_root,
        "omr.csv",
        usecols=["subject_id", "chartdate", "seq_num", "result_name", "result_value"],
    )
    df = reader[
        reader["subject_id"].isin(eligible_subjects)
        & reader["result_name"].isin(set(raw_to_name))
    ].copy()
    if df.empty:
        return {}
    df["subject_id"] = df["subject_id"].astype(int)
    df["chartdate"] = pd.to_datetime(df["chartdate"], errors="coerce")
    df = df.dropna(subset=["chartdate"]).sort_values(["subject_id", "chartdate", "seq_num"])

    omr_by_subject: dict[int, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for row in df.itertuples(index=False):
        concept = raw_to_name[str(row.result_name)]
        omr_by_subject[int(row.subject_id)][concept].append(
            {
                "name": concept,
                "source_name": str(row.result_name),
                "value": str(row.result_value).strip(),
                "chartdate": date_or_none(row.chartdate),
            }
        )
    return omr_by_subject


def latest_omr_snapshot(
    subject_omr: dict[str, list[dict[str, Any]]],
    admit_time: pd.Timestamp,
) -> list[dict[str, Any]]:
    if not subject_omr or pd.isna(admit_time):
        return []
    admit_date = pd.Timestamp(admit_time).normalize()
    out = []
    for records in subject_omr.values():
        chosen = None
        for rec in reversed(records):
            chartdate = pd.to_datetime(rec.get("chartdate"), errors="coerce")
            if pd.notna(chartdate) and chartdate <= admit_date:
                chosen = rec
                break
        if chosen is not None:
            out.append(chosen)
    return sorted(out, key=lambda rec: rec.get("name", ""))


def build_prescription_index(cfg: BuildConfig, eligible_subjects: set[int]):
    if not cfg.include_prescriptions:
        return {}
    med_by_hadm: dict[tuple[int, int], list[dict[str, Any]]] = defaultdict(list)
    reader = read_csv_table(
        cfg.mimiciv_hosp_root,
        "prescriptions.csv",
        usecols=["subject_id", "hadm_id", "starttime", "stoptime", "drug_type", "drug", "route"],
        chunksize=cfg.chunksize,
    )
    for chunk in reader:
        chunk = chunk[
            chunk["subject_id"].isin(eligible_subjects)
            & chunk["hadm_id"].notna()
            & chunk["drug"].notna()
        ]
        if chunk.empty:
            continue
        chunk["subject_id"] = chunk["subject_id"].astype(int)
        chunk["hadm_id"] = chunk["hadm_id"].astype(int)
        chunk["starttime"] = pd.to_datetime(chunk["starttime"], errors="coerce")
        chunk["stoptime"] = pd.to_datetime(chunk["stoptime"], errors="coerce")
        for row in chunk.itertuples(index=False):
            med_by_hadm[(int(row.subject_id), int(row.hadm_id))].append(
                compact_dict(
                    {
                        "drug": str(row.drug).strip(),
                        "drug_type": str(row.drug_type).strip() if not pd.isna(row.drug_type) else None,
                        "route": str(row.route).strip() if not pd.isna(row.route) else None,
                        "starttime": iso_or_none(row.starttime),
                        "stoptime": iso_or_none(row.stoptime),
                        "source_table": "prescriptions",
                    }
                )
            )
    return med_by_hadm


def build_note_bank(cfg: BuildConfig, eligible_subjects: set[int]):
    if not cfg.include_notes:
        return {}
    note_bank: dict[tuple[int, int], dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for source in ("discharge", "radiology"):
        reader = read_csv_table(
            cfg.mimiciv_note_root,
            f"{source}.csv",
            usecols=["note_id", "subject_id", "hadm_id", "note_type", "note_seq", "charttime", "storetime", "text"],
            chunksize=max(10_000, cfg.chunksize // 5),
        )
        for chunk in reader:
            chunk = chunk[
                chunk["subject_id"].isin(eligible_subjects)
                & chunk["hadm_id"].notna()
                & chunk["text"].notna()
            ]
            if chunk.empty:
                continue
            chunk["subject_id"] = chunk["subject_id"].astype(int)
            chunk["hadm_id"] = chunk["hadm_id"].astype(int)
            chunk["note_seq"] = pd.to_numeric(chunk["note_seq"], errors="coerce")
            chunk["charttime"] = pd.to_datetime(chunk["charttime"], errors="coerce")
            chunk["storetime"] = pd.to_datetime(chunk["storetime"], errors="coerce")
            chunk["availability_time"] = chunk["storetime"].where(chunk["storetime"].notna(), chunk["charttime"])
            chunk = chunk.dropna(subset=["availability_time"])
            chunk = chunk.sort_values(["subject_id", "hadm_id", "availability_time", "note_seq", "note_id"])
            for row in chunk.itertuples(index=False):
                text = str(row.text).strip()
                if not text:
                    continue
                note_bank[(int(row.subject_id), int(row.hadm_id))][source].append(
                    {
                        "note_id": str(row.note_id),
                        "note_type": str(row.note_type),
                        "note_seq": int(row.note_seq) if not pd.isna(row.note_seq) else None,
                        "charttime": row.charttime,
                        "storetime": row.storetime,
                        "availability_time": row.availability_time,
                        "text": text,
                    }
                )
    return note_bank


def assemble_notes_for_visit(
    note_bank: dict[tuple[int, int], dict[str, list[dict[str, Any]]]],
    pid: int,
    hadm: int,
    index_time: pd.Timestamp,
    *,
    max_chars_per_source: int | None,
) -> tuple[dict[str, str], dict[str, Any], int]:
    source_map = note_bank.get((pid, hadm), {})
    notes_out: dict[str, str] = {}
    meta: dict[str, Any] = {}
    excluded_after_index = 0
    for source, rows in source_map.items():
        included = []
        excluded = 0
        last_available = None
        for rec in sorted(rows, key=lambda r: (r["availability_time"], r.get("note_seq") or 0, r["note_id"])):
            if pd.notna(rec["availability_time"]) and rec["availability_time"] < index_time:
                included.append(rec)
                last_available = rec["availability_time"]
            else:
                excluded += 1
        if included:
            text = "\n\n".join(rec["text"] for rec in included)
            if max_chars_per_source is not None and len(text) > max_chars_per_source:
                text = text[:max_chars_per_source].rstrip() + "..."
            notes_out[source] = text
        meta[source] = {
            "included_notes": len(included),
            "excluded_notes_after_index": excluded,
            "last_available_time": iso_or_none(last_available),
        }
        excluded_after_index += excluded
    return notes_out, meta, excluded_after_index


def build_visit_object(
    visit: dict[str, Any],
    index_time: pd.Timestamp,
    diag_by_hadm: dict[tuple[int, int], list[dict[str, Any]]],
    lab_by_hadm: dict[tuple[int, int], list[dict[str, Any]]],
    med_by_hadm: dict[tuple[int, int], list[dict[str, Any]]],
    omr_by_subject: dict[int, dict[str, list[dict[str, Any]]]],
    note_bank: dict[tuple[int, int], dict[str, list[dict[str, Any]]]],
    cfg: BuildConfig,
) -> tuple[dict[str, Any], dict[str, int]]:
    pid = int(visit["subject_id"])
    hadm = int(visit["hadm_id"])
    notes, note_meta, excluded_notes = assemble_notes_for_visit(
        note_bank,
        pid,
        hadm,
        index_time,
        max_chars_per_source=cfg.max_note_chars_per_source,
    )
    labs = lab_by_hadm.get((pid, hadm), [])
    lab_future_violations = 0
    for lab in labs:
        last_charttime = pd.to_datetime(lab.get("last_charttime"), errors="coerce")
        if pd.notna(last_charttime) and last_charttime >= index_time:
            lab_future_violations += 1
    obj = {
        "visit_id": hadm,
        "admit_time": iso_or_none(visit["admittime"]),
        "discharge_time": iso_or_none(visit["dischtime"]),
        "visit_context": compact_dict(
            {
                "admission_type": visit.get("admission_type"),
                "admission_location": visit.get("admission_location"),
                "discharge_location": visit.get("discharge_location"),
                "insurance": visit.get("insurance"),
                "language": visit.get("language"),
                "marital_status": visit.get("marital_status"),
                "hospital_expire_flag": visit.get("hospital_expire_flag"),
            }
        ),
        "demographics": compact_dict(
            {
                "age": visit.get("age"),
                "sex": visit.get("sex"),
                "race": visit.get("race"),
            }
        ),
        "diagnoses_icd": diag_by_hadm.get((pid, hadm), []),
        "labs": labs,
        "medications": med_by_hadm.get((pid, hadm), []),
        "omr": latest_omr_snapshot(omr_by_subject.get(pid, {}), visit["admittime"]),
        "notes": notes,
        "note_meta": note_meta,
    }
    return obj, {
        "excluded_notes_after_index": excluded_notes,
        "lab_future_violations": lab_future_violations,
    }


def event_records_for_patient(
    visits: list[dict[str, Any]],
    stroke_events_by_subject: dict[int, list[dict[str, Any]]],
) -> list[dict[str, Any]]:
    pid = int(visits[0]["subject_id"]) if visits else -1
    admit_lookup = {int(v["hadm_id"]): v["admittime"] for v in visits}
    by_hadm: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for rec in stroke_events_by_subject.get(pid, []):
        by_hadm[int(rec["hadm_id"])].append(rec)
    events = []
    for hadm, rows in by_hadm.items():
        if hadm not in admit_lookup:
            continue
        subtypes = sorted({str(r["subtype"]) for r in rows if r.get("subtype")})
        events.append(
            {
                "hadm_id": int(hadm),
                "event_time": admit_lookup[hadm],
                "subtypes": subtypes,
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


def diagnosis_feature_flags(history_visits: list[dict[str, Any]]) -> dict[str, bool]:
    flags = {
        "prior_stroke_or_tia": False,
        "prior_intracranial_hemorrhage": False,
        "prior_sah_subdural": False,
        "traumatic_hemorrhage": False,
        "hypertension": False,
        "diabetes": False,
        "afib_or_heart_failure": False,
        "atherosclerotic_burden": False,
        "renal_burden": False,
    }
    for visit in history_visits:
        for dx in visit.get("diagnoses_icd", []):
            version = normalize_icd_version(dx.get("icd_version"))
            code = normalize_icd_code(dx.get("raw_code") or dx.get("code", "").split(":")[-1])
            info = classify_stroke_code(code, version)
            if info["is_target_stroke"] or info["is_tia"] or info["is_prior_or_sequelae"]:
                flags["prior_stroke_or_tia"] = True
            if info["stroke_subtype"] == "hemorrhagic":
                flags["prior_intracranial_hemorrhage"] = True
            if version == 10 and code.startswith(("I60", "I62")):
                flags["prior_sah_subdural"] = True
            if version == 9 and code.startswith(("430", "432")):
                flags["prior_sah_subdural"] = True
            if info["is_traumatic_intracranial_hemorrhage"]:
                flags["traumatic_hemorrhage"] = True
            flags["hypertension"] = flags["hypertension"] or is_hypertension_code(code, version)
            flags["diabetes"] = flags["diabetes"] or is_diabetes_code(code, version)
            flags["afib_or_heart_failure"] = (
                flags["afib_or_heart_failure"] or is_afib_code(code, version) or is_heart_failure_code(code, version)
            )
            flags["atherosclerotic_burden"] = flags["atherosclerotic_burden"] or is_atherosclerosis_code(code, version)
            flags["renal_burden"] = flags["renal_burden"] or is_renal_code(code, version)
    return flags


def text_feature_flags(history_visits: list[dict[str, Any]]) -> dict[str, bool]:
    all_text = "\n".join(
        text
        for visit in history_visits
        for text in (visit.get("notes", {}) or {}).values()
        if text
    )
    return {
        "note_mentions_stroke_but_no_target": bool(STROKE_MENTION_RE.search(all_text)),
        "stroke_ruleout_language": bool(RULEOUT_STROKE_RE.search(all_text)),
        "focal_neuro_symptom_without_target": bool(FOCAL_NEURO_RE.search(all_text)),
    }


def hard_negative_tags(history_visits: list[dict[str, Any]], labels: dict[str, int]) -> dict[str, bool]:
    dx_flags = diagnosis_feature_flags(history_visits)
    text_flags = text_feature_flags(history_visits)
    vascular_components = [
        dx_flags["hypertension"],
        dx_flags["diabetes"],
        dx_flags["afib_or_heart_failure"],
        dx_flags["atherosclerotic_burden"],
        dx_flags["renal_burden"],
    ]
    tags = {
        "prior_stroke_or_tia": dx_flags["prior_stroke_or_tia"],
        "prior_intracranial_hemorrhage": dx_flags["prior_intracranial_hemorrhage"],
        "prior_sah_subdural": dx_flags["prior_sah_subdural"],
        "traumatic_hemorrhage": dx_flags["traumatic_hemorrhage"],
        "stroke_ruleout_language": text_flags["stroke_ruleout_language"],
        "focal_neuro_symptom_without_target": text_flags["focal_neuro_symptom_without_target"],
        "note_mentions_stroke_but_no_target": text_flags["note_mentions_stroke_but_no_target"],
        "high_vascular_burden": sum(bool(v) for v in vascular_components) >= 2,
        "severe_renal_burden": dx_flags["renal_burden"],
    }
    any_observed_positive = any(int(v) == 1 for v in labels.values())
    tags["hard_negative_candidate"] = any(tags.values()) and not any_observed_positive
    return tags


def history_visit_unavailability_reason(
    visit: dict[str, Any],
    index_time: pd.Timestamp,
    cfg: BuildConfig,
) -> str | None:
    admit_time = pd.to_datetime(visit.get("admittime"), errors="coerce")
    if pd.isna(admit_time) or admit_time >= index_time:
        return "admit_at_or_after_index"

    if cfg.require_history_discharge_before_index:
        discharge_time = pd.to_datetime(visit.get("dischtime"), errors="coerce")
        if pd.isna(discharge_time):
            return "missing_discharge_time"
        if discharge_time >= index_time:
            return "discharge_at_or_after_index"
    return None


def available_history_visits(
    visits: list[dict[str, Any]],
    index_time: pd.Timestamp,
    cfg: BuildConfig,
) -> tuple[list[dict[str, Any]], Counter]:
    available = []
    excluded_reasons: Counter = Counter()
    for visit in visits:
        reason = history_visit_unavailability_reason(visit, index_time, cfg)
        if reason is None:
            available.append(visit)
        else:
            excluded_reasons[reason] += 1
    return available, excluded_reasons


def make_patient_splits(subject_ids: list[int], cfg: BuildConfig) -> dict[str, set[int]]:
    rng = np.random.RandomState(cfg.seed)
    pids = np.array(sorted(subject_ids), dtype=int)
    rng.shuffle(pids)
    n_train = int(len(pids) * cfg.train_ratio)
    n_val = int(len(pids) * cfg.val_ratio)
    return {
        "train": set(int(v) for v in pids[:n_train]),
        "val": set(int(v) for v in pids[n_train : n_train + n_val]),
        "test": set(int(v) for v in pids[n_train + n_val :]),
    }


def split_name_for_pid(pid: int, splits: dict[str, set[int]]) -> str:
    for name, values in splits.items():
        if pid in values:
            return name
    raise KeyError(f"subject_id {pid} not present in split map")


def update_label_stats(
    label_stats: dict[str, Any],
    split_name: str,
    labels: dict[str, int],
    masks: dict[str, int],
    hard_tags: dict[str, bool],
):
    label_stats["samples_total"] += 1
    label_stats["splits"][split_name]["samples"] += 1
    for key, value in labels.items():
        label_stats["horizons"][key]["total"] += 1
        label_stats["splits"][split_name]["horizons"][key]["total"] += 1
        if masks.get(key, 0):
            label_stats["horizons"][key]["observed"] += 1
            label_stats["horizons"][key]["positive"] += int(value)
            label_stats["splits"][split_name]["horizons"][key]["observed"] += 1
            label_stats["splits"][split_name]["horizons"][key]["positive"] += int(value)
    for tag, value in hard_tags.items():
        if value:
            label_stats["hard_negative_tags"][tag] += 1


def init_label_stats(horizons: Iterable[int]) -> dict[str, Any]:
    keys = [f"stroke_{int(h)}d" for h in horizons]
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


def finalize_label_stats(label_stats: dict[str, Any]) -> dict[str, Any]:
    out = json.loads(json.dumps(label_stats, default=lambda x: dict(x) if isinstance(x, Counter) else x))
    for bucket in [out["horizons"]] + [out["splits"][s]["horizons"] for s in out["splits"]]:
        for stats in bucket.values():
            observed = stats["observed"]
            stats["prevalence_observed"] = float(stats["positive"] / observed) if observed else 0.0
            stats["observed_fraction"] = float(observed / stats["total"]) if stats["total"] else 0.0
    return out


def percentile(values: list[int | float], q: float):
    if not values:
        return None
    return float(np.percentile(np.asarray(values, dtype=float), q))


def build_stroke_v2_dataset(cfg: BuildConfig) -> dict[str, Any]:
    if cfg.censoring_policy not in {"observed_only", "assume_negative"}:
        raise ValueError("censoring_policy must be one of: observed_only, assume_negative")
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    schema = validate_raw_schema(cfg)

    patient_visits, censor_by_subject, dod_by_subject = build_core_visits(cfg)
    eligible_subjects = set(patient_visits)
    diag_by_hadm, stroke_events_by_subject, subtype_counts = build_diagnosis_indexes(cfg, eligible_subjects)
    visit_end_frame = make_visit_end_frame(patient_visits)
    lab_by_hadm, lab_filter_stats = build_lab_index(cfg, eligible_subjects, visit_end_frame)
    omr_by_subject = build_omr_index(cfg, eligible_subjects)
    med_by_hadm = build_prescription_index(cfg, eligible_subjects)
    note_bank = build_note_bank(cfg, eligible_subjects)
    splits = make_patient_splits(sorted(eligible_subjects), cfg)

    split_sample_ids = {"train": [], "val": [], "test": []}
    split_patient_ids = {key: sorted(values) for key, values in splits.items()}
    label_stats = init_label_stats(cfg.horizons)
    audit = {
        "schema_version": SCHEMA_VERSION,
        "sources": {
            "mimiciv_hosp_root": str(cfg.mimiciv_hosp_root),
            "mimiciv_note_root": str(cfg.mimiciv_note_root),
        },
        "raw_schema_columns": schema,
        "config": {
            "horizons": list(cfg.horizons),
            "min_history_visits": cfg.min_history_visits,
            "max_history_visits": cfg.max_history_visits,
            "max_patients": cfg.max_patients,
            "max_samples": cfg.max_samples,
            "max_note_chars_per_source": cfg.max_note_chars_per_source,
            "censoring_policy": cfg.censoring_policy,
            "include_i64": cfg.include_i64,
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
        "stroke_event_subtype_code_counts": dict(subtype_counts),
    }

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "task": {
            "name": "stroke_multihorizon_history_to_index",
            "target": "any_stroke",
            "horizons_days": list(cfg.horizons),
            "sample_unit": "index_admission",
            "input_rule": "all input visits must have admittime and dischtime strictly before index_time",
            "diagnosis_rule": "history ICD diagnoses are included only from completed admissions with dischtime before index_time",
            "lab_rule": "lab events are aggregated only when charttime is on or before the source admission dischtime; history lab aggregates must remain before index_time",
            "omr_rule": "OMR snapshots use the latest chartdate on or before each history visit admittime",
            "note_rule": "notes are included only when storetime if present else charttime is strictly before index_time",
            "label_rule": "stroke event is first target ICD-coded admission with admittime in [index_time, index_time + horizon]",
            "censoring_policy": cfg.censoring_policy,
        },
        "icd_target_rules": {
            "icd10": {
                "hemorrhagic": ["I60", "I61", "I62"],
                "ischemic": ["I63"],
                "unspecified": ["I64"] if cfg.include_i64 else [],
                "excluded_from_target": ["G45 TIA", "I69 sequelae", "Z86.73 personal history"],
            },
            "icd9": {
                "hemorrhagic": ["430", "431", "432"],
                "ischemic": ["433.x1", "434.x1", "436"],
                "excluded_from_target": ["435 TIA", "438 late effects", "V12.54 history"],
            },
        },
    }

    hard_tags_path = cfg.output_dir / "hard_negative_tags.csv"
    samples_path = cfg.output_dir / "patients_multihorizon.jsonl"
    hard_fieldnames = ["sample_id", "patient_id", "index_visit_id", "split"] + [
        "prior_stroke_or_tia",
        "prior_intracranial_hemorrhage",
        "prior_sah_subdural",
        "traumatic_hemorrhage",
        "stroke_ruleout_language",
        "focal_neuro_symptom_without_target",
        "note_mentions_stroke_but_no_target",
        "high_vascular_burden",
        "severe_renal_burden",
        "hard_negative_candidate",
    ]

    with samples_path.open("w") as samples_f, hard_tags_path.open("w", newline="") as hard_f:
        hard_writer = csv.DictWriter(hard_f, fieldnames=hard_fieldnames)
        hard_writer.writeheader()
        stop = False
        for pid in sorted(patient_visits):
            visits = sorted(patient_visits[pid], key=lambda v: (v["admittime"], v["hadm_id"]))
            events = event_records_for_patient(visits, stroke_events_by_subject)
            split_name = split_name_for_pid(pid, splits)
            censor_time = censor_by_subject.get(pid)
            for index_pos in range(cfg.min_history_visits, len(visits)):
                index_visit = visits[index_pos]
                index_time = pd.Timestamp(index_visit["admittime"])
                audit["candidate_samples_considered"] += 1
                available_history, excluded_reasons = available_history_visits(
                    visits[:index_pos], index_time, cfg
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
                        cfg,
                    )
                    sample_leakage["excluded_notes_after_index"] += leak_counts["excluded_notes_after_index"]
                    sample_leakage["lab_future_violations"] += leak_counts["lab_future_violations"]
                    input_visits.append(visit_obj)

                first_event = first_event_on_or_after(events, index_time)
                event_time = first_event["event_time"] if first_event is not None else None
                labels, masks = compute_horizon_labels(
                    index_time,
                    event_time,
                    censor_time,
                    cfg.horizons,
                    censoring_policy=cfg.censoring_policy,
                )
                tags = hard_negative_tags(input_visits, labels)
                sample_id = f"{pid}_{int(index_visit['hadm_id'])}"

                record = {
                    "schema_version": SCHEMA_VERSION,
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
                        "first_event_time": iso_or_none(event_time),
                        "first_event_visit_id": int(first_event["hadm_id"]) if first_event else None,
                        "first_event_subtypes": first_event.get("subtypes", []) if first_event else [],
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
        f.write(render_cohort_manifest(manifest, audit, final_stats))
    return {"audit": audit, "label_stats": final_stats, "manifest": manifest}


def render_cohort_manifest(manifest: dict[str, Any], audit: dict[str, Any], label_stats: dict[str, Any]) -> str:
    lines = [
        "# Stroke Prediction Standard v2.1 Cohort",
        "",
        "## Task",
        "",
        f"- Target: `{manifest['task']['target']}`",
        f"- Horizons: `{manifest['task']['horizons_days']}` days",
        f"- Sample unit: `{manifest['task']['sample_unit']}`",
        f"- Input rule: {manifest['task']['input_rule']}",
        f"- Note rule: {manifest['task']['note_rule']}",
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
        ]
    )
    return "\n".join(lines)

