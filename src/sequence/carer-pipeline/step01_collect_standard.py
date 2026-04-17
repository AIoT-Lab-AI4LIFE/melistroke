"""
Step 01 (Standard) — Collect a canonical raw stroke benchmark from MIMIC-IV.

This collector keeps the data close to the source domains:
  - admissions/patients
  - diagnoses_icd
  - procedures_icd
  - labevents
  - prescriptions
  - omr
  - discharge / radiology notes

It intentionally does NOT compute:
  - z-scores
  - high/normal/low flags
  - verbalized text
  - grouped risk-factor indicators

Output schema:
  one JSON object per patient sample with:
    patient_id
    task
    input_visits
    label_visit
    labels
"""

from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from tqdm import tqdm


def read_csv(raw_dir: str | Path, filename: str, usecols=None) -> pd.DataFrame:
    path = Path(raw_dir) / filename
    if path.exists():
        return pd.read_csv(path, low_memory=False, usecols=usecols)
    gz = Path(str(path) + ".gz")
    if gz.exists():
        return pd.read_csv(gz, compression="gzip", low_memory=False, usecols=usecols)
    raise FileNotFoundError(f"Cannot find {filename} (or .gz) in {raw_dir}")


def iso_or_none(value) -> str | None:
    if pd.isna(value):
        return None
    ts = pd.Timestamp(value)
    return ts.strftime("%Y-%m-%d %H:%M:%S")


def date_or_none(value) -> str | None:
    if pd.isna(value):
        return None
    ts = pd.Timestamp(value)
    return ts.strftime("%Y-%m-%d")


def json_default(obj):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (pd.Timestamp,)):
        return iso_or_none(obj)
    raise TypeError(f"Object of type {type(obj)!r} is not JSON serializable")


def compact_dict(d: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in d.items() if v not in (None, "", [], {})}


def normalize_icd(code: str) -> str:
    return str(code).strip().upper().replace(" ", "")


def split_versioned_code(code: str):
    code = normalize_icd(code)
    if ":" in code:
        prefix, raw = code.split(":", 1)
        if prefix in {"9", "10"}:
            return int(prefix), raw
    return None, code


def is_hemo_icd10(code: str) -> bool:
    return code.startswith(("I60", "I61", "I62"))


def is_isch_icd10(code: str) -> bool:
    return code.startswith("I63")


def is_i64(code: str) -> bool:
    return code.startswith("I64")


def is_hemo_icd9(code: str) -> bool:
    c = code.replace(".", "")
    return c.startswith(("430", "431", "432"))


def is_isch_icd9(code: str) -> bool:
    c = code.replace(".", "")
    if c.startswith(("433", "434")):
        return c.endswith("1")
    return c.startswith("436")


def infer_stroke_label_from_codes(codes: list[str]) -> int | None:
    has_hemo = False
    has_isch = False
    has_i64 = False
    for code in codes:
        ver, raw = split_versioned_code(code)
        if ver == 10:
            if is_i64(raw):
                has_i64 = True
            elif is_hemo_icd10(raw):
                has_hemo = True
            elif is_isch_icd10(raw):
                has_isch = True
        elif ver == 9:
            if is_hemo_icd9(raw):
                has_hemo = True
            elif is_isch_icd9(raw):
                has_isch = True
        else:
            if raw.startswith("I"):
                if is_i64(raw):
                    has_i64 = True
                elif is_hemo_icd10(raw):
                    has_hemo = True
                elif is_isch_icd10(raw):
                    has_isch = True
            else:
                if is_hemo_icd9(raw):
                    has_hemo = True
                elif is_isch_icd9(raw):
                    has_isch = True

    if has_hemo or has_isch:
        return 1
    if has_i64:
        return None
    return 0


def maybe_limit_text(text: str, max_chars: int | None) -> str:
    if max_chars is None:
        return text
    return text[:max_chars]


def build_note_index(note_root: Path, note_specs: list[dict], max_chars_per_type: int | None):
    note_idx: dict[tuple[int, int], dict[str, str]] = defaultdict(dict)
    note_counts: dict[tuple[int, int], dict[str, int]] = defaultdict(dict)

    for spec in note_specs:
        key = str(spec["name"])
        filename = str(spec["filename"])
        usecols = ["subject_id", "hadm_id", "note_seq", "charttime", "text"]
        df = read_csv(note_root, filename, usecols=usecols).rename(columns={
            "subject_id": "SUBJECT_ID",
            "hadm_id": "HADM_ID",
            "note_seq": "NOTE_SEQ",
            "charttime": "CHARTTIME",
            "text": "TEXT",
        })
        if df.empty:
            continue

        df = df.dropna(subset=["HADM_ID", "TEXT"]).copy()
        df["SUBJECT_ID"] = df["SUBJECT_ID"].astype(int)
        df["HADM_ID"] = df["HADM_ID"].astype(int)
        df["CHARTTIME"] = pd.to_datetime(df["CHARTTIME"], errors="coerce")
        df["NOTE_SEQ"] = pd.to_numeric(df["NOTE_SEQ"], errors="coerce")
        df["TEXT"] = df["TEXT"].astype(str).str.strip()
        df = df.sort_values(["SUBJECT_ID", "HADM_ID", "CHARTTIME", "NOTE_SEQ"])

        for (pid, hadm), grp in df.groupby(["SUBJECT_ID", "HADM_ID"], sort=False):
            texts = [t for t in grp["TEXT"].tolist() if t]
            if not texts:
                continue
            joined = "\n\n".join(texts)
            note_idx[(int(pid), int(hadm))][key] = maybe_limit_text(joined, max_chars_per_type)
            note_counts[(int(pid), int(hadm))][key] = len(texts)

    return note_idx, note_counts


def build_omr_index(hosp_root: Path, omr_cfg: list[dict]):
    if not omr_cfg:
        return {}

    concept_specs = {str(item["name"]): item for item in omr_cfg}
    raw_name_to_concept = {}
    selected_raw_names = set()
    for concept, spec in concept_specs.items():
        for raw_name in spec.get("result_names", []):
            raw_name_to_concept[str(raw_name)] = concept
            selected_raw_names.add(str(raw_name))

    df = read_csv(hosp_root, "omr.csv", usecols=["subject_id", "chartdate", "result_name", "result_value"]).rename(columns={
        "subject_id": "SUBJECT_ID",
        "chartdate": "CHARTDATE",
        "result_name": "RESULT_NAME",
        "result_value": "RESULT_VALUE",
    })
    df = df[df["RESULT_NAME"].isin(selected_raw_names)].copy()
    if df.empty:
        return {}

    df["SUBJECT_ID"] = df["SUBJECT_ID"].astype(int)
    df["CHARTDATE"] = pd.to_datetime(df["CHARTDATE"], errors="coerce")
    df = df.dropna(subset=["CHARTDATE"]).copy()
    df["RESULT_NAME"] = df["RESULT_NAME"].astype(str)
    df["RESULT_VALUE"] = df["RESULT_VALUE"].astype(str).str.strip()
    df["CONCEPT"] = df["RESULT_NAME"].map(raw_name_to_concept)
    df = df.sort_values(["SUBJECT_ID", "CONCEPT", "CHARTDATE"])

    omr_idx: dict[int, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for row in df.itertuples(index=False):
        rec = compact_dict({
            "name": row.CONCEPT,
            "source_name": row.RESULT_NAME,
            "value": row.RESULT_VALUE,
            "chartdate": date_or_none(row.CHARTDATE),
        })
        omr_idx[int(row.SUBJECT_ID)][str(row.CONCEPT)].append(rec)

    return omr_idx


def latest_omr_snapshot(subject_omr: dict[str, list[dict[str, Any]]], admit_time: pd.Timestamp | None):
    if not subject_omr or pd.isna(admit_time):
        return []

    admit_date = pd.Timestamp(admit_time).normalize()
    out = []
    for concept, records in subject_omr.items():
        chosen = None
        for rec in reversed(records):
            chartdate = pd.to_datetime(rec.get("chartdate"), errors="coerce")
            if pd.notna(chartdate) and chartdate <= admit_date:
                chosen = rec
                break
        if chosen is not None:
            out.append(chosen)
    return sorted(out, key=lambda x: x.get("name", ""))


def main():
    ap = argparse.ArgumentParser(description="Collect a standardized raw stroke benchmark from MIMIC-IV.")
    ap.add_argument("--config", default="data/stroke_prediction_standard/config_collect.yaml")
    ap.add_argument("--output-dir", default=None, help="Override paths.output from config.")
    ap.add_argument("--max-patients", type=int, default=None, help="Optional smoke-test limit after eligibility filtering.")
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    paths_cfg = cfg["paths"]
    hosp_root = Path(paths_cfg["mimiciv_hosp_root"])
    note_root = Path(paths_cfg["mimiciv_note_root"])
    out_dir = Path(args.output_dir or paths_cfg["output"])
    out_dir.mkdir(parents=True, exist_ok=True)

    collect_cfg = cfg["collect"]
    min_visits = int(collect_cfg.get("min_visits", 2))
    max_patients = args.max_patients if args.max_patients is not None else collect_cfg.get("max_patients")
    max_note_chars = collect_cfg.get("max_note_chars_per_type")
    split_cfg = collect_cfg["split"]

    task_cfg = cfg["task"]
    task_block = {
        "name": str(task_cfg["name"]),
        "label_name": str(task_cfg["label_name"]),
        "min_visits_required": min_visits,
    }

    print("Reading core MIMIC-IV tables...")
    admissions = read_csv(
        hosp_root,
        "admissions.csv",
        usecols=[
            "subject_id",
            "hadm_id",
            "admittime",
            "dischtime",
            "admission_type",
            "admission_location",
            "discharge_location",
            "insurance",
            "language",
            "marital_status",
            "race",
            "hospital_expire_flag",
        ],
    ).rename(columns={
        "subject_id": "SUBJECT_ID",
        "hadm_id": "HADM_ID",
        "admittime": "ADMITTIME",
        "dischtime": "DISCHTIME",
        "admission_type": "ADMISSION_TYPE",
        "admission_location": "ADMISSION_LOCATION",
        "discharge_location": "DISCHARGE_LOCATION",
        "insurance": "INSURANCE",
        "language": "LANGUAGE",
        "marital_status": "MARITAL_STATUS",
        "race": "RACE",
        "hospital_expire_flag": "HOSPITAL_EXPIRE_FLAG",
    })
    patients = read_csv(
        hosp_root,
        "patients.csv",
        usecols=["subject_id", "gender", "anchor_age", "anchor_year"],
    ).rename(columns={
        "subject_id": "SUBJECT_ID",
        "gender": "GENDER",
        "anchor_age": "ANCHOR_AGE",
        "anchor_year": "ANCHOR_YEAR",
    })
    diagnoses = read_csv(
        hosp_root,
        "diagnoses_icd.csv",
        usecols=["subject_id", "hadm_id", "seq_num", "icd_code", "icd_version"],
    ).rename(columns={
        "subject_id": "SUBJECT_ID",
        "hadm_id": "HADM_ID",
        "seq_num": "SEQ_NUM",
        "icd_code": "ICD_CODE",
        "icd_version": "ICD_VERSION",
    })
    d_icd_diag = read_csv(
        hosp_root,
        "d_icd_diagnoses.csv",
        usecols=["icd_code", "icd_version", "long_title"],
    ).rename(columns={
        "icd_code": "ICD_CODE",
        "icd_version": "ICD_VERSION",
        "long_title": "LONG_TITLE",
    })
    procedures = read_csv(
        hosp_root,
        "procedures_icd.csv",
        usecols=["subject_id", "hadm_id", "seq_num", "chartdate", "icd_code", "icd_version"],
    ).rename(columns={
        "subject_id": "SUBJECT_ID",
        "hadm_id": "HADM_ID",
        "seq_num": "SEQ_NUM",
        "chartdate": "CHARTDATE",
        "icd_code": "ICD_CODE",
        "icd_version": "ICD_VERSION",
    })
    d_icd_proc = read_csv(
        hosp_root,
        "d_icd_procedures.csv",
        usecols=["icd_code", "icd_version", "long_title"],
    ).rename(columns={
        "icd_code": "ICD_CODE",
        "icd_version": "ICD_VERSION",
        "long_title": "LONG_TITLE",
    })

    admissions["ADMITTIME"] = pd.to_datetime(admissions["ADMITTIME"], errors="coerce")
    admissions["DISCHTIME"] = pd.to_datetime(admissions["DISCHTIME"], errors="coerce")
    admissions = admissions.dropna(subset=["SUBJECT_ID", "HADM_ID", "ADMITTIME"]).copy()
    admissions["SUBJECT_ID"] = admissions["SUBJECT_ID"].astype(int)
    admissions["HADM_ID"] = admissions["HADM_ID"].astype(int)
    patients["SUBJECT_ID"] = patients["SUBJECT_ID"].astype(int)
    patients["ANCHOR_AGE"] = pd.to_numeric(patients["ANCHOR_AGE"], errors="coerce").fillna(0)
    patients["ANCHOR_YEAR"] = pd.to_numeric(patients["ANCHOR_YEAR"], errors="coerce").fillna(0)

    merged = admissions.merge(patients, on="SUBJECT_ID", how="left")
    admit_year = merged["ADMITTIME"].dt.year.fillna(0).astype(int)
    anchor_age = merged["ANCHOR_AGE"].fillna(0)
    anchor_year = merged["ANCHOR_YEAR"].fillna(admit_year)
    merged["AGE"] = (anchor_age + (admit_year - anchor_year)).clip(0, 90).astype(int)
    merged["RACE_CLEAN"] = merged["RACE"].astype(str).str.strip().str.upper()
    merged["GENDER_CLEAN"] = merged["GENDER"].astype(str).str.strip().str.upper()
    merged = merged.sort_values(["SUBJECT_ID", "ADMITTIME", "HADM_ID"])

    patient_visits = defaultdict(list)
    for row in merged.itertuples(index=False):
        patient_visits[int(row.SUBJECT_ID)].append({
            "hadm_id": int(row.HADM_ID),
            "admit_time": row.ADMITTIME,
            "discharge_time": row.DISCHTIME,
            "admission_type": row.ADMISSION_TYPE,
            "admission_location": row.ADMISSION_LOCATION,
            "discharge_location": row.DISCHARGE_LOCATION,
            "insurance": row.INSURANCE,
            "language": row.LANGUAGE,
            "marital_status": row.MARITAL_STATUS,
            "hospital_expire_flag": int(row.HOSPITAL_EXPIRE_FLAG) if not pd.isna(row.HOSPITAL_EXPIRE_FLAG) else None,
            "age": int(row.AGE),
            "sex": row.GENDER_CLEAN,
            "race": row.RACE_CLEAN,
        })

    eligible = [pid for pid, visits in patient_visits.items() if len(visits) >= min_visits]
    eligible = sorted(eligible)
    if max_patients is not None:
        eligible = eligible[: int(max_patients)]
    eligible_set = set(eligible)
    print(f"Eligible patients with >= {min_visits} visits: {len(eligible_set)}")

    print("Building diagnosis / procedure lookups...")
    diag_lookup = {
        f"{int(r.ICD_VERSION)}:{str(r.ICD_CODE).strip()}": str(r.LONG_TITLE)
        for r in d_icd_diag.itertuples(index=False)
    }
    proc_lookup = {
        f"{int(r.ICD_VERSION)}:{str(r.ICD_CODE).strip()}": str(r.LONG_TITLE)
        for r in d_icd_proc.itertuples(index=False)
    }

    diagnoses = diagnoses[diagnoses["SUBJECT_ID"].isin(eligible_set)].dropna(subset=["HADM_ID", "ICD_CODE"]).copy()
    diagnoses["SUBJECT_ID"] = diagnoses["SUBJECT_ID"].astype(int)
    diagnoses["HADM_ID"] = diagnoses["HADM_ID"].astype(int)
    diagnoses["SEQ_NUM"] = pd.to_numeric(diagnoses["SEQ_NUM"], errors="coerce")
    diagnoses["CODE_KEY"] = (
        diagnoses["ICD_VERSION"].fillna(0).astype(int).astype(str)
        + ":"
        + diagnoses["ICD_CODE"].astype(str).str.strip()
    )
    diagnoses = diagnoses.sort_values(["SUBJECT_ID", "HADM_ID", "SEQ_NUM", "CODE_KEY"])
    diag_idx = defaultdict(list)
    for row in diagnoses.itertuples(index=False):
        diag_idx[(int(row.SUBJECT_ID), int(row.HADM_ID))].append(compact_dict({
            "code": row.CODE_KEY,
            "name": diag_lookup.get(row.CODE_KEY, row.CODE_KEY),
            "seq_num": int(row.SEQ_NUM) if not pd.isna(row.SEQ_NUM) else None,
        }))

    procedures = procedures[procedures["SUBJECT_ID"].isin(eligible_set)].dropna(subset=["HADM_ID", "ICD_CODE"]).copy()
    procedures["SUBJECT_ID"] = procedures["SUBJECT_ID"].astype(int)
    procedures["HADM_ID"] = procedures["HADM_ID"].astype(int)
    procedures["SEQ_NUM"] = pd.to_numeric(procedures["SEQ_NUM"], errors="coerce")
    procedures["CHARTDATE"] = pd.to_datetime(procedures["CHARTDATE"], errors="coerce")
    procedures["CODE_KEY"] = (
        procedures["ICD_VERSION"].fillna(0).astype(int).astype(str)
        + ":"
        + procedures["ICD_CODE"].astype(str).str.strip()
    )
    procedures = procedures.sort_values(["SUBJECT_ID", "HADM_ID", "SEQ_NUM", "CHARTDATE", "CODE_KEY"])
    proc_idx = defaultdict(list)
    for row in procedures.itertuples(index=False):
        proc_idx[(int(row.SUBJECT_ID), int(row.HADM_ID))].append(compact_dict({
            "code": row.CODE_KEY,
            "name": proc_lookup.get(row.CODE_KEY, row.CODE_KEY),
            "seq_num": int(row.SEQ_NUM) if not pd.isna(row.SEQ_NUM) else None,
            "chartdate": date_or_none(row.CHARTDATE),
        }))

    print("Building selected lab bank...")
    lab_specs = collect_cfg.get("lab_items", [])
    itemid_to_spec = {}
    for spec in lab_specs:
        for itemid in spec["itemids"]:
            itemid_to_spec[int(itemid)] = spec
    selected_itemids = list(itemid_to_spec.keys())
    labs_raw = read_csv(
        hosp_root,
        "labevents.csv",
        usecols=["subject_id", "hadm_id", "itemid", "charttime", "valuenum", "valueuom"],
    ).rename(columns={
        "subject_id": "SUBJECT_ID",
        "hadm_id": "HADM_ID",
        "itemid": "ITEMID",
        "charttime": "CHARTTIME",
        "valuenum": "VALUENUM",
        "valueuom": "VALUEUOM",
    })
    labs_raw = labs_raw[
        labs_raw["SUBJECT_ID"].isin(eligible_set)
        & labs_raw["ITEMID"].isin(selected_itemids)
    ].dropna(subset=["HADM_ID", "VALUENUM"]).copy()
    labs_raw["SUBJECT_ID"] = labs_raw["SUBJECT_ID"].astype(int)
    labs_raw["HADM_ID"] = labs_raw["HADM_ID"].astype(int)
    labs_raw["ITEMID"] = labs_raw["ITEMID"].astype(int)
    labs_raw["CHARTTIME"] = pd.to_datetime(labs_raw["CHARTTIME"], errors="coerce")
    labs_raw["LAB_NAME"] = labs_raw["ITEMID"].map(lambda x: itemid_to_spec[int(x)]["name"])

    lab_idx = defaultdict(list)
    if not labs_raw.empty:
        grouped = (
            labs_raw
            .groupby(["SUBJECT_ID", "HADM_ID", "LAB_NAME"], sort=False)
            .agg(
                value=("VALUENUM", "median"),
                n_measurements=("VALUENUM", "count"),
                first_charttime=("CHARTTIME", "min"),
                last_charttime=("CHARTTIME", "max"),
                unit=("VALUEUOM", lambda s: next((str(v) for v in s if pd.notna(v) and str(v).strip()), None)),
                itemids=("ITEMID", lambda s: sorted({int(v) for v in s if pd.notna(v)})),
            )
            .reset_index()
        )
        grouped = grouped.sort_values(["SUBJECT_ID", "HADM_ID", "LAB_NAME"])
        for row in grouped.itertuples(index=False):
            lab_idx[(int(row.SUBJECT_ID), int(row.HADM_ID))].append(compact_dict({
                "name": row.LAB_NAME,
                "value": round(float(row.value), 6),
                "unit": row.unit,
                "itemids": list(row.itemids) if isinstance(row.itemids, list) else [row.itemids],
                "aggregation": "median",
                "n_measurements": int(row.n_measurements),
                "first_charttime": iso_or_none(row.first_charttime),
                "last_charttime": iso_or_none(row.last_charttime),
            }))

    print("Building medication bank from prescriptions...")
    med_idx = defaultdict(list)
    if collect_cfg.get("include_medications", True):
        prescriptions = read_csv(
            hosp_root,
            "prescriptions.csv",
            usecols=[
                "subject_id",
                "hadm_id",
                "starttime",
                "stoptime",
                "drug_type",
                "drug",
                "formulary_drug_cd",
                "gsn",
                "ndc",
                "prod_strength",
                "dose_val_rx",
                "dose_unit_rx",
                "route",
            ],
        ).rename(columns={
            "subject_id": "SUBJECT_ID",
            "hadm_id": "HADM_ID",
            "starttime": "STARTTIME",
            "stoptime": "STOPTIME",
            "drug_type": "DRUG_TYPE",
            "drug": "DRUG",
            "formulary_drug_cd": "FORMULARY_DRUG_CD",
            "gsn": "GSN",
            "ndc": "NDC",
            "prod_strength": "PROD_STRENGTH",
            "dose_val_rx": "DOSE_VAL_RX",
            "dose_unit_rx": "DOSE_UNIT_RX",
            "route": "ROUTE",
        })
        prescriptions = prescriptions[
            prescriptions["SUBJECT_ID"].isin(eligible_set)
        ].dropna(subset=["HADM_ID", "DRUG"]).copy()
        if not prescriptions.empty:
            prescriptions["SUBJECT_ID"] = prescriptions["SUBJECT_ID"].astype(int)
            prescriptions["HADM_ID"] = prescriptions["HADM_ID"].astype(int)
            prescriptions["STARTTIME"] = pd.to_datetime(prescriptions["STARTTIME"], errors="coerce")
            prescriptions["STOPTIME"] = pd.to_datetime(prescriptions["STOPTIME"], errors="coerce")
            prescriptions = prescriptions.sort_values(["SUBJECT_ID", "HADM_ID", "STARTTIME", "STOPTIME", "DRUG"])
            for row in prescriptions.itertuples(index=False):
                med_idx[(int(row.SUBJECT_ID), int(row.HADM_ID))].append(compact_dict({
                    "drug": str(row.DRUG).strip(),
                    "drug_type": row.DRUG_TYPE,
                    "route": row.ROUTE,
                    "starttime": iso_or_none(row.STARTTIME),
                    "stoptime": iso_or_none(row.STOPTIME),
                    "dose": row.DOSE_VAL_RX,
                    "dose_unit": row.DOSE_UNIT_RX,
                    "prod_strength": row.PROD_STRENGTH,
                    "formulary_drug_cd": row.FORMULARY_DRUG_CD,
                    "gsn": row.GSN,
                    "ndc": row.NDC,
                    "source_table": "prescriptions",
                }))

    print("Building OMR snapshots...")
    omr_idx = build_omr_index(hosp_root, collect_cfg.get("omr_items", [])) if collect_cfg.get("include_omr", True) else {}

    print("Building note bank...")
    note_idx, note_counts = build_note_index(
        note_root=note_root,
        note_specs=collect_cfg.get("note_types", []),
        max_chars_per_type=max_note_chars,
    )
    store_combined_notes = bool(collect_cfg.get("store_combined_notes", False))

    rng = np.random.RandomState(int(split_cfg.get("seed", 42)))
    split_candidates = np.array(eligible, dtype=int)
    rng.shuffle(split_candidates)
    n_all = len(split_candidates)
    n_train = int(n_all * float(split_cfg.get("train_ratio", 0.7)))
    n_val = int(n_all * float(split_cfg.get("val_ratio", 0.1)))
    train_pids = set(split_candidates[:n_train].tolist())
    val_pids = set(split_candidates[n_train:n_train + n_val].tolist())
    test_pids = set(split_candidates[n_train + n_val:].tolist())

    split_map = {}
    for pid in train_pids:
        split_map[int(pid)] = "train"
    for pid in val_pids:
        split_map[int(pid)] = "val"
    for pid in test_pids:
        split_map[int(pid)] = "test"

    manifest = {
        "schema_version": "stroke_prediction_standard_v1",
        "task": task_block,
        "sources": {
            "mimiciv_hosp_root": str(hosp_root),
            "mimiciv_note_root": str(note_root),
        },
        "collection": {
            "min_visits": min_visits,
            "max_patients": max_patients,
            "max_note_chars_per_type": max_note_chars,
            "store_combined_notes": store_combined_notes,
            "include_medications": bool(collect_cfg.get("include_medications", True)),
            "include_omr": bool(collect_cfg.get("include_omr", True)),
            "split": split_cfg,
        },
        "lab_items": lab_specs,
        "omr_items": collect_cfg.get("omr_items", []),
        "note_types": collect_cfg.get("note_types", []),
        "stroke_labeling": {
            "icd10_positive_prefixes": ["I60", "I61", "I62", "I63"],
            "icd10_excluded_prefixes": ["I64"],
            "icd9_positive_rules": ["430", "431", "432", "433.x1", "434.x1", "436"],
        },
    }
    with (out_dir / "dataset_manifest.json").open("w") as f:
        json.dump(manifest, f, indent=2, default=json_default)

    stats = {
        "eligible_patients_before_label_filter": len(eligible),
        "written_patients": 0,
        "dropped_ambiguous_label": 0,
        "stroke_positive": 0,
        "stroke_negative": 0,
        "splits": {"train": 0, "val": 0, "test": 0},
        "avg_input_visits": 0.0,
        "max_input_visits": 0,
    }
    split_ids = {"train": [], "val": [], "test": []}
    total_input_visits = 0

    full_writer = (out_dir / "patients.jsonl").open("w")
    split_writers = {
        "train": (out_dir / "train.jsonl").open("w"),
        "val": (out_dir / "val.jsonl").open("w"),
        "test": (out_dir / "test.jsonl").open("w"),
    }

    try:
        print("Writing patient records...")
        for pid in tqdm(eligible, desc="  patients"):
            visits = list(patient_visits[pid])
            visits.sort(key=lambda v: (v["admit_time"], v["hadm_id"]))
            if len(visits) < min_visits:
                continue

            visit_objs = []
            for visit in visits:
                hadm = int(visit["hadm_id"])
                notes = note_idx.get((pid, hadm), {})
                note_payload = {
                    "discharge": notes.get("discharge", ""),
                    "radiology": notes.get("radiology", ""),
                }
                if store_combined_notes:
                    combined_parts = [t for t in [note_payload["discharge"], note_payload["radiology"]] if t]
                    note_payload["combined"] = "\n\n".join(combined_parts)

                visit_obj = {
                    "visit_id": hadm,
                    "admit_time": iso_or_none(visit["admit_time"]),
                    "discharge_time": iso_or_none(visit["discharge_time"]),
                    "visit_context": compact_dict({
                        "admission_type": visit["admission_type"],
                        "admission_location": visit["admission_location"],
                        "discharge_location": visit["discharge_location"],
                        "insurance": visit["insurance"],
                        "language": visit["language"],
                        "marital_status": visit["marital_status"],
                        "hospital_expire_flag": visit["hospital_expire_flag"],
                    }),
                    "demographics": compact_dict({
                        "age": visit["age"],
                        "sex": visit["sex"],
                        "race": visit["race"],
                    }),
                    "diagnoses_icd": diag_idx.get((pid, hadm), []),
                    "procedures_icd": proc_idx.get((pid, hadm), []),
                    "labs": lab_idx.get((pid, hadm), []),
                    "medications": med_idx.get((pid, hadm), []),
                    "omr": latest_omr_snapshot(omr_idx.get(pid, {}), visit["admit_time"]),
                    "notes": note_payload,
                    "note_counts": note_counts.get((pid, hadm), {}),
                }
                visit_objs.append(visit_obj)

            input_visits = visit_objs[:-1]
            label_visit = visit_objs[-1]
            label_codes = [d["code"] for d in label_visit.get("diagnoses_icd", [])]
            stroke_label = infer_stroke_label_from_codes(label_codes)
            if stroke_label is None:
                stats["dropped_ambiguous_label"] += 1
                continue

            record = {
                "patient_id": pid,
                "task": task_block,
                "input_visits": input_visits,
                "label_visit": label_visit,
                "labels": {"stroke": int(stroke_label)},
            }

            full_writer.write(json.dumps(record, default=json_default) + "\n")
            split_name = split_map[pid]
            split_writers[split_name].write(json.dumps(record, default=json_default) + "\n")
            split_ids[split_name].append(pid)

            stats["written_patients"] += 1
            stats["splits"][split_name] += 1
            if stroke_label == 1:
                stats["stroke_positive"] += 1
            else:
                stats["stroke_negative"] += 1

            n_input = len(input_visits)
            total_input_visits += n_input
            stats["max_input_visits"] = max(stats["max_input_visits"], n_input)
    finally:
        full_writer.close()
        for w in split_writers.values():
            w.close()

    stats["avg_input_visits"] = round(total_input_visits / stats["written_patients"], 4) if stats["written_patients"] else 0.0

    with (out_dir / "split.json").open("w") as f:
        json.dump(split_ids, f, indent=2, default=json_default)
    with (out_dir / "stats.json").open("w") as f:
        json.dump(stats, f, indent=2, default=json_default)

    print("\nCollection complete.")
    print(f"Output: {out_dir}")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
