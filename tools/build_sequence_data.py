import argparse
import gc
import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from tqdm.auto import tqdm
except Exception:  # pragma: no cover - fallback for minimal envs
    def tqdm(iterable, **kwargs):
        return iterable


# ==========================================
# Defaults
# ==========================================
DEFAULT_MIMIC_ROOT = Path("/mnt/disk1/aiotlab/hieupc/Stroke_prediction/dataset/physionet.org/files/mimiciv/3.1")
DEFAULT_NOTE_ROOT = Path(
    "/mnt/disk1/aiotlab/hieupc/Stroke_prediction/dataset/physionet.org/files/mimic-iv-note/2.2"
)
DEFAULT_GOLDEN_FILE = Path(
    "/mnt/disk1/aiotlab/minhnn225043/Stroke/mimic-iv/data/stroke_multimodal_golden.csv"
)
DEFAULT_LEGACY_NOTE_FILE = Path(
    "/mnt/disk1/aiotlab/minhnn225043/Stroke/datasets/mimic-iv/final_dataset_for_ml/stroke_clinical_notes.csv"
)


VITAL_ITEMIDS = {
    220045: "HeartRate",
    220179: "NIBP_Systolic",
    220180: "NIBP_Diastolic",
    220050: "ABP_Systolic",
    220051: "ABP_Diastolic",
    220277: "SpO2",
    220739: "GCS_Eye",
    223900: "GCS_Verbal",
    223901: "GCS_Motor",
}

LAB_PROFILES = {
    "legacy_basic": {
        "Glucose": ["glucose", "glucose, whole blood"],
        "INR": ["inr(pt)"],
        "PT": ["pt"],
        "Hemoglobin": ["hemoglobin"],
        "Platelet": ["platelet count"],
        "Troponin": ["troponin i", "troponin t"],
    },
    "stroke_core": {
        "Glucose": ["glucose", "glucose, whole blood"],
        "Hemoglobin": ["hemoglobin"],
        "Hematocrit": ["hematocrit"],
        "Platelet": ["platelet count"],
        "WBC": ["wbc count", "white blood cells"],
        "INR": ["inr(pt)"],
        "PT": ["pt"],
        "PTT": ["ptt"],
        "Creatinine": ["creatinine", "creatinine, whole blood"],
        "BUN": ["urea nitrogen"],
        "Sodium": ["sodium", "sodium, whole blood"],
        "Potassium": ["potassium", "potassium, whole blood"],
        "Chloride": ["chloride", "chloride, whole blood"],
        "Bicarbonate": ["bicarbonate", "calculated bicarbonate, whole blood", "total co2", "wb tco2"],
        "Calcium": ["calcium, total", "total calcium", "free calcium"],
        "Magnesium": ["magnesium"],
        "Phosphate": ["phosphate"],
        "AnionGap": ["anion gap"],
        "Lactate": ["lactate"],
        "Troponin": ["troponin i", "troponin t"],
    },
}


@dataclass
class VariantSpec:
    name: str
    time_window_mode: str  # early24 | full_admission
    drop_no_history: int  # 0 | 1


# ==========================================
# Generic helpers
# ==========================================
def get_db_path(root_dir: Path, module: str, table_name: str) -> Path:
    csv_path = root_dir / module / f"{table_name}.csv"
    if csv_path.exists():
        return csv_path
    gz_path = root_dir / module / f"{table_name}.csv.gz"
    if gz_path.exists():
        return gz_path
    return gz_path


def get_note_path(note_root: Path, table_name: str) -> Path:
    csv_path = note_root / "note" / f"{table_name}.csv"
    if csv_path.exists():
        return csv_path
    return note_root / "note" / f"{table_name}.csv.gz"


def normalize_note_text(text: str) -> str:
    if pd.isna(text):
        return ""
    out = str(text).replace("\x00", " ").strip()
    out = re.sub(r"\s+", " ", out)
    return out


def normalize_lab_label(text: str) -> str:
    if pd.isna(text):
        return ""
    out = str(text).strip().lower()
    out = re.sub(r"\s+", " ", out)
    return out


def canonicalize_legacy_note_df(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "note_text" not in out.columns:
        clinical = (
            out["clinical_text"].fillna("").astype(str).str.strip()
            if "clinical_text" in out.columns
            else pd.Series([""] * len(out), index=out.index)
        )
        radiology = (
            out["rad_text"].fillna("").astype(str).str.strip()
            if "rad_text" in out.columns
            else pd.Series([""] * len(out), index=out.index)
        )
        both = (clinical != "") & (radiology != "")
        merged = np.where(both, clinical + " || NOTE || " + radiology, clinical + radiology)
        out["note_text"] = pd.Series(merged, index=out.index)
    else:
        out["note_text"] = out["note_text"].fillna("").astype(str).str.strip()

    out["note_text"] = out["note_text"].map(normalize_note_text)
    out.loc[out["note_text"] == "", "note_text"] = np.nan
    keep_cols = [c for c in ["hadm_id", "note_text"] if c in out.columns]
    return out[keep_cols]


def canonicalize_note_column(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "note_text" not in out.columns:
        clinical = (
            out["clinical_text"].fillna("").astype(str).str.strip()
            if "clinical_text" in out.columns
            else pd.Series([""] * len(out), index=out.index)
        )
        radiology = (
            out["rad_text"].fillna("").astype(str).str.strip()
            if "rad_text" in out.columns
            else pd.Series([""] * len(out), index=out.index)
        )
        both = (clinical != "") & (radiology != "")
        merged = np.where(both, clinical + " || NOTE || " + radiology, clinical + radiology)
        out["note_text"] = pd.Series(merged, index=out.index)
    else:
        out["note_text"] = out["note_text"].fillna("").astype(str).str.strip()

    out.loc[out["note_text"] == "", "note_text"] = np.nan
    drop_legacy = [c for c in ["clinical_text", "rad_text"] if c in out.columns]
    if drop_legacy:
        out = out.drop(columns=drop_legacy)
    return out


# ==========================================
# ICD labeling helpers
# ==========================================
def normalize_icd(code):
    return str(code).strip().upper().replace(" ", "")


def is_hemo_icd10(code):
    return code.startswith(("I60", "I61", "I62"))


def is_isch_icd10(code):
    return code.startswith("I63")


def is_i64(code):
    return code.startswith("I64")


def is_hemo_icd9(code):
    c = code.replace(".", "")
    return c.startswith(("430", "431", "432"))


def is_isch_icd9(code):
    c = code.replace(".", "")
    if c.startswith(("433", "434")):
        return c.endswith("1")
    return c.startswith("436")


def build_labels_from_diagnoses(diag_path: Path, hadm_ids, chunksize=1_000_000) -> pd.DataFrame:
    hadm_set = set(hadm_ids)
    rows = []
    usecols = ["hadm_id", "icd_code", "icd_version"]

    for chunk in pd.read_csv(diag_path, usecols=usecols, chunksize=chunksize):
        chunk = chunk[chunk["hadm_id"].isin(hadm_set)]
        if not chunk.empty:
            rows.append(chunk)

    if not rows:
        return pd.DataFrame(columns=["hadm_id", "stroke_label"])

    df = pd.concat(rows, ignore_index=True)
    df["icd_code"] = df["icd_code"].map(normalize_icd)

    labels = {}
    for hadm_id, grp in df.groupby("hadm_id"):
        has_hemo = False
        has_isch = False
        has_i64 = False
        for _, row in grp.iterrows():
            code = row["icd_code"]
            ver = int(row["icd_version"]) if not pd.isna(row["icd_version"]) else None
            if ver == 10:
                if is_i64(code):
                    has_i64 = True
                if is_hemo_icd10(code):
                    has_hemo = True
                elif is_isch_icd10(code):
                    has_isch = True
            elif ver == 9:
                if is_hemo_icd9(code):
                    has_hemo = True
                elif is_isch_icd9(code):
                    has_isch = True

        if has_hemo:
            labels[hadm_id] = 2
        elif has_isch:
            labels[hadm_id] = 1
        elif has_i64:
            labels[hadm_id] = np.nan
        else:
            labels[hadm_id] = 0

    return pd.DataFrame({"hadm_id": list(labels.keys()), "stroke_label": list(labels.values())})


def build_icd_vocab(icd_series, top_k):
    counter = Counter()
    for codes in icd_series.fillna(""):
        if not codes:
            continue
        for code in str(codes).split(","):
            code = code.strip()
            if code:
                counter[code] += 1
    most_common = counter.most_common(top_k)
    return {code: idx for idx, (code, _) in enumerate(most_common)}


def build_icd_matrix(icd_series, vocab):
    n = len(icd_series)
    m = len(vocab)
    mat = np.zeros((n, m), dtype=np.float32)
    for i, codes in enumerate(icd_series.fillna("")):
        if not codes:
            continue
        for code in str(codes).split(","):
            code = code.strip()
            if code in vocab:
                mat[i, vocab[code]] = 1.0
    return mat


def get_lab_itemids(mimic_root: Path, lab_profile: str) -> dict[int, str]:
    if lab_profile not in LAB_PROFILES:
        raise ValueError(
            f"Unknown lab_profile='{lab_profile}'. Available: {sorted(LAB_PROFILES.keys())}"
        )

    d_lab_path = get_db_path(mimic_root, "hosp", "d_labitems")
    print(f"   -> Reading lab dictionary from: {d_lab_path}")
    d_lab = pd.read_csv(d_lab_path, usecols=["itemid", "label", "fluid"])
    d_lab = d_lab[d_lab["fluid"].str.contains("Blood", case=False, na=False)].copy()
    d_lab["label_norm"] = d_lab["label"].map(normalize_lab_label)

    item_map = {}
    matched_counts = {}
    for key, exact_labels in LAB_PROFILES[lab_profile].items():
        label_set = {normalize_lab_label(x) for x in exact_labels}
        ids = d_lab.loc[d_lab["label_norm"].isin(label_set), "itemid"].unique().tolist()
        matched_counts[key] = len(ids)
        for i in ids:
            item_map[int(i)] = key

    print(f"   -> Lab profile: {lab_profile}")
    for key, cnt in matched_counts.items():
        print(f"      {key}: {cnt} itemids")
    return item_map


def load_legacy_notes(legacy_note_file: Path, target_hadm_ids: set[int]) -> pd.DataFrame:
    if not legacy_note_file.exists():
        return pd.DataFrame(columns=["hadm_id", "note_text"])

    print(f"   -> Falling back to legacy note file: {legacy_note_file}")
    df = pd.read_csv(legacy_note_file, low_memory=False)
    df = canonicalize_legacy_note_df(df)
    if "hadm_id" not in df.columns:
        return pd.DataFrame(columns=["hadm_id", "note_text"])

    df["hadm_id"] = pd.to_numeric(df["hadm_id"], errors="coerce")
    df = df.dropna(subset=["hadm_id"]).copy()
    df["hadm_id"] = df["hadm_id"].astype(np.int64)
    df = df[df["hadm_id"].isin(target_hadm_ids)].copy()
    return df[["hadm_id", "note_text"]]


# ==========================================
# Visit-level extraction
# ==========================================
def load_target_admission_history(
    mimic_root: Path,
    golden_file: Path,
    target_stroke_only: bool,
) -> tuple[pd.DataFrame, set[int], pd.DataFrame]:
    print("🔹 Loading Golden Data...")
    df_golden = pd.read_csv(golden_file, usecols=["subject_id", "hadm_id", "stroke_label"])
    df_golden["subject_id"] = pd.to_numeric(df_golden["subject_id"], errors="coerce")
    df_golden["hadm_id"] = pd.to_numeric(df_golden["hadm_id"], errors="coerce")
    df_golden["stroke_label"] = pd.to_numeric(df_golden["stroke_label"], errors="coerce")
    df_golden = df_golden.dropna(subset=["subject_id", "hadm_id", "stroke_label"]).copy()
    df_golden["subject_id"] = df_golden["subject_id"].astype(np.int64)
    df_golden["hadm_id"] = df_golden["hadm_id"].astype(np.int64)
    df_golden["stroke_label"] = df_golden["stroke_label"].astype(np.int64)

    if target_stroke_only:
        target_subjects = df_golden[df_golden["stroke_label"].isin([1, 2])]["subject_id"].unique()
        print(f"   Cohort mode: stroke_subjects_only | subjects={len(target_subjects)}")
    else:
        target_subjects = df_golden["subject_id"].unique()
        print(f"   Cohort mode: all_golden_subjects | subjects={len(target_subjects)}")

    golden_targets = (
        df_golden[df_golden["subject_id"].isin(target_subjects)][["hadm_id", "stroke_label"]]
        .drop_duplicates(subset=["hadm_id"])
        .copy()
    )
    print(
        "   Golden target admissions: "
        f"{len(golden_targets)} | label dist={golden_targets['stroke_label'].value_counts().sort_index().to_dict()}"
    )

    print("\n🔹 Retrieving Full Admission History...")
    adm_path = get_db_path(mimic_root, "hosp", "admissions")
    print(f"   -> Reading: {adm_path}")
    adm_cols = [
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
        "edregtime",
        "edouttime",
        "hospital_expire_flag",
    ]
    df_adm = pd.read_csv(adm_path, usecols=adm_cols)
    for col in ["admittime", "dischtime", "edregtime", "edouttime"]:
        df_adm[col] = pd.to_datetime(df_adm[col], errors="coerce")

    df_history = df_adm[df_adm["subject_id"].isin(target_subjects)].copy()
    df_history.sort_values(["subject_id", "admittime", "hadm_id"], inplace=True)
    target_hadm_ids = set(df_history["hadm_id"].astype(np.int64).tolist())
    print(f"   Total Admissions (History + Current): {len(df_history)}")
    return df_history, target_hadm_ids, golden_targets


def extract_vitals_early24(mimic_root: Path, target_hadm_ids: set[int]) -> pd.DataFrame:
    print("\n🔹 Retrieving ICU Stays (for Vitals)...")
    icu_path = get_db_path(mimic_root, "icu", "icustays")
    df_icu = pd.read_csv(icu_path, usecols=["hadm_id", "stay_id", "intime"])
    df_icu = df_icu[df_icu["hadm_id"].isin(target_hadm_ids)].copy()
    df_icu["intime"] = pd.to_datetime(df_icu["intime"], errors="coerce")
    stay_map = df_icu[["stay_id", "hadm_id", "intime"]]
    target_stay_ids = set(df_icu["stay_id"].dropna().astype(np.int64).tolist())
    print(f"   Total ICU stays found: {len(target_stay_ids)}")
    if not target_stay_ids:
        return pd.DataFrame()

    print("\n🔹 Extracting Vitals (window: [-6h, +24h])...")
    chart_path = get_db_path(mimic_root, "icu", "chartevents")
    print(f"   -> Reading: {chart_path}")
    vital_results = []
    with pd.read_csv(
        chart_path,
        chunksize=5_000_000,
        usecols=["stay_id", "charttime", "itemid", "valuenum"],
        low_memory=False,
    ) as reader:
        for chunk in tqdm(reader, desc="Scanning chartevents"):
            if not chunk["stay_id"].isin(target_stay_ids).any():
                continue
            chunk = chunk[chunk["itemid"].isin(VITAL_ITEMIDS.keys())]
            if chunk.empty:
                continue

            chunk = chunk[chunk["stay_id"].isin(target_stay_ids)].copy()
            chunk = chunk.merge(stay_map, on="stay_id", how="left")
            chunk["charttime"] = pd.to_datetime(chunk["charttime"], errors="coerce")
            chunk = chunk[chunk["charttime"].notna()].copy()
            if chunk.empty:
                continue

            mask = (chunk["charttime"] >= chunk["intime"] - pd.Timedelta(hours=6)) & (
                chunk["charttime"] <= chunk["intime"] + pd.Timedelta(hours=24)
            )
            chunk = chunk[mask]
            if chunk.empty:
                continue
            vital_results.append(chunk[["hadm_id", "itemid", "valuenum"]])

    if not vital_results:
        return pd.DataFrame()

    df_vitals_raw = pd.concat(vital_results, ignore_index=True)
    df_vitals_raw["vital_name"] = df_vitals_raw["itemid"].map(VITAL_ITEMIDS)
    df_vitals_agg = (
        df_vitals_raw.groupby(["hadm_id", "vital_name"])["valuenum"].agg(["min", "max", "mean"]).unstack()
    )
    df_vitals_agg.columns = [f"{c[1]}_{c[0]}" for c in df_vitals_agg.columns]
    df_vitals_agg.reset_index(inplace=True)
    print(f"   Extracted vitals for {len(df_vitals_agg)} admissions.")
    return df_vitals_agg


def extract_vitals_full_admission(
    mimic_root: Path, target_hadm_ids: set[int], enforce_stay_window: bool
) -> pd.DataFrame:
    print("\n🔹 Retrieving ICU Stays (for Vitals)...")
    icu_path = get_db_path(mimic_root, "icu", "icustays")
    df_icu = pd.read_csv(icu_path, usecols=["hadm_id", "stay_id", "intime", "outtime"])
    df_icu = df_icu[df_icu["hadm_id"].isin(target_hadm_ids)].copy()
    df_icu["intime"] = pd.to_datetime(df_icu["intime"], errors="coerce")
    df_icu["outtime"] = pd.to_datetime(df_icu["outtime"], errors="coerce")
    stay_map = df_icu[["stay_id", "hadm_id", "intime", "outtime"]]
    target_stay_ids = set(df_icu["stay_id"].dropna().astype(np.int64).tolist())
    print(f"   Total ICU stays found: {len(target_stay_ids)}")
    if not target_stay_ids:
        return pd.DataFrame()

    print("\n🔹 Extracting Vitals (full ICU stay window)...")
    chart_path = get_db_path(mimic_root, "icu", "chartevents")
    print(f"   -> Reading: {chart_path}")
    vital_results = []
    with pd.read_csv(
        chart_path,
        chunksize=5_000_000,
        usecols=["stay_id", "charttime", "itemid", "valuenum"],
        low_memory=False,
    ) as reader:
        for chunk in tqdm(reader, desc="Scanning chartevents"):
            if not chunk["stay_id"].isin(target_stay_ids).any():
                continue
            chunk = chunk[chunk["itemid"].isin(VITAL_ITEMIDS.keys())]
            if chunk.empty:
                continue

            chunk = chunk[chunk["stay_id"].isin(target_stay_ids)].copy()
            chunk = chunk.merge(stay_map, on="stay_id", how="left")
            chunk["charttime"] = pd.to_datetime(chunk["charttime"], errors="coerce")
            chunk = chunk[chunk["charttime"].notna()].copy()
            if chunk.empty:
                continue

            if enforce_stay_window:
                lower_ok = chunk["intime"].isna() | (chunk["charttime"] >= chunk["intime"])
                upper_ok = chunk["outtime"].isna() | (chunk["charttime"] <= chunk["outtime"])
                chunk = chunk[lower_ok & upper_ok]
                if chunk.empty:
                    continue

            vital_results.append(chunk[["hadm_id", "itemid", "valuenum"]])

    if not vital_results:
        return pd.DataFrame()

    df_vitals_raw = pd.concat(vital_results, ignore_index=True)
    df_vitals_raw["vital_name"] = df_vitals_raw["itemid"].map(VITAL_ITEMIDS)
    df_vitals_agg = (
        df_vitals_raw.groupby(["hadm_id", "vital_name"])["valuenum"].agg(["min", "max", "mean"]).unstack()
    )
    df_vitals_agg.columns = [f"{c[1]}_{c[0]}" for c in df_vitals_agg.columns]
    df_vitals_agg.reset_index(inplace=True)
    print(f"   Extracted vitals for {len(df_vitals_agg)} admissions.")
    return df_vitals_agg


def extract_labs_early24(
    mimic_root: Path,
    target_hadm_ids: set[int],
    adm_time_map: pd.DataFrame,
    lab_profile: str,
) -> pd.DataFrame:
    print("\n🔹 Extracting Labs (window: [-6h, +24h])...")
    lab_item_map = get_lab_itemids(mimic_root, lab_profile=lab_profile)
    lab_path = get_db_path(mimic_root, "hosp", "labevents")
    print(f"   -> Reading: {lab_path}")

    lab_results = []
    with pd.read_csv(
        lab_path,
        chunksize=1_000_000,
        usecols=["hadm_id", "itemid", "charttime", "valuenum"],
        low_memory=False,
    ) as reader:
        for chunk in tqdm(reader, desc="Scanning labevents"):
            chunk = chunk[
                (chunk["hadm_id"].isin(target_hadm_ids)) & (chunk["itemid"].isin(lab_item_map.keys()))
            ]
            if chunk.empty:
                continue

            chunk = chunk.merge(adm_time_map, on="hadm_id", how="left")
            chunk["charttime"] = pd.to_datetime(chunk["charttime"], errors="coerce")
            chunk = chunk[chunk["charttime"].notna()].copy()
            if chunk.empty:
                continue

            mask = (chunk["charttime"] >= chunk["admittime"] - pd.Timedelta(hours=6)) & (
                chunk["charttime"] <= chunk["admittime"] + pd.Timedelta(hours=24)
            )
            chunk = chunk[mask]
            if chunk.empty:
                continue

            chunk["item_name"] = chunk["itemid"].map(lab_item_map)
            lab_results.append(chunk[["hadm_id", "item_name", "valuenum"]])

    if not lab_results:
        return pd.DataFrame()

    df_labs_raw = pd.concat(lab_results, ignore_index=True)
    df_labs_agg = (
        df_labs_raw.groupby(["hadm_id", "item_name"])["valuenum"].agg(["min", "max", "mean"]).unstack()
    )
    df_labs_agg.columns = [f"{c[1]}_{c[0]}" for c in df_labs_agg.columns]
    df_labs_agg.reset_index(inplace=True)
    print(f"   Extracted labs for {len(df_labs_agg)} admissions.")
    return df_labs_agg


def extract_labs_full_admission(
    mimic_root: Path,
    target_hadm_ids: set[int],
    hadm_window: pd.DataFrame,
    enforce_admission_window: bool,
    lab_profile: str,
) -> pd.DataFrame:
    print("\n🔹 Extracting Labs (full admission)...")
    lab_item_map = get_lab_itemids(mimic_root, lab_profile=lab_profile)
    lab_path = get_db_path(mimic_root, "hosp", "labevents")
    print(f"   -> Reading: {lab_path}")

    win = hadm_window[["hadm_id", "admittime", "dischtime"]].drop_duplicates().copy()
    hadm2adm = win.set_index("hadm_id")["admittime"]
    hadm2dis = win.set_index("hadm_id")["dischtime"]

    lab_results = []
    with pd.read_csv(
        lab_path,
        chunksize=1_000_000,
        usecols=["hadm_id", "itemid", "charttime", "valuenum"],
        low_memory=False,
    ) as reader:
        for chunk in tqdm(reader, desc="Scanning labevents"):
            chunk = chunk[
                (chunk["hadm_id"].isin(target_hadm_ids)) & (chunk["itemid"].isin(lab_item_map.keys()))
            ]
            if chunk.empty:
                continue

            if enforce_admission_window:
                chunk["charttime"] = pd.to_datetime(chunk["charttime"], errors="coerce")
                chunk = chunk[chunk["charttime"].notna()].copy()
                if chunk.empty:
                    continue
                chunk["admittime"] = chunk["hadm_id"].map(hadm2adm)
                chunk["dischtime"] = chunk["hadm_id"].map(hadm2dis)
                lower_ok = chunk["admittime"].isna() | (chunk["charttime"] >= chunk["admittime"])
                upper_ok = chunk["dischtime"].isna() | (chunk["charttime"] <= chunk["dischtime"])
                chunk = chunk[lower_ok & upper_ok]
                if chunk.empty:
                    continue

            chunk["item_name"] = chunk["itemid"].map(lab_item_map)
            lab_results.append(chunk[["hadm_id", "item_name", "valuenum"]])

    if not lab_results:
        return pd.DataFrame()

    df_labs_raw = pd.concat(lab_results, ignore_index=True)
    df_labs_agg = (
        df_labs_raw.groupby(["hadm_id", "item_name"])["valuenum"].agg(["min", "max", "mean"]).unstack()
    )
    df_labs_agg.columns = [f"{c[1]}_{c[0]}" for c in df_labs_agg.columns]
    df_labs_agg.reset_index(inplace=True)
    print(f"   Extracted labs for {len(df_labs_agg)} admissions.")
    return df_labs_agg


def _collect_notes_from_source(
    note_path: Path,
    source_tag: str,
    hadm_set: set[int],
    chunksize: int,
    start_map: pd.Series | None,
    end_map: pd.Series | None,
) -> list[pd.DataFrame]:
    if not note_path.exists():
        print(f"   -> Note source missing: {note_path}")
        return []

    print(f"   -> Reading {source_tag} notes from: {note_path}")
    out = []
    usecols = ["note_id", "hadm_id", "note_seq", "charttime", "storetime", "text"]
    reader = pd.read_csv(note_path, usecols=usecols, chunksize=chunksize, low_memory=False)

    for chunk in tqdm(reader, desc=f"Scanning {source_tag} notes"):
        chunk["hadm_id"] = pd.to_numeric(chunk["hadm_id"], errors="coerce")
        chunk = chunk.dropna(subset=["hadm_id"]).copy()
        chunk["hadm_id"] = chunk["hadm_id"].astype(np.int64)
        chunk = chunk[chunk["hadm_id"].isin(hadm_set)]
        if chunk.empty:
            continue

        chart = pd.to_datetime(chunk["charttime"], errors="coerce")
        store = pd.to_datetime(chunk["storetime"], errors="coerce")
        chunk["note_time"] = chart.fillna(store)
        chunk = chunk[chunk["note_time"].notna()].copy()
        if chunk.empty:
            continue

        if start_map is not None:
            chunk["start_time"] = chunk["hadm_id"].map(start_map)
            chunk = chunk[chunk["start_time"].notna() & (chunk["note_time"] >= chunk["start_time"])]
            if chunk.empty:
                continue

        if end_map is not None:
            chunk["end_time"] = chunk["hadm_id"].map(end_map)
            chunk = chunk[chunk["end_time"].notna() & (chunk["note_time"] <= chunk["end_time"])]
            if chunk.empty:
                continue

        chunk["text"] = chunk["text"].map(normalize_note_text)
        chunk = chunk[chunk["text"] != ""]
        if chunk.empty:
            continue

        chunk["source"] = source_tag
        out.append(chunk[["hadm_id", "note_time", "note_seq", "note_id", "source", "text"]].copy())
    return out


def extract_notes(
    note_root: Path,
    hadm_set: set[int],
    include_radiology_notes: bool,
    include_discharge_notes: bool,
    max_note_chars: int,
    chunksize: int,
    start_map: pd.Series | None,
    end_map: pd.Series | None,
) -> pd.DataFrame:
    chunks = []
    if include_radiology_notes:
        rr_path = get_note_path(note_root, "radiology")
        chunks.extend(
            _collect_notes_from_source(
                note_path=rr_path,
                source_tag="RR",
                hadm_set=hadm_set,
                chunksize=chunksize,
                start_map=start_map,
                end_map=end_map,
            )
        )

    if include_discharge_notes:
        ds_path = get_note_path(note_root, "discharge")
        chunks.extend(
            _collect_notes_from_source(
                note_path=ds_path,
                source_tag="DS",
                hadm_set=hadm_set,
                chunksize=chunksize,
                start_map=start_map,
                end_map=end_map,
            )
        )

    if not chunks:
        return pd.DataFrame(columns=["hadm_id", "note_text"])

    notes = pd.concat(chunks, ignore_index=True)
    notes.sort_values(["hadm_id", "note_time", "note_seq", "note_id"], inplace=True)
    notes["text_tagged"] = "[" + notes["source"] + "] " + notes["text"]
    grouped = notes.groupby("hadm_id")["text_tagged"].apply(lambda s: " || NOTE || ".join(s)).reset_index()
    grouped.rename(columns={"text_tagged": "note_text"}, inplace=True)

    if max_note_chars > 0:
        grouped["note_text"] = grouped["note_text"].str.slice(0, int(max_note_chars))
    grouped["note_text"] = grouped["note_text"].map(normalize_note_text)
    grouped.loc[grouped["note_text"] == "", "note_text"] = np.nan
    return grouped[["hadm_id", "note_text"]]


def extract_icd_codes(mimic_root: Path, target_hadm_ids: set[int]) -> pd.DataFrame:
    print("\n🔹 Extracting ICD Codes...")
    diag_path = get_db_path(mimic_root, "hosp", "diagnoses_icd")
    print(f"   -> Reading: {diag_path}")
    df_diag = pd.read_csv(diag_path, low_memory=False)
    df_diag = df_diag[df_diag["hadm_id"].isin(target_hadm_ids)].sort_values(["hadm_id", "seq_num"])
    df_icd = df_diag.groupby("hadm_id")["icd_code"].apply(lambda x: ",".join(x.astype(str))).reset_index()
    df_icd.rename(columns={"icd_code": "icd_codes"}, inplace=True)
    return df_icd


def merge_and_finalize_visit_dataset(
    mimic_root: Path,
    df_history: pd.DataFrame,
    df_icd: pd.DataFrame,
    df_vitals_agg: pd.DataFrame,
    df_labs_agg: pd.DataFrame,
    df_notes: pd.DataFrame,
    golden_targets: pd.DataFrame,
    output_file: Path,
):
    print("\n🔹 Merging all features...")
    df_final = df_history.copy()
    df_final = df_final.merge(df_icd, on="hadm_id", how="left")
    if not df_vitals_agg.empty:
        df_final = df_final.merge(df_vitals_agg, on="hadm_id", how="left")
    if not df_labs_agg.empty:
        df_final = df_final.merge(df_labs_agg, on="hadm_id", how="left")
    if not df_notes.empty:
        df_final = df_final.merge(df_notes[["hadm_id", "note_text"]], on="hadm_id", how="left")
    else:
        df_final["note_text"] = np.nan

    if not golden_targets.empty:
        df_final = df_final.merge(golden_targets[["hadm_id", "stroke_label"]], on="hadm_id", how="left")
    else:
        df_final["stroke_label"] = np.nan

    print("   Adding demographics...")
    pat_path = get_db_path(mimic_root, "hosp", "patients")
    df_pat = pd.read_csv(pat_path, usecols=["subject_id", "gender", "anchor_age", "anchor_year"])
    df_final = df_final.merge(df_pat, on="subject_id", how="left")
    df_final["age"] = df_final["anchor_age"] + (
        df_final["admittime"].dt.year - df_final["anchor_year"]
    )
    df_final.drop(columns=["anchor_age", "anchor_year"], inplace=True)

    print("   Deriving admission-level features...")
    df_final["los_days"] = (
        (df_final["dischtime"] - df_final["admittime"]).dt.total_seconds().div(86400)
    )
    df_final["ed_los_hours"] = (
        (df_final["edouttime"] - df_final["edregtime"]).dt.total_seconds().div(3600)
    )
    df_final["hospital_expire_flag"] = pd.to_numeric(
        df_final.get("hospital_expire_flag"), errors="coerce"
    )

    print("   Coalescing blood pressure...")
    for m in ["min", "max", "mean"]:
        abp_sys = f"ABP_Systolic_{m}"
        nibp_sys = f"NIBP_Systolic_{m}"
        if abp_sys in df_final.columns and nibp_sys in df_final.columns:
            df_final[f"BP_Systolic_{m}"] = df_final[abp_sys].combine_first(df_final[nibp_sys])
        elif nibp_sys in df_final.columns:
            df_final[f"BP_Systolic_{m}"] = df_final[nibp_sys]

        abp_dia = f"ABP_Diastolic_{m}"
        nibp_dia = f"NIBP_Diastolic_{m}"
        if abp_dia in df_final.columns and nibp_dia in df_final.columns:
            df_final[f"BP_Diastolic_{m}"] = df_final[abp_dia].combine_first(df_final[nibp_dia])
        elif nibp_dia in df_final.columns:
            df_final[f"BP_Diastolic_{m}"] = df_final[nibp_dia]

    print(f"\n💾 Saving visit-level dataset to: {output_file}")
    output_file.parent.mkdir(parents=True, exist_ok=True)
    df_final.sort_values(["subject_id", "admittime", "hadm_id"], inplace=True)

    cols = [
        "subject_id",
        "hadm_id",
        "admittime",
        "stroke_label",
        "icd_codes",
        "age",
        "gender",
        "race",
        "note_text",
    ]
    feature_cols = [
        c
        for c in df_final.columns
        if c not in cols and c not in ["dischtime", "edregtime", "edouttime"]
    ]
    feature_cols = [c for c in feature_cols if not c.startswith(("ABP_", "NIBP_"))]
    final_cols = cols + sorted(feature_cols)
    final_cols = [c for c in final_cols if c in df_final.columns]

    df_final = df_final[final_cols]
    df_final.to_csv(output_file, index=False)
    label_counts = df_final["stroke_label"].value_counts(dropna=False).sort_index().to_dict()
    print(
        f"✅ Visit dataset saved: {len(df_final)} visits | {df_final['subject_id'].nunique()} patients | "
        f"golden-labeled targets={df_final['stroke_label'].notna().sum()} | label dist={label_counts}"
    )


def build_visit_level_dataset(
    *,
    mimic_root: Path,
    note_root: Path,
    golden_file: Path,
    legacy_note_file: Path,
    output_file: Path,
    time_window_mode: str,
    target_stroke_only: bool,
    lab_profile: str,
    note_hours: int,
    cap_note_by_dischtime: bool,
    include_radiology_notes: bool,
    include_discharge_notes: bool,
    enforce_admission_window: bool,
    enforce_icu_stay_window: bool,
    note_max_chars: int,
    note_chunksize: int,
    disable_note_extraction: bool,
):
    df_history, target_hadm_ids, golden_targets = load_target_admission_history(
        mimic_root=mimic_root,
        golden_file=golden_file,
        target_stroke_only=target_stroke_only,
    )

    if time_window_mode == "early24":
        df_vitals_agg = extract_vitals_early24(mimic_root=mimic_root, target_hadm_ids=target_hadm_ids)
        adm_time_map = df_history[["hadm_id", "admittime"]]
        df_labs_agg = extract_labs_early24(
            mimic_root=mimic_root,
            target_hadm_ids=target_hadm_ids,
            adm_time_map=adm_time_map,
            lab_profile=lab_profile,
        )

        print("\n🔹 Extracting notes (early window)...")
        hadm_window = df_history[["hadm_id", "admittime", "dischtime"]].drop_duplicates().copy()
        hadm_window["note_end"] = hadm_window["admittime"] + pd.Timedelta(hours=int(note_hours))
        if cap_note_by_dischtime:
            mask = hadm_window["dischtime"].notna() & (hadm_window["dischtime"] < hadm_window["note_end"])
            hadm_window.loc[mask, "note_end"] = hadm_window.loc[mask, "dischtime"]
        start_map = hadm_window.set_index("hadm_id")["admittime"]
        end_map = hadm_window.set_index("hadm_id")["note_end"]
    else:
        df_vitals_agg = extract_vitals_full_admission(
            mimic_root=mimic_root,
            target_hadm_ids=target_hadm_ids,
            enforce_stay_window=enforce_icu_stay_window,
        )
        df_labs_agg = extract_labs_full_admission(
            mimic_root=mimic_root,
            target_hadm_ids=target_hadm_ids,
            hadm_window=df_history[["hadm_id", "admittime", "dischtime"]],
            enforce_admission_window=enforce_admission_window,
            lab_profile=lab_profile,
        )

        print("\n🔹 Extracting notes (full-admission)...")
        if enforce_admission_window:
            hadm_window = df_history[["hadm_id", "admittime", "dischtime"]].drop_duplicates().copy()
            start_map = hadm_window.set_index("hadm_id")["admittime"]
            end_map = hadm_window.set_index("hadm_id")["dischtime"]
        else:
            start_map = None
            end_map = None

    df_icd = extract_icd_codes(mimic_root=mimic_root, target_hadm_ids=target_hadm_ids)

    if not disable_note_extraction:
        df_notes = extract_notes(
            note_root=note_root,
            hadm_set=target_hadm_ids,
            include_radiology_notes=include_radiology_notes,
            include_discharge_notes=include_discharge_notes,
            max_note_chars=note_max_chars,
            chunksize=note_chunksize,
            start_map=start_map,
            end_map=end_map,
        )
    else:
        df_notes = pd.DataFrame(columns=["hadm_id", "note_text"])

    if df_notes.empty:
        df_notes = load_legacy_notes(legacy_note_file, target_hadm_ids)
        if df_notes.empty:
            print("   -> No notes available after filters. note_text will be NaN.")

    merge_and_finalize_visit_dataset(
        mimic_root=mimic_root,
        df_history=df_history,
        df_icd=df_icd,
        df_vitals_agg=df_vitals_agg,
        df_labs_agg=df_labs_agg,
        df_notes=df_notes,
        golden_targets=golden_targets,
        output_file=output_file,
    )
    gc.collect()


# ==========================================
# Sequence tensor build
# ==========================================
def build_sequence_dataset(
    *,
    input_csv: Path,
    mimic_root: Path,
    output_dir: Path,
    max_len: int,
    top_k_icd: int,
    min_total_visits: int,
    drop_no_history: int,
    add_missing_indicators: int,
    filtered_csv_out: Path | None,
    variant_name: str,
    time_window_mode: str,
):
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n🔹 Loading visit-level data: {input_csv}")
    df = pd.read_csv(input_csv)
    df["admittime"] = pd.to_datetime(df["admittime"], errors="coerce")
    df = canonicalize_note_column(df)

    label_source = "golden"
    if "stroke_label" in df.columns:
        df["stroke_label"] = pd.to_numeric(df["stroke_label"], errors="coerce")
        df["is_target"] = df["stroke_label"].notna().astype(int)
    else:
        df["is_target"] = 0

    if int(df["is_target"].sum()) == 0:
        label_source = "icd_derived"
        diag_path = get_db_path(mimic_root, "hosp", "diagnoses_icd")
        print(f"🔹 Reading diagnoses from: {diag_path}")
        labels_df = build_labels_from_diagnoses(diag_path, df["hadm_id"].unique())
        df = df.drop(columns=["stroke_label"], errors="ignore")
        df = df.merge(labels_df, on="hadm_id", how="left")
        df["stroke_label"] = pd.to_numeric(df["stroke_label"], errors="coerce")
        df["is_target"] = df["stroke_label"].notna().astype(int)
        print(f"   ICD-derived labeled visits: {int(df['is_target'].sum())}")
    else:
        print(f"🔹 Using golden targets from visit CSV: {int(df['is_target'].sum())} labeled target visits")

    if int(min_total_visits) > 1:
        visit_counts = df.groupby("subject_id").size()
        eligible_subjects = visit_counts[visit_counts >= int(min_total_visits)].index
        before_filter = len(df)
        before_patients = df["subject_id"].nunique()
        df = df[df["subject_id"].isin(eligible_subjects)].copy()
        print(
            f"🔹 Applied min_total_visits >= {min_total_visits}: "
            f"patients {before_patients} -> {df['subject_id'].nunique()}, "
            f"visits {before_filter} -> {len(df)}"
        )

    df.sort_values(["subject_id", "admittime", "hadm_id"], inplace=True)
    df["_prev_tmp"] = df.groupby("subject_id").cumcount()
    drop_no_history_flag = int(drop_no_history) == 1
    target_mask_preview = df["is_target"].to_numpy().astype(bool)
    if drop_no_history_flag:
        keep_target_mask_preview = target_mask_preview & (df["_prev_tmp"].to_numpy() > 0)
        print(
            "🔹 Enabled trajectory-only targets (prev_visits > 0): "
            f"target visits {int(target_mask_preview.sum())} -> {int(keep_target_mask_preview.sum())} "
            "(history context still built from full visits)"
        )
    else:
        keep_target_mask_preview = target_mask_preview
    df.drop(columns=["_prev_tmp"], inplace=True)

    if filtered_csv_out is not None:
        filtered_csv_out.parent.mkdir(parents=True, exist_ok=True)
        df_preview = df.loc[keep_target_mask_preview].copy()
        df_preview.sort_values(["subject_id", "admittime", "hadm_id"]).to_csv(
            filtered_csv_out, index=False
        )
        print(f"✅ Saved target-level filtered CSV: {filtered_csv_out}")

    df.sort_values(["subject_id", "admittime", "hadm_id"], inplace=True)
    df.reset_index(drop=True, inplace=True)
    df["idx"] = np.arange(len(df))
    df["delta_days"] = (
        df.groupby("subject_id")["admittime"].diff().dt.total_seconds().div(86400).fillna(0)
    )
    df["prev_visits"] = df.groupby("subject_id").cumcount()
    df["has_history"] = (df["prev_visits"] > 0).astype(int)

    static_cat = ["gender", "race"]
    static_num = ["age", "prev_visits", "has_history"]
    df_static_cat = pd.get_dummies(df[static_cat].fillna("UNKNOWN"), prefix=static_cat)
    df_static_num = df[static_num].fillna(0)
    X_static = pd.concat([df_static_num, df_static_cat], axis=1).to_numpy(np.float32)
    static_feature_names = list(df_static_num.columns) + list(df_static_cat.columns)

    exclude_cols = {
        "subject_id",
        "hadm_id",
        "admittime",
        "icd_codes",
        "note_text",
        "clinical_text",
        "rad_text",
        "stroke_label",
        "is_target",
        "idx",
        "gender",
        "race",
        "age",
        "prev_visits",
        "has_history",
    }
    num_cols = [
        c for c in df.columns if c not in exclude_cols and pd.api.types.is_numeric_dtype(df[c])
    ]
    dyn_cat_cols = [
        c
        for c in df.columns
        if c not in exclude_cols and not pd.api.types.is_numeric_dtype(df[c])
    ]

    df_num_raw = df[num_cols].copy()
    missing_feature_names = []
    if int(add_missing_indicators) == 1 and num_cols:
        miss_cols = [c for c in num_cols if df_num_raw[c].isna().any()]
        if miss_cols:
            df_missing = df_num_raw[miss_cols].isna().astype(np.float32)
            df_missing.columns = [f"{c}__missing" for c in miss_cols]
            missing_feature_names = list(df_missing.columns)
        else:
            df_missing = pd.DataFrame(index=df.index)
    else:
        df_missing = pd.DataFrame(index=df.index)
    df_num = df_num_raw.fillna(0)

    if dyn_cat_cols:
        df_dyn_cat = pd.get_dummies(df[dyn_cat_cols].fillna("UNKNOWN").astype(str), prefix=dyn_cat_cols)
        dyn_cat_feature_names = list(df_dyn_cat.columns)
    else:
        df_dyn_cat = pd.DataFrame(index=df.index)
        dyn_cat_feature_names = []

    icd_vocab = build_icd_vocab(df["icd_codes"], int(top_k_icd))
    X_icd = build_icd_matrix(df["icd_codes"], icd_vocab)

    x_dyn_parts = [df_num.to_numpy(np.float32)]
    dyn_feature_names = list(num_cols)
    if dyn_cat_feature_names:
        x_dyn_parts.append(df_dyn_cat.to_numpy(np.float32))
        dyn_feature_names.extend(dyn_cat_feature_names)
    if missing_feature_names:
        x_dyn_parts.append(df_missing.to_numpy(np.float32))
        dyn_feature_names.extend(missing_feature_names)
    x_dyn_parts.append(X_icd)
    dyn_feature_names.extend([f"ICD_{k}" for k in icd_vocab.keys()])
    X_dyn = np.concatenate(x_dyn_parts, axis=1)

    max_len = int(max_len)
    X_seq = np.zeros((len(df), max_len, X_dyn.shape[1]), dtype=np.float32)
    lengths = np.zeros((len(df),), dtype=np.int64)

    for _, grp in df.groupby("subject_id"):
        idxs = grp["idx"].tolist()
        for i, cur_idx in enumerate(idxs):
            hist = idxs[:i]
            if len(hist) == 0:
                lengths[cur_idx] = 1
                X_seq[cur_idx, 0, :] = 0.0
                continue
            if len(hist) > max_len:
                hist = hist[-max_len:]
            seq = X_dyn[hist]
            L = len(seq)
            X_seq[cur_idx, :L, :] = seq
            lengths[cur_idx] = L

    y_full = df["stroke_label"].fillna(-1).astype(np.int64).to_numpy()
    subject_ids = df["subject_id"].to_numpy(np.int64)
    hadm_ids = df["hadm_id"].to_numpy(np.int64)
    keep_target_mask = df["is_target"].to_numpy().astype(bool)
    if drop_no_history_flag:
        keep_target_mask = keep_target_mask & (df["prev_visits"].to_numpy() > 0)

    if int(keep_target_mask.sum()) == 0:
        raise ValueError("No target visits remain after applying target mask and drop_no_history filters.")

    X_seq = X_seq[keep_target_mask]
    X_static = X_static[keep_target_mask]
    lengths = lengths[keep_target_mask]
    y = y_full[keep_target_mask]
    subject_ids = subject_ids[keep_target_mask]
    hadm_ids = hadm_ids[keep_target_mask]

    npz_path = output_dir / "sequence_data.npz"
    np.savez_compressed(
        npz_path,
        X_seq=X_seq,
        X_static=X_static,
        lengths=lengths,
        y=y,
        subject_id=subject_ids,
        hadm_id=hadm_ids,
    )

    feature_meta = {
        "dyn_feature_names": dyn_feature_names,
        "static_feature_names": static_feature_names,
        "time_feature_name": "delta_days",
        "variant_name": variant_name,
        "time_window_mode": time_window_mode,
        "drop_no_history": int(drop_no_history),
        "min_total_visits": int(min_total_visits),
        "add_missing_indicators": int(add_missing_indicators),
        "label_source": label_source,
    }
    with open(output_dir / "sequence_feature_names.json", "w") as f:
        json.dump(feature_meta, f, indent=2)

    meta_df = df.loc[keep_target_mask, ["subject_id", "hadm_id", "admittime", "stroke_label", "prev_visits", "delta_days"]].copy()
    meta_df.reset_index(drop=True, inplace=True)
    meta_df.insert(0, "idx", np.arange(len(meta_df), dtype=np.int64))
    meta_df.to_csv(output_dir / "sequence_meta.csv", index=False)

    feature_meta_legacy = {
        "dynamic_features": dyn_feature_names,
        "static_features": static_feature_names,
        "icd_vocab": icd_vocab,
        "max_len": int(max_len),
        "variant_name": variant_name,
        "time_window_mode": time_window_mode,
        "drop_no_history": int(drop_no_history),
        "min_total_visits": int(min_total_visits),
        "add_missing_indicators": int(add_missing_indicators),
        "label_source": label_source,
        "input_csv": str(input_csv),
        "mimic_root": str(mimic_root),
    }
    with open(output_dir / "feature_meta.json", "w") as f:
        json.dump(feature_meta_legacy, f, indent=2)

    dist = meta_df["stroke_label"].value_counts().sort_index()
    print("📊 Label distribution after filters:")
    for cls, cnt in dist.items():
        print(f"   Class {int(cls)}: {cnt}")
    print(
        f"✅ Saved sequence dataset to: {output_dir} | targets={len(meta_df)} | "
        f"history-backed targets={(meta_df['prev_visits'] > 0).sum()}"
    )


# ==========================================
# Variant orchestration
# ==========================================
def variant_name_from_spec(spec: VariantSpec) -> str:
    if spec.time_window_mode == "early24" and spec.drop_no_history == 0:
        return "early24"
    if spec.time_window_mode == "early24" and spec.drop_no_history == 1:
        return "early24_drop_no_history"
    if spec.time_window_mode == "full_admission" and spec.drop_no_history == 0:
        return "full_admission"
    return "full_admission_drop_no_history"


def default_outputs_for_spec(spec: VariantSpec) -> tuple[Path, Path, Path | None]:
    if spec.time_window_mode == "early24":
        visit_csv = Path("data/stroke_sequential_full_features.csv")
        if spec.drop_no_history == 0:
            seq_dir = Path("data/sequence")
            filtered_csv = None
        else:
            seq_dir = Path("data/sequence_drop_no_history")
            filtered_csv = Path("data/stroke_sequential_full_features_drop_no_history.csv")
        return visit_csv, seq_dir, filtered_csv

    visit_csv = Path("data/stroke_sequential_full_features_full_admission.csv")
    if spec.drop_no_history == 0:
        seq_dir = Path("data/sequence_full_admission")
        filtered_csv = None
    else:
        seq_dir = Path("data/sequence_full_admission_drop_no_history")
        filtered_csv = Path("data/stroke_sequential_full_features_full_admission_drop_no_history.csv")
    return visit_csv, seq_dir, filtered_csv


def build_variant_plan(build_all_variants: int, time_window_mode: str, drop_no_history: int):
    if int(build_all_variants) == 1:
        specs = [
            VariantSpec(name="early24", time_window_mode="early24", drop_no_history=0),
            VariantSpec(name="early24_drop_no_history", time_window_mode="early24", drop_no_history=1),
            VariantSpec(name="full_admission", time_window_mode="full_admission", drop_no_history=0),
            VariantSpec(
                name="full_admission_drop_no_history",
                time_window_mode="full_admission",
                drop_no_history=1,
            ),
        ]
        return specs

    spec = VariantSpec(
        name=(
            "early24_drop_no_history"
            if (time_window_mode == "early24" and int(drop_no_history) == 1)
            else (
                "full_admission_drop_no_history"
                if (time_window_mode == "full_admission" and int(drop_no_history) == 1)
                else time_window_mode
            )
        ),
        time_window_mode=time_window_mode,
        drop_no_history=int(drop_no_history),
    )
    return [spec]


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Unified sequence-data builder: extract visit-level features + build sequence tensors "
            "for early24/full_admission and drop_no_history variants."
        )
    )

    # Variant controls.
    parser.add_argument("--build_all_variants", type=int, choices=[0, 1], default=0)
    parser.add_argument("--time_window_mode", choices=["early24", "full_admission"], default="early24")
    parser.add_argument("--drop_no_history", type=int, choices=[0, 1], default=0)
    parser.add_argument(
        "--min_total_visits",
        type=int,
        default=1,
        help="Patient-level filter before sequence build. Keep subjects with total visits >= this number.",
    )

    # Common paths.
    parser.add_argument("--mimic_root", type=str, default=str(DEFAULT_MIMIC_ROOT))
    parser.add_argument("--note_root", type=str, default=str(DEFAULT_NOTE_ROOT))
    parser.add_argument("--golden_file", type=str, default=str(DEFAULT_GOLDEN_FILE))
    parser.add_argument("--legacy_note_file", type=str, default=str(DEFAULT_LEGACY_NOTE_FILE))
    parser.add_argument(
        "--target_stroke_only",
        type=int,
        choices=[0, 1],
        default=0,
        help="0 = use all subjects in stroke_multimodal_golden.csv (recommended). 1 = only subjects with stroke labels in golden.",
    )
    parser.add_argument(
        "--lab_profile",
        type=str,
        choices=sorted(LAB_PROFILES.keys()),
        default="stroke_core",
        help="Stroke-oriented lab panel for visit-level extraction.",
    )

    # Extraction options.
    parser.add_argument("--note_hours", type=int, default=24)
    parser.add_argument("--cap_note_by_dischtime", type=int, choices=[0, 1], default=1)
    parser.add_argument("--include_radiology_notes", type=int, choices=[0, 1], default=1)
    parser.add_argument(
        "--include_discharge_notes",
        type=int,
        choices=[-1, 0, 1],
        default=-1,
        help=(
            "-1 means auto by mode: early24->0, full_admission->1. "
            "Set 0/1 to force explicit behavior."
        ),
    )
    parser.add_argument("--enforce_admission_window", type=int, choices=[0, 1], default=1)
    parser.add_argument("--enforce_icu_stay_window", type=int, choices=[0, 1], default=1)
    parser.add_argument("--note_max_chars", type=int, default=24000)
    parser.add_argument("--note_chunksize", type=int, default=250000)
    parser.add_argument("--disable_note_extraction", type=int, choices=[0, 1], default=0)

    # Sequence build options.
    parser.add_argument("--max_len", type=int, default=20)
    parser.add_argument("--top_k_icd", type=int, default=200)
    parser.add_argument(
        "--add_missing_indicators",
        type=int,
        choices=[0, 1],
        default=1,
        help="Add per-feature missingness flags for sparse numeric visit features.",
    )

    # Optional output override for single variant mode.
    parser.add_argument("--output_visit_csv", type=str, default="")
    parser.add_argument("--output_sequence_dir", type=str, default="")
    parser.add_argument("--output_filtered_visit_csv", type=str, default="")

    return parser.parse_args()


def main():
    args = parse_args()
    mimic_root = Path(args.mimic_root)
    note_root = Path(args.note_root)
    golden_file = Path(args.golden_file)
    legacy_note_file = Path(args.legacy_note_file)

    specs = build_variant_plan(
        build_all_variants=int(args.build_all_variants),
        time_window_mode=args.time_window_mode,
        drop_no_history=int(args.drop_no_history),
    )

    print("🔹 Variant plan:")
    for spec in specs:
        print(f"   - {spec.name} (time_window_mode={spec.time_window_mode}, drop_no_history={spec.drop_no_history})")

    if int(args.build_all_variants) == 1 and (
        args.output_visit_csv or args.output_sequence_dir or args.output_filtered_visit_csv
    ):
        print(
            "⚠️ build_all_variants=1 ignores single-variant output overrides "
            "(--output_visit_csv / --output_sequence_dir / --output_filtered_visit_csv)."
        )

    extracted_csv_by_mode: dict[str, Path] = {}
    run_summary = []

    for spec in specs:
        default_visit_csv, default_seq_dir, default_filtered_csv = default_outputs_for_spec(spec)
        if int(args.build_all_variants) == 0:
            visit_csv = Path(args.output_visit_csv) if args.output_visit_csv else default_visit_csv
            seq_dir = Path(args.output_sequence_dir) if args.output_sequence_dir else default_seq_dir
            filtered_csv = (
                Path(args.output_filtered_visit_csv)
                if args.output_filtered_visit_csv
                else default_filtered_csv
            )
        else:
            visit_csv = default_visit_csv
            seq_dir = default_seq_dir
            filtered_csv = default_filtered_csv

        if spec.time_window_mode not in extracted_csv_by_mode:
            include_discharge = (
                0
                if (int(args.include_discharge_notes) == -1 and spec.time_window_mode == "early24")
                else (
                    1
                    if (int(args.include_discharge_notes) == -1 and spec.time_window_mode == "full_admission")
                    else int(args.include_discharge_notes)
                )
            )

            print(f"\n================ EXTRACT [{spec.time_window_mode}] ================")
            build_visit_level_dataset(
                mimic_root=mimic_root,
                note_root=note_root,
                golden_file=golden_file,
                legacy_note_file=legacy_note_file,
                output_file=visit_csv,
                time_window_mode=spec.time_window_mode,
                target_stroke_only=bool(int(args.target_stroke_only)),
                lab_profile=str(args.lab_profile),
                note_hours=int(args.note_hours),
                cap_note_by_dischtime=bool(int(args.cap_note_by_dischtime)),
                include_radiology_notes=bool(int(args.include_radiology_notes)),
                include_discharge_notes=bool(include_discharge),
                enforce_admission_window=bool(int(args.enforce_admission_window)),
                enforce_icu_stay_window=bool(int(args.enforce_icu_stay_window)),
                note_max_chars=int(args.note_max_chars),
                note_chunksize=int(args.note_chunksize),
                disable_note_extraction=bool(int(args.disable_note_extraction)),
            )
            extracted_csv_by_mode[spec.time_window_mode] = visit_csv
        else:
            visit_csv = extracted_csv_by_mode[spec.time_window_mode]
            print(
                f"\n🔹 Reusing extracted CSV for mode={spec.time_window_mode}: {visit_csv}"
            )

        print(f"\n================ BUILD [{spec.name}] ================")
        build_sequence_dataset(
            input_csv=visit_csv,
            mimic_root=mimic_root,
            output_dir=seq_dir,
            max_len=int(args.max_len),
            top_k_icd=int(args.top_k_icd),
            min_total_visits=int(args.min_total_visits),
            drop_no_history=int(spec.drop_no_history),
            add_missing_indicators=int(args.add_missing_indicators),
            filtered_csv_out=filtered_csv,
            variant_name=variant_name_from_spec(spec),
            time_window_mode=spec.time_window_mode,
        )
        run_summary.append(
            {
                "variant": spec.name,
                "visit_csv": str(visit_csv),
                "sequence_dir": str(seq_dir),
                "filtered_csv": "" if filtered_csv is None else str(filtered_csv),
            }
        )

    print("\n✅ All requested variant builds completed.")
    print("📌 Output summary:")
    for row in run_summary:
        print(
            f"   - {row['variant']}: visit_csv={row['visit_csv']} | "
            f"sequence_dir={row['sequence_dir']} | filtered_csv={row['filtered_csv'] or 'N/A'}"
        )


if __name__ == "__main__":
    main()
