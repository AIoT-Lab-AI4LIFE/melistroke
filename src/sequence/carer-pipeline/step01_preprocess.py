"""
Step 01 — Preprocess MIMIC-III

Single script that does everything sequentially:
  1. Read raw CSVs (ADMISSIONS, PATIENTS, DIAGNOSES_ICD, LABEVENTS,
     D_LABITEMS, D_ICD_DIAGNOSES, NOTEEVENTS)
  2. Group by patient → visit sequences, filter to >= min_visits
  3. Process labs: clip outliers, compute z-scores, flag low/normal/high
  4. Verbalize every modality per CARER paper rules
  5. Split last visit as label, build ICD vocab
  6. Split patients 70/10/20 (Chet-style, by patient ID, fixed seed)

Outputs (all in <output_dir>/):
  patients.jsonl        – full dataset, one JSON object per line
  icd9_vocab.json       – code→index mapping
  lab_stats.json        – per-lab-item mean/std/median
  split.json            – {train: [...], val: [...], test: [...]} patient IDs
  train.jsonl / val.jsonl / test.jsonl – per-split copies

Data schema per patient in patients.jsonl:
{
  "patient_id": int,
  "input_visits": [              # all visits except the last one
    {
      "visit_id": int,
      "admit_time": "YYYY-MM-DD",
      "discharge_time": "YYYY-MM-DD",
      "icd9_codes": ["428.0", ...],
      "icd9_names": ["Congestive heart failure", ...],
      "lab_values": [
        {"name": "creatinine", "value": 1.4, "z_value": 0.82,
         "unit": "mg/dL", "flag": "high",
         "verbalized": "high creatinine, 1.4 mg/dL"}
      ],
      "demographics": {"age": 72, "gender": "M", "race": "WHITE"},
      "clinical_notes": "...",
      "verbalized_query": "Demographics: age 72, gender male, ..."
    }
  ],
  "label_visit": { ... same schema ... },
  "labels": {
    "heart_failure": 0 or 1,
    "diagnosis_codes": ["428.0", ...],
    "diagnosis_indices": [12, 45, ...]
  }
}
"""

import os
import json
import argparse
from collections import Counter, defaultdict
from datetime import datetime

import numpy as np
import pandas as pd
import yaml
from tqdm import tqdm


# ======================================================================
# Helpers
# ======================================================================

def read_csv(raw_dir: str, filename: str) -> pd.DataFrame:
    path = os.path.join(raw_dir, filename)
    if os.path.exists(path):
        return pd.read_csv(path, low_memory=False)
    gz = path + ".gz"
    if os.path.exists(gz):
        return pd.read_csv(gz, compression="gzip", low_memory=False)
    raise FileNotFoundError(f"Cannot find {filename} (or .gz) in {raw_dir}")


def compute_age(dob, admit_time) -> int:
    age = admit_time.year - dob.year
    if (admit_time.month, admit_time.day) < (dob.month, dob.day):
        age -= 1
    return min(max(age, 0), 90)  # MIMIC-III caps at 89; we use 90 sentinel


def flag_value(val: float, low: float, high: float) -> str:
    if val < low:
        return "low"
    if val > high:
        return "high"
    return "normal"


# P0-2: Normalize raw MIMIC-III ETHNICITY strings to 5 standard categories.
# MIMIC-III has 40+ free-text variants (e.g. "WHITE - RUSSIAN", "WHITE - OTHER
# EUROPEAN", "HISPANIC/LATINO - PUERTO RICAN") that fragment the race one-hot
# into near-useless singletons. Map to a stable 5-category vocabulary.
_ETHNICITY_MAP = {
    # White variants
    "WHITE":                          "WHITE",
    "WHITE - RUSSIAN":                "WHITE",
    "WHITE - OTHER EUROPEAN":         "WHITE",
    "WHITE - EASTERN EUROPEAN":       "WHITE",
    "WHITE - BRAZILIAN":              "WHITE",
    "PORTUGUESE":                     "WHITE",
    # Black / African-American variants
    "BLACK/AFRICAN AMERICAN":         "BLACK",
    "BLACK/AFRICAN":                  "BLACK",
    "BLACK/CAPE VERDEAN":             "BLACK",
    "BLACK/HAITIAN":                  "BLACK",
    # Hispanic / Latino variants
    "HISPANIC OR LATINO":             "HISPANIC",
    "HISPANIC/LATINO - PUERTO RICAN": "HISPANIC",
    "HISPANIC/LATINO - DOMINICAN":    "HISPANIC",
    "HISPANIC/LATINO - GUATEMALAN":   "HISPANIC",
    "HISPANIC/LATINO - CUBAN":        "HISPANIC",
    "HISPANIC/LATINO - SALVADORAN":   "HISPANIC",
    "HISPANIC/LATINO - CENTRAL AMERICAN (OTHER)": "HISPANIC",
    "HISPANIC/LATINO - COLOMBIAN":    "HISPANIC",
    "HISPANIC/LATINO - HONDURAN":     "HISPANIC",
    "HISPANIC/LATINO - MEXICAN":      "HISPANIC",
    # Asian variants
    "ASIAN":                          "ASIAN",
    "ASIAN - CHINESE":                "ASIAN",
    "ASIAN - VIETNAMESE":             "ASIAN",
    "ASIAN - FILIPINO":               "ASIAN",
    "ASIAN - CAMBODIAN":              "ASIAN",
    "ASIAN - OTHER":                  "ASIAN",
    "ASIAN - KOREAN":                 "ASIAN",
    "ASIAN - JAPANESE":               "ASIAN",
    "ASIAN - THAI":                   "ASIAN",
    "MIDDLE EASTERN":                 "ASIAN",
    # Other / Unknown
    "UNKNOWN/NOT SPECIFIED":          "UNKNOWN",
    "UNABLE TO OBTAIN":               "UNKNOWN",
    "PATIENT DECLINED TO ANSWER":     "UNKNOWN",
    "OTHER":                          "OTHER",
    "MULTI RACE ETHNICITY":           "OTHER",
    "AMERICAN INDIAN/ALASKA NATIVE":  "OTHER",
    "NATIVE HAWAIIAN OR OTHER PACIFIC ISLANDER": "OTHER",
}

def normalize_ethnicity(raw: str) -> str:
    """Map a raw MIMIC-III ETHNICITY string to one of 5 standard categories."""
    key = str(raw).strip().upper()
    return _ETHNICITY_MAP.get(key, "OTHER")


def verbalize_lab(name: str, value: float, unit: str, flag: str) -> str:
    readable = name.replace("_", " ")
    return f"{flag} {readable}, {value:.1f} {unit}".strip()


def verbalize_demographics(d: dict) -> str:
    parts = []
    if "age" in d:
        parts.append(f"age: {d['age']}")
    if "gender" in d:
        parts.append(f"gender: {'male' if d['gender'] == 'M' else 'female'}")
    if "race" in d:
        parts.append(f"race: {d['race'].lower()}")
    return ", ".join(parts)


def verbalize_visit(visit: dict) -> str:
    """Build the full verbalized query Q = QD + QI + QV for one visit."""
    sections = []

    # Demographics
    qd = verbalize_demographics(visit.get("demographics", {}))
    if qd:
        sections.append(f"Demographics: {qd}.")

    # ICD codes
    codes, names = visit.get("icd9_codes", []), visit.get("icd9_names", [])
    if codes:
        entries = [f"{n} ({c})" for c, n in zip(codes, names)]
        sections.append("Diagnosed conditions: " + "; ".join(entries) + ".")

    # Lab values
    labs = visit.get("lab_values", [])
    verb_labs = [l["verbalized"] for l in labs if l.get("verbalized")]
    if verb_labs:
        sections.append("Lab results: " + "; ".join(verb_labs) + ".")

    return " ".join(sections)


# ======================================================================
# Main
# ======================================================================

def main():
    parser = argparse.ArgumentParser(description="Preprocess MIMIC-III for CARER")
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    raw_dir = cfg["paths"]["mimic3_raw"]
    out_dir = cfg["paths"]["output"]
    os.makedirs(out_dir, exist_ok=True)

    prep = cfg["preprocess"]
    min_visits = prep["min_visits"]
    max_icd = prep["max_icd_per_visit"]
    max_note = prep["max_note_length"]

    lab_item_cfg = {item["itemid"]: item for item in prep["lab_items"]}
    lab_item_ids = list(lab_item_cfg.keys())
    bounds = prep.get("plausible_bounds", {})

    # ------------------------------------------------------------------
    # 1. Read raw tables
    # ------------------------------------------------------------------
    print("Reading MIMIC-III CSVs...")
    admissions = read_csv(raw_dir, "ADMISSIONS.csv")
    patients   = read_csv(raw_dir, "PATIENTS.csv")
    diagnoses  = read_csv(raw_dir, "DIAGNOSES_ICD.csv")
    d_icd      = read_csv(raw_dir, "D_ICD_DIAGNOSES.csv")
    labs_raw   = read_csv(raw_dir, "LABEVENTS.csv")
    notes_raw  = read_csv(raw_dir, "NOTEEVENTS.csv")

    # ICD-9 lookup
    icd_lookup = {}
    for _, r in d_icd.iterrows():
        icd_lookup[str(r["ICD9_CODE"]).strip()] = str(
            r.get("LONG_TITLE", r.get("SHORT_TITLE", r["ICD9_CODE"])))

    # Clean admissions
    admissions = admissions[["SUBJECT_ID", "HADM_ID", "ADMITTIME",
                             "DISCHTIME", "ETHNICITY"]].copy()
    admissions["ADMITTIME"] = pd.to_datetime(admissions["ADMITTIME"])
    admissions["DISCHTIME"] = pd.to_datetime(admissions["DISCHTIME"], errors="coerce")

    patients = patients[["SUBJECT_ID", "GENDER", "DOB"]].copy()
    patients["DOB"] = pd.to_datetime(patients["DOB"])

    # Merge demographics
    merged = admissions.merge(patients, on="SUBJECT_ID", how="left")

    # Clean diagnoses
    diagnoses = diagnoses[["SUBJECT_ID", "HADM_ID", "ICD9_CODE"]].dropna(subset=["ICD9_CODE"])
    diagnoses["ICD9_CODE"] = diagnoses["ICD9_CODE"].astype(str).str.strip()

    # Filter labs to our item set — keep CHARTTIME for intra-visit ordering
    lab_cols = ["SUBJECT_ID", "HADM_ID", "ITEMID", "CHARTTIME", "VALUENUM", "VALUEUOM"]
    labs_raw = labs_raw[[c for c in lab_cols if c in labs_raw.columns]].copy()
    labs_raw = labs_raw[labs_raw["ITEMID"].isin(lab_item_ids)]
    labs_raw = labs_raw.dropna(subset=["HADM_ID", "VALUENUM"])
    labs_raw["HADM_ID"] = labs_raw["HADM_ID"].astype(int)
    if "CHARTTIME" in labs_raw.columns:
        labs_raw["CHARTTIME"] = pd.to_datetime(labs_raw["CHARTTIME"], errors="coerce")

    # Keep relevant note categories.
    # P2 FIX: strip whitespace from CATEGORY before filtering — MIMIC-III
    # stores "Physician " with a trailing space which is fragile across versions.
    notes_raw["CATEGORY"] = notes_raw["CATEGORY"].str.strip()
    keep_cats = ["Discharge summary", "Nursing", "Nursing/other",
                 "Physician", "Radiology", "ECG"]
    notes_raw = notes_raw[notes_raw["CATEGORY"].isin(keep_cats)].copy()
    notes_raw = notes_raw[["SUBJECT_ID", "HADM_ID", "TEXT"]].dropna(subset=["HADM_ID", "TEXT"])
    notes_raw["HADM_ID"] = notes_raw["HADM_ID"].astype(int)

    # ------------------------------------------------------------------
    # 2. Group by patient → visits
    # ------------------------------------------------------------------
    # P1-4 FIX: fully vectorized — no iterrows() on the merged table.
    #   • AGE computed via vectorized Series arithmetic with NaT guard.
    #   • ETHNICITY_NORM via .map() + fillna (faster than .apply()).
    #   • patient_visits built with a single dict-of-lists comprehension
    #     over the pre-sorted DataFrame.
    # P0-2 FIX: normalize raw MIMIC-III ETHNICITY strings before storing.
    # P3-LOW FIX: sort by (admit_time, hadm_id) for determinism.
    print("Grouping by patient...")

    # Vectorized age: years between DOB and ADMITTIME, capped at [0, 90].
    # Rows with NaT DOB (some neonate / edge-case records) get age=0.
    valid_dob = merged["DOB"].notna() & merged["ADMITTIME"].notna()
    raw_age = (
        (merged["ADMITTIME"] - merged["DOB"]).dt.days / 365.25
    ).where(valid_dob, other=0).clip(0, 90).astype(int)
    merged["AGE"] = raw_age

    merged["ETHNICITY_NORM"] = (
        merged["ETHNICITY"]
        .str.strip()
        .str.upper()
        .map(_ETHNICITY_MAP)
        .fillna("OTHER")
    )

    # Sort once so patient_visits lists are already in temporal order.
    merged_sorted = merged.sort_values(["SUBJECT_ID", "ADMITTIME", "HADM_ID"])

    patient_visits = defaultdict(list)
    for row in merged_sorted.itertuples(index=False):
        # itertuples is ~10× faster than iterrows and avoids Series overhead.
        patient_visits[int(row.SUBJECT_ID)].append({
            "hadm_id":        int(row.HADM_ID),
            "admit_time":     row.ADMITTIME,
            "discharge_time": row.DISCHTIME,
            "age":            int(row.AGE),
            "gender":         row.GENDER,
            "ethnicity":      row.ETHNICITY_NORM,
        })

    eligible = {p for p, v in patient_visits.items() if len(v) >= min_visits}
    print(f"  {len(eligible)} patients with >= {min_visits} visits")

    # Index diagnoses — vectorized groupby instead of iterrows on ~651K rows.
    diagnoses_eligible = diagnoses[diagnoses["SUBJECT_ID"].isin(eligible)]
    diag_idx = defaultdict(list)
    for (pid, hadm), grp in diagnoses_eligible.groupby(["SUBJECT_ID", "HADM_ID"])["ICD9_CODE"]:
        diag_idx[(int(pid), int(hadm))] = list(grp)

    # Index labs — aggregate multiple measurements per (patient, visit, lab)
    # using median (robust to outliers in irregular time series).
    # P1-3 FIX: replaced Python-level iterrows() over ~27M rows (3–8 hrs) with
    # vectorized pandas groupby (minutes). Filter to eligible patients and target
    # ITEMIDs before groupby, then compute median in one vectorized pass.
    labs_eligible = labs_raw[labs_raw["SUBJECT_ID"].isin(eligible)].copy()
    if len(labs_eligible) > 0:
        agg = (
            labs_eligible
            .groupby(["SUBJECT_ID", "HADM_ID", "ITEMID"])["VALUENUM"]
            .agg(["median", "count"])
            .reset_index()
        )
    else:
        agg = pd.DataFrame(columns=["SUBJECT_ID", "HADM_ID", "ITEMID", "median", "count"])

    lab_idx = defaultdict(list)
    for row in agg.itertuples(index=False):
        iid = int(row.ITEMID)
        if iid not in lab_item_cfg:
            continue
        lab_idx[(int(row.SUBJECT_ID), int(row.HADM_ID))].append({
            "name":           lab_item_cfg[iid]["name"],
            "value":          float(row.median),
            "unit":           lab_item_cfg[iid]["unit"],
            "low":            lab_item_cfg[iid]["low"],
            "high":           lab_item_cfg[iid]["high"],
            "n_measurements": int(row.count),
        })
    print(f"  Lab index: {len(lab_idx)} (patient, visit) pairs with lab data")

    # Index notes — vectorized groupby instead of iterrows on ~2M rows.
    notes_eligible = notes_raw[notes_raw["SUBJECT_ID"].isin(eligible)]
    note_idx = defaultdict(list)
    for (pid, hadm), grp in notes_eligible.groupby(["SUBJECT_ID", "HADM_ID"])["TEXT"]:
        note_idx[(int(pid), int(hadm))] = list(grp)

    # ------------------------------------------------------------------
    # 3. Determine train/val/test split FIRST (needed for P0-1 fix below)
    # ------------------------------------------------------------------
    # P0-1 FIX: we must know which patients are in the training set BEFORE
    # computing lab normalization statistics, so that test/val patients do not
    # contaminate the mean/std. Perform the random split now on eligible PIDs,
    # then restrict lab_stats computation to training PIDs only.
    print("Determining patient split (needed for leak-free lab normalization)...")
    sc   = cfg["split"]
    rng  = np.random.RandomState(sc["seed"])
    all_pids = np.array(sorted(eligible))
    rng.shuffle(all_pids)
    n_all   = len(all_pids)
    n_train = int(n_all * sc["train_ratio"])
    n_val   = int(n_all * sc["val_ratio"])
    train_pids = set(all_pids[:n_train].tolist())
    val_pids   = set(all_pids[n_train:n_train + n_val].tolist())
    test_pids  = set(all_pids[n_train + n_val:].tolist())
    print(f"  Split preview — train: {len(train_pids)}  val: {len(val_pids)}  test: {len(test_pids)}")

    # ------------------------------------------------------------------
    # 4. Compute lab statistics from TRAINING patients only
    # ------------------------------------------------------------------
    # P0-1 FIX: using all eligible patients would leak test-set lab values
    # into the mean/std, biasing z-scores and inflating reported test metrics.
    print("Computing lab statistics (train split only)...")
    lab_vals_train = defaultdict(list)
    for (pid, hadm), labs in lab_idx.items():
        if pid not in train_pids:
            continue
        for l in labs:
            name = l["name"]
            val  = l["value"]
            b = bounds.get(name)
            if b:
                val = float(np.clip(val, b[0], b[1]))
            lab_vals_train[name].append(val)

    lab_stats = {}
    for name, vals in lab_vals_train.items():
        arr = np.array(vals)
        lab_stats[name] = {
            "mean":   round(float(np.mean(arr)),   4),
            "std":    round(float(np.std(arr)),     4),
            "median": round(float(np.median(arr)), 4),
            "count":  len(arr),
        }

    with open(os.path.join(out_dir, "lab_stats.json"), "w") as f:
        json.dump(lab_stats, f, indent=2)
    print(f"  Lab stats computed from {len(train_pids)} training patients")

    # ------------------------------------------------------------------
    # 4. Assemble patient records with processed labs + verbalization
    # ------------------------------------------------------------------
    print("Building patient records...")
    all_records = []

    for pid in tqdm(sorted(eligible), desc="  patients"):
        visits_raw = patient_visits[pid]
        # P3-LOW FIX: tiebreak by hadm_id for deterministic ordering when
        # two admissions share the same ADMITTIME (happens in MIMIC-III).
        visits_raw.sort(key=lambda v: (v["admit_time"], v["hadm_id"]))

        visit_objs = []
        for v in visits_raw:
            hadm = v["hadm_id"]
            codes = diag_idx.get((pid, hadm), [])[:max_icd]
            names = [icd_lookup.get(c, c) for c in codes]

            # Process labs
            raw_labs = lab_idx.get((pid, hadm), [])
            processed_labs = []
            for l in raw_labs:
                val = l["value"]
                b = bounds.get(l["name"])
                if b:
                    val = float(np.clip(val, b[0], b[1]))
                st = lab_stats.get(l["name"], {})
                z = round((val - st["mean"]) / st["std"], 4) if st.get("std", 0) > 0 else 0.0
                fl = flag_value(val, l["low"], l["high"])
                processed_labs.append({
                    "name": l["name"],
                    "value": round(val, 4),
                    "z_value": z,
                    "unit": l["unit"],
                    "flag": fl,
                    "verbalized": verbalize_lab(l["name"], val, l["unit"], fl),
                })

            # P1-HIGH FIX: join all notes first, truncate concatenated result
            # once. Old code truncated each note individually before joining,
            # then truncated again — keeping only the opening words of the
            # first note for any visit with multiple notes.
            raw_notes = note_idx.get((pid, hadm), [])
            notes_text = (" ".join(raw_notes))[:max_note] if raw_notes else ""

            visit_obj = {
                "visit_id": hadm,
                "admit_time": v["admit_time"].strftime("%Y-%m-%d"),
                "discharge_time": v["discharge_time"].strftime("%Y-%m-%d")
                                  if pd.notna(v["discharge_time"]) else None,
                "icd9_codes": codes,
                "icd9_names": names,
                "lab_values": processed_labs,
                "demographics": {
                    "age": v["age"],
                    "gender": v["gender"],
                    "race": v["ethnicity"],   # already normalized in step 2
                },
                "clinical_notes": notes_text,
            }
            # Verbalize
            visit_obj["verbalized_query"] = verbalize_visit(visit_obj)
            visit_objs.append(visit_obj)

        all_records.append({"patient_id": pid, "visits": visit_objs})

    # ------------------------------------------------------------------
    # 6. Build ICD vocab + labels (last visit = target, rest = input)
    # ------------------------------------------------------------------
    # P2-7 FIX: build vocab only from input_visits (all except the last).
    # Old code counted codes across ALL visits including the label_visit, so
    # rare label codes that appear ≥5 times globally but never in input visits
    # were included in the vocab — creating a prediction target the model
    # could never have learned to predict during training.
    print("Building ICD vocabulary and labels...")
    code_counter = Counter()
    for rec in all_records:
        visits = rec["visits"]
        for v in visits[:-1]:       # input visits only, not the label visit
            for c in v["icd9_codes"]:
                code_counter[c] += 1

    icd_vocab = {code: i for i, (code, cnt) in
                 enumerate(code_counter.most_common()) if cnt >= 5}

    with open(os.path.join(out_dir, "icd9_vocab.json"), "w") as f:
        json.dump(icd_vocab, f, indent=2)
    print(f"  ICD vocab: {len(icd_vocab)} codes (built from input_visits only)")

    HEART_FAILURE_PREFIX = "428"
    final_records = []
    hf_pos = 0

    for rec in all_records:
        visits = rec["visits"]
        if len(visits) < 2:
            continue
        label_visit = visits[-1]
        input_visits = visits[:-1]

        hf = int(any(c.startswith(HEART_FAILURE_PREFIX)
                      for c in label_visit["icd9_codes"]))
        hf_pos += hf

        final_records.append({
            "patient_id": rec["patient_id"],
            "input_visits": input_visits,
            "label_visit": label_visit,
            "labels": {
                "heart_failure": hf,
                "diagnosis_codes": label_visit["icd9_codes"],
                "diagnosis_indices": [icd_vocab[c] for c in label_visit["icd9_codes"]
                                      if c in icd_vocab],
            },
        })

    print(f"  {len(final_records)} patients, "
          f"HF+: {hf_pos} ({100*hf_pos/len(final_records):.1f}%)")

    # Write full dataset
    full_path = os.path.join(out_dir, "patients.jsonl")
    with open(full_path, "w") as f:
        for r in final_records:
            f.write(json.dumps(r) + "\n")

    # ------------------------------------------------------------------
    # 7. Write train / val / test split files
    # ------------------------------------------------------------------
    # The actual split was determined in step 3 (before lab_stats) to prevent
    # leakage. Here we materialise it using final_records, which may be
    # slightly smaller than all_records after the len(visits) < 2 filter.
    #
    # FIX: removed the previous .get(..., "train") default. A patient whose
    # record was dropped by the len(visits)<2 filter is not in split_map at
    # all; using "train" as a silent fallback would have written ghost entries
    # to train.jsonl. Instead we look up explicitly and assert membership.
    print("Writing split files...")
    split_map = {}
    for pid in train_pids:
        split_map[pid] = "train"
    for pid in val_pids:
        split_map[pid] = "val"
    for pid in test_pids:
        split_map[pid] = "test"

    split_ids = {"train": [], "val": [], "test": []}
    for rec in final_records:
        pid = rec["patient_id"]
        s = split_map[pid]   # KeyError here means split_map is inconsistent — intentional
        split_ids[s].append(pid)

    with open(os.path.join(out_dir, "split.json"), "w") as f:
        json.dump(split_ids, f, indent=2)

    writers = {s: open(os.path.join(out_dir, f"{s}.jsonl"), "w")
               for s in ["train", "val", "test"]}
    for rec in final_records:
        s = split_map[rec["patient_id"]]
        writers[s].write(json.dumps(rec) + "\n")
    for w in writers.values():
        w.close()

    for s in ["train", "val", "test"]:
        print(f"  {s}: {len(split_ids[s])} patients")

    print(f"\nAll outputs written to {out_dir}/")


if __name__ == "__main__":
    main()
