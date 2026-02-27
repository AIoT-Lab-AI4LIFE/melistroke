import argparse
import json
from pathlib import Path
from collections import Counter, defaultdict

import numpy as np
import pandas as pd


def get_db_path(root_dir, module, table_name):
    csv_path = Path(root_dir) / module / f"{table_name}.csv"
    if csv_path.exists():
        return csv_path
    gz_path = Path(root_dir) / module / f"{table_name}.csv.gz"
    if gz_path.exists():
        return gz_path
    return gz_path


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


def build_labels_from_diagnoses(diag_path, hadm_ids, chunksize=1_000_000):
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


def main():
    parser = argparse.ArgumentParser(description="Build sequence dataset for LSTM baseline.")
    parser.add_argument("--input_csv", type=str, required=True)
    parser.add_argument("--mimic_root", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--max_len", type=int, default=20)
    parser.add_argument("--top_k_icd", type=int, default=200)
    args = parser.parse_args()

    input_path = Path(args.input_csv)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"🔹 Loading data: {input_path}")
    df = pd.read_csv(input_path)
    df["admittime"] = pd.to_datetime(df["admittime"])

    # Build labels from diagnoses_icd with ICD version
    diag_path = get_db_path(args.mimic_root, "hosp", "diagnoses_icd")
    print(f"🔹 Reading diagnoses from: {diag_path}")
    labels_df = build_labels_from_diagnoses(diag_path, df["hadm_id"].unique())

    df = df.merge(labels_df, on="hadm_id", how="left")
    before = len(df)
    df = df[~df["stroke_label"].isna()].copy()
    df["stroke_label"] = df["stroke_label"].astype(int)
    after = len(df)
    print(f"   Dropped {before - after} visits with I64-only labels.")

    # Sort by subject/time
    df.sort_values(["subject_id", "admittime"], inplace=True)
    df.reset_index(drop=True, inplace=True)
    df["idx"] = np.arange(len(df))

    # Compute delta days per visit
    df["delta_days"] = (
        df.groupby("subject_id")["admittime"].diff().dt.total_seconds().div(86400).fillna(0)
    )

    # Static features
    df["prev_visits"] = df.groupby("subject_id").cumcount()
    df["has_history"] = (df["prev_visits"] > 0).astype(int)

    static_cat = ["gender", "race"]
    static_num = ["age", "prev_visits", "has_history"]
    df_static_cat = pd.get_dummies(df[static_cat].fillna("UNKNOWN"), prefix=static_cat)
    df_static_num = df[static_num].fillna(0)
    X_static = pd.concat([df_static_num, df_static_cat], axis=1).to_numpy(np.float32)
    static_feature_names = list(df_static_num.columns) + list(df_static_cat.columns)

    # Dynamic numeric features (exclude static + ids/text/icd)
    exclude_cols = {
        "subject_id",
        "hadm_id",
        "admittime",
        "icd_codes",
        "clinical_text",
        "rad_text",
        "stroke_label",
        "idx",
        "gender",
        "race",
        "age",
        "prev_visits",
        "has_history",
    }
    num_cols = [
        c
        for c in df.columns
        if c not in exclude_cols and pd.api.types.is_numeric_dtype(df[c])
    ]

    df_num = df[num_cols].fillna(0)

    # ICD multi-hot
    icd_vocab = build_icd_vocab(df["icd_codes"], args.top_k_icd)
    X_icd = build_icd_matrix(df["icd_codes"], icd_vocab)

    # Combine dynamic features
    X_dyn = np.concatenate([df_num.to_numpy(np.float32), X_icd], axis=1)
    dyn_feature_names = num_cols + [f"ICD_{k}" for k in icd_vocab.keys()]

    # Build sequences (history-only)
    max_len = args.max_len
    X_seq = np.zeros((len(df), max_len, X_dyn.shape[1]), dtype=np.float32)
    lengths = np.zeros((len(df),), dtype=np.int64)

    for subject_id, grp in df.groupby("subject_id"):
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

    y = df["stroke_label"].to_numpy(np.int64)
    subject_ids = df["subject_id"].to_numpy(np.int64)
    hadm_ids = df["hadm_id"].to_numpy(np.int64)

    # Save outputs
    npz_path = out_dir / "sequence_data.npz"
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
    }
    meta_path = out_dir / "sequence_feature_names.json"
    with open(meta_path, "w") as f:
        json.dump(feature_meta, f, indent=2)
    print(f"✅ Saved feature meta: {meta_path}")
    print(f"✅ Saved dataset matrix: {npz_path}")

    meta_df = df[["idx", "subject_id", "hadm_id", "admittime", "stroke_label"]].copy()
    meta_path = out_dir / "sequence_meta.csv"
    meta_df.to_csv(meta_path, index=False)

    feature_meta = {
        "dynamic_features": dyn_feature_names,
        "static_features": static_feature_names,
        "icd_vocab": icd_vocab,
        "max_len": max_len,
        "input_csv": str(input_path),
        "mimic_root": str(args.mimic_root),
    }
    with open(out_dir / "feature_meta.json", "w") as f:
        json.dump(feature_meta, f, indent=2)

    dist = meta_df["stroke_label"].value_counts().sort_index()
    print("📊 Label distribution:")
    for cls, cnt in dist.items():
        print(f"   Class {cls}: {cnt}")


if __name__ == "__main__":
    main()
