import pandas as pd
import numpy as np
from pathlib import Path
import os
import gc
from tqdm.auto import tqdm

# ==========================================
# 1. CẤU HÌNH & CONSTANTS
# ==========================================
MIMIC_ROOT = Path("/mnt/disk1/aiotlab/hieupc/Stroke_prediction/dataset/mimic-iv")
GOLDEN_FILE = Path("/mnt/disk1/aiotlab/minhnn225043/Stroke/mimic-iv/data/stroke_multimodal_golden.csv")
OUTPUT_FILE = Path("/mnt/disk1/aiotlab/minhnn225043/Stroke/mimic-iv/data/stroke_sequential_full_features.csv")

# Danh sách ItemID (Mapping chuẩn MIMIC-IV)
VITAL_ITEMIDS = {
    220045: 'HeartRate',
    220179: 'NIBP_Systolic', 220180: 'NIBP_Diastolic',
    220050: 'ABP_Systolic',  220051: 'ABP_Diastolic',
    220277: 'SpO2',
    220739: 'GCS_Eye', 223900: 'GCS_Verbal', 223901: 'GCS_Motor'
}

# Mapping Lab items
LAB_ITEMS_SEARCH = {
    'Glucose': ['glucose'],
    'INR': ['inr'],
    'PT': ['pt'],
    'Hemoglobin': ['hemoglobin'],
    'Platelet': ['platelet'],
    'Troponin': ['troponin']
}

# ==========================================
# 2. HÀM HỖ TRỢ (PATH HANDLING & PROCESSING)
# ==========================================
def get_db_path(root_dir, module, table_name):
    """
    Tự động tìm file .csv hoặc .csv.gz
    Ví dụ: get_db_path(root, 'hosp', 'admissions')
    """
    # Ưu tiên tìm file .csv (đã giải nén)
    csv_path = root_dir / module / f"{table_name}.csv"
    if csv_path.exists():
        return csv_path
    
    # Nếu không có, tìm file .csv.gz
    gz_path = root_dir / module / f"{table_name}.csv.gz"
    if gz_path.exists():
        return gz_path
    
    # Nếu không thấy cả 2 -> Trả về gz mặc định (để báo lỗi sau)
    return gz_path

def get_lab_itemids():
    """Lấy danh sách ItemID cho Lab dựa trên tên"""
    # Tự động chọn path
    d_lab_path = get_db_path(MIMIC_ROOT, "hosp", "d_labitems")
    print(f"   -> Reading dictionary from: {d_lab_path}")
    
    d_lab = pd.read_csv(d_lab_path)
    item_map = {}
    for key, search_terms in LAB_ITEMS_SEARCH.items():
        mask = d_lab['label'].str.contains('|'.join(search_terms), case=False, na=False)
        mask = mask & d_lab['fluid'].str.contains('Blood', case=False, na=False)
        ids = d_lab[mask]['itemid'].unique().tolist()
        for i in ids:
            item_map[i] = key
    return item_map

def process_chunk_vitals(chunk, target_stays, stay_time_map):
    """Xử lý chunk chartevents"""
    chunk = chunk[chunk['stay_id'].isin(target_stays)]
    if chunk.empty: return pd.DataFrame()
    
    chunk = chunk.merge(stay_time_map, on='stay_id', how='left')
    chunk['charttime'] = pd.to_datetime(chunk['charttime'])
    
    # Filter 24h: intime - 6h <= charttime <= intime + 24h
    mask = (chunk['charttime'] >= chunk['intime'] - pd.Timedelta(hours=6)) & \
           (chunk['charttime'] <= chunk['intime'] + pd.Timedelta(hours=24))
    
    return chunk[mask][['hadm_id', 'itemid', 'valuenum']]

def process_chunk_labs(chunk, target_hadms, adm_time_map, item_map):
    """Xử lý chunk labevents"""
    chunk = chunk[
        (chunk['hadm_id'].isin(target_hadms)) & 
        (chunk['itemid'].isin(item_map.keys()))
    ]
    if chunk.empty: return pd.DataFrame()
    
    chunk = chunk.merge(adm_time_map, on='hadm_id', how='left')
    chunk['charttime'] = pd.to_datetime(chunk['charttime'])
    
    mask = (chunk['charttime'] >= chunk['admittime'] - pd.Timedelta(hours=6)) & \
           (chunk['charttime'] <= chunk['admittime'] + pd.Timedelta(hours=24))
    
    filtered = chunk[mask][['hadm_id', 'itemid', 'valuenum']].copy()
    filtered['item_name'] = filtered['itemid'].map(item_map)
    return filtered[['hadm_id', 'item_name', 'valuenum']]

# ==========================================
# MAIN PROCESS
# ==========================================
def main():
    print(f"🔹 Loading Golden Data & Filtering Stroke Patients...")
    df_golden = pd.read_csv(GOLDEN_FILE)
    
    # 1. Lọc bệnh nhân Stroke (1, 2)
    target_subjects = df_golden[df_golden['stroke_label'].isin([1, 2])]['subject_id'].unique()
    # target_subjects = df_golden['subject_id'].unique()
    print(f"   Target Subjects: {len(target_subjects)}")
    
    # 2. Lấy toàn bộ lịch sử nhập viện
    print("\n🔹 Retrieving Full Admission History...")
    # Tự động chọn path cho admissions
    adm_path = get_db_path(MIMIC_ROOT, "hosp", "admissions")
    print(f"   -> Reading: {adm_path}")
    
    df_adm = pd.read_csv(adm_path, usecols=['subject_id', 'hadm_id', 'admittime', 'dischtime', 'race'])
    
    df_history = df_adm[df_adm['subject_id'].isin(target_subjects)].copy()
    df_history['admittime'] = pd.to_datetime(df_history['admittime'])
    df_history.sort_values(['subject_id', 'admittime'], inplace=True)
    
    target_hadm_ids = df_history['hadm_id'].unique()
    print(f"   Total Admissions (History + Current): {len(df_history)}")
    
    adm_time_map = df_history[['hadm_id', 'admittime']]
    
    # 3. ICU Stays
    print("\n🔹 Retrieving ICU Stays (for Vitals)...")
    icu_path = get_db_path(MIMIC_ROOT, "icu", "icustays")
    df_icu = pd.read_csv(icu_path, usecols=['subject_id', 'hadm_id', 'stay_id', 'intime'])
    df_icu = df_icu[df_icu['hadm_id'].isin(target_hadm_ids)].copy()
    df_icu['intime'] = pd.to_datetime(df_icu['intime'])
    
    stay_time_map = df_icu[['stay_id', 'hadm_id', 'intime']]
    target_stay_ids = set(df_icu['stay_id'].unique())
    print(f"   Total ICU Stays found: {len(target_stay_ids)}")

    # =========================================================
    # 4. EXTRACT VITALS (CHARTEVENTS)
    # =========================================================
    print("\n🔹 Extracting Vitals (24h Window) for ALL visits...")
    vital_results = []
    # Chartevents thường rất nặng nên thường để .gz, nhưng cứ dùng hàm check cho chắc
    chart_path = get_db_path(MIMIC_ROOT, "icu", "chartevents")
    print(f"   -> Reading: {chart_path}")
    
    with pd.read_csv(chart_path, chunksize=5000000, 
                     usecols=['stay_id', 'charttime', 'itemid', 'valuenum']) as reader:
        for chunk in tqdm(reader, desc="Scanning Chartevents"):
            if not chunk['stay_id'].isin(target_stay_ids).any(): continue
            chunk = chunk[chunk['itemid'].isin(VITAL_ITEMIDS.keys())]
            if chunk.empty: continue
            
            processed = process_chunk_vitals(chunk, target_stay_ids, stay_time_map)
            if not processed.empty:
                vital_results.append(processed)
    
    df_vitals_agg = pd.DataFrame()
    if vital_results:
        df_vitals_raw = pd.concat(vital_results)
        df_vitals_raw['vital_name'] = df_vitals_raw['itemid'].map(VITAL_ITEMIDS)
        df_vitals_agg = df_vitals_raw.groupby(['hadm_id', 'vital_name'])['valuenum'].agg(['min', 'max', 'mean']).unstack()
        df_vitals_agg.columns = [f"{col[1]}_{col[0]}" for col in df_vitals_agg.columns]
        df_vitals_agg.reset_index(inplace=True)
        print(f"   Extracted Vitals for {len(df_vitals_agg)} admissions.")
    
    del vital_results
    gc.collect()

    # =========================================================
    # 5. EXTRACT LABS
    # =========================================================
    print("\n🔹 Extracting Labs (24h Window) for ALL visits...")
    lab_item_map = get_lab_itemids()
    lab_results = []
    
    lab_path = get_db_path(MIMIC_ROOT, "hosp", "labevents")
    print(f"   -> Reading: {lab_path}")
    
    with pd.read_csv(lab_path, chunksize=1000000) as reader:
        for chunk in tqdm(reader, desc="Scanning Labevents"):
            if not chunk['hadm_id'].isin(target_hadm_ids).any(): continue
            
            processed = process_chunk_labs(chunk, target_hadm_ids, adm_time_map, lab_item_map)
            if not processed.empty:
                lab_results.append(processed)
    
    df_labs_agg = pd.DataFrame()
    if lab_results:
        df_labs_raw = pd.concat(lab_results)
        df_labs_agg = df_labs_raw.groupby(['hadm_id', 'item_name'])['valuenum'].agg(['min', 'max', 'mean']).unstack()
        df_labs_agg.columns = [f"{col[1]}_{col[0]}" for col in df_labs_agg.columns]
        df_labs_agg.reset_index(inplace=True)
        print(f"   Extracted Labs for {len(df_labs_agg)} admissions.")

    del lab_results
    gc.collect()

    # =========================================================
    # 6. EXTRACT ICD CODES
    # =========================================================
    print("\n🔹 Extracting ICD Codes...")
    diag_path = get_db_path(MIMIC_ROOT, "hosp", "diagnoses_icd")
    print(f"   -> Reading: {diag_path}")
    
    df_diag = pd.read_csv(diag_path)
    df_diag = df_diag[df_diag['hadm_id'].isin(target_hadm_ids)].sort_values(['hadm_id', 'seq_num'])
    
    df_icd = df_diag.groupby('hadm_id')['icd_code'].apply(lambda x: ','.join(x.astype(str))).reset_index()
    df_icd.rename(columns={'icd_code': 'icd_codes'}, inplace=True)

    # =========================================================
    # 7. EXTRACT TEXT NOTES (Placeholder)
    # =========================================================
    print("\n🔹 Linking Existing Clinical & Radiology Notes...")
    # Vì bài toán quét text lại từ đầu cho toàn bộ lịch sử rất nặng và cần regex phức tạp
    # Nên ở đây ta tạm thời chỉ map những note đã có sẵn từ file Golden (Index Stroke)
    # Các lần khám quá khứ sẽ có text là NaN (để model xử lý sau)
    
    note_file = Path("/mnt/disk1/aiotlab/minhnn225043/Stroke/datasets/mimic-iv/final_dataset_for_ml/stroke_clinical_notes.csv")
    if note_file.exists():
        df_notes = pd.read_csv(note_file)
    else:
        df_notes = pd.DataFrame(columns=['hadm_id', 'clinical_text', 'rad_text'])

    # =========================================================
    # 8. MERGE ALL & FINALIZE
    # =========================================================
    print("\n🔹 Merging all features...")
    
    df_final = df_history.copy()
    
    # Merge Features
    df_final = df_final.merge(df_icd, on='hadm_id', how='left')
    
    if not df_vitals_agg.empty:
        df_final = df_final.merge(df_vitals_agg, on='hadm_id', how='left')
        
    if not df_labs_agg.empty:
        df_final = df_final.merge(df_labs_agg, on='hadm_id', how='left')
        
    df_final = df_final.merge(df_notes[['hadm_id', 'clinical_text', 'rad_text']], on='hadm_id', how='left')

    # Demographics
    print("   Adding Demographics...")
    pat_path = get_db_path(MIMIC_ROOT, "hosp", "patients")
    df_pat = pd.read_csv(pat_path, usecols=['subject_id', 'gender', 'anchor_age', 'anchor_year'])
    df_final = df_final.merge(df_pat, on='subject_id', how='left')
    
    df_final['age'] = df_final['anchor_age'] + (df_final['admittime'].dt.year - df_final['anchor_year'])
    df_final.drop(columns=['anchor_age', 'anchor_year'], inplace=True)
    
    # Coalesce BP
    print("   Coalescing Blood Pressure...")
    for m in ['min', 'max', 'mean']:
        abp_sys = f'ABP_Systolic_{m}'
        nibp_sys = f'NIBP_Systolic_{m}'
        if abp_sys in df_final.columns and nibp_sys in df_final.columns:
            df_final[f'BP_Systolic_{m}'] = df_final[abp_sys].combine_first(df_final[nibp_sys])
        elif nibp_sys in df_final.columns:
            df_final[f'BP_Systolic_{m}'] = df_final[nibp_sys]
            
        abp_dia = f'ABP_Diastolic_{m}'
        nibp_dia = f'NIBP_Diastolic_{m}'
        if abp_dia in df_final.columns and nibp_dia in df_final.columns:
            df_final[f'BP_Diastolic_{m}'] = df_final[abp_dia].combine_first(df_final[nibp_dia])
        elif nibp_dia in df_final.columns:
            df_final[f'BP_Diastolic_{m}'] = df_final[nibp_dia]

    # Save
    print(f"\n💾 Saving Final Sequential Dataset to: {OUTPUT_FILE}")
    
    # Ensure directory exists
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    df_final.sort_values(['subject_id', 'admittime'], inplace=True)
    
    cols = ['subject_id', 'hadm_id', 'admittime', 'icd_codes', 'age', 'gender', 'race', 'clinical_text', 'rad_text']
    feature_cols = [c for c in df_final.columns if c not in cols and c not in ['dischtime']]
    # Lọc bỏ các cột ABP/NIBP thừa sau khi gộp
    feature_cols = [c for c in feature_cols if not c.startswith(('ABP_', 'NIBP_'))]
    
    final_cols = cols + sorted(feature_cols)
    
    # Chỉ giữ các cột có trong dataframe
    final_cols = [c for c in final_cols if c in df_final.columns]

    df_final = df_final[final_cols]
    df_final.to_csv(OUTPUT_FILE, index=False)
    
    print(f"✅ DONE! Saved {len(df_final)} visits for {df_final['subject_id'].nunique()} patients.")

if __name__ == "__main__":
    main()