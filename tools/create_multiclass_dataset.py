import pandas as pd
import numpy as np
from pathlib import Path

# ==========================================
# 1. CẤU HÌNH ĐƯỜNG DẪN
# ==========================================
BASE_DIR = Path("/mnt/disk1/aiotlab/minhnn225043/Stroke/datasets/mimic-iv/final_dataset_for_ml")

# File Golden hiện tại (đang là Binary, đã lọc nhiễu, chuẩn hóa feature)
INPUT_GOLDEN = BASE_DIR / "stroke_triage_binary_golden.csv"

# File Refined cũ (Chứa thông tin nhãn gốc Ischemic/Hemorrhagic)
INPUT_REFINED = BASE_DIR / "mimic_iv_stroke_icu_cohort_refined.csv"

# File Output mới (Multiclass)
OUTPUT_FILE = BASE_DIR / "stroke_triage_multiclass_golden.csv"

print(f"🔹 Loading Golden Data (Binary): {INPUT_GOLDEN}")
df_golden = pd.read_csv(INPUT_GOLDEN)
print(f"   Shape: {df_golden.shape}")

print(f"🔹 Loading Refined Data (Source of Labels): {INPUT_REFINED}")
# Chỉ lấy hadm_id và label để tránh trùng lặp cột
df_refined = pd.read_csv(INPUT_REFINED, usecols=['hadm_id', 'target_label'])
print(f"   Shape: {df_refined.shape}")

# ==========================================
# 2. GHÉP NỐI & TẠO NHÃN 3 LỚP
# ==========================================
print("\n🔄 Merging to restore specific stroke types...")

# Merge left để đảm bảo giữ nguyên thứ tự và số lượng dòng của file Golden
# df_golden là gốc
df_merged = df_golden.merge(df_refined, on='hadm_id', how='left')

# Kiểm tra xem có dòng nào bị mất nhãn không
missing_labels = df_merged['target_label'].isna().sum()
if missing_labels > 0:
    print(f"⚠️ WARNING: Found {missing_labels} rows with missing detailed labels after merge!")
else:
    print("✅ Merge successful. All rows matched.")

# Tạo cột nhãn số (multiclass_label)
# Quy ước:
# 0: Non-Stroke
# 1: Ischemic Stroke
# 2: Hemorrhagic Stroke

def map_multiclass(label_text):
    label_text = str(label_text).lower()
    if 'hemorrhagic' in label_text:
        return 2
    elif 'ischemic' in label_text:
        return 1
    else:
        return 0 # Non-Stroke

df_merged['stroke_label'] = df_merged['target_label'].apply(map_multiclass)

# ==========================================
# 3. KIỂM TRA DỮ LIỆU
# ==========================================
print("\n📊 Class Distribution (New Multiclass):")
dist = df_merged['stroke_label'].value_counts().sort_index()
print(dist)
print("\nMapping Check:")
print(f"   0 (Non-Stroke):       {dist.get(0, 0)}")
print(f"   1 (Ischemic Stroke):  {dist.get(1, 0)}")
print(f"   2 (Hemorrhagic Stroke): {dist.get(2, 0)}")

# So sánh với file binary cũ để chắc chắn không sai lệch tổng số
print(f"\nTotal samples: {len(df_merged)}")
assert len(df_merged) == len(df_golden), "❌ Error: Row count mismatch!"

# ==========================================
# 4. LƯU FILE
# ==========================================
# Xóa cột target_label (dạng chữ) thừa nếu muốn file gọn, hoặc giữ lại để debug
# Ở đây tôi sẽ giữ lại stroke_label (0,1,2) và các features cũ
# Bỏ cột stroke_label cũ (0/1) nếu nó trùng tên, code trên đã ghi đè vào cột 'stroke_label'

# Loại bỏ cột target_label dạng chữ để file output sạch như file golden cũ
cols_to_keep = [c for c in df_merged.columns if c != 'target_label']
df_final = df_merged[cols_to_keep]

print(f"\n💾 Saving to: {OUTPUT_FILE}")
df_final.to_csv(OUTPUT_FILE, index=False)
print("✅ DONE. Ready for Multiclass Training!")