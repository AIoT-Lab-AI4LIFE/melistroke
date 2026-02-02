import pandas as pd
import numpy as np
from pathlib import Path

# ==========================================
# 1. CẤU HÌNH ĐƯỜNG DẪN
# ==========================================
BASE_DIR = Path("/mnt/disk1/aiotlab/minhnn225043/Stroke/datasets/mimic-iv/final_dataset_for_ml")

# Input 1: File Tabular Multiclass vừa tạo
INPUT_TABULAR = BASE_DIR / "stroke_triage_multiclass_golden.csv"

# Input 2: File Clinical Notes (đã tạo từ các bước trước)
INPUT_TEXT = BASE_DIR / "stroke_clinical_notes.csv"

# Output: File Multimodal (Chứa cả Tabular + Text, đã lọc sạch)
OUTPUT_FILE = BASE_DIR / "stroke_multimodal_golden.csv"

# ==========================================
# 2. LOAD DỮ LIỆU
# ==========================================
print(f"🔹 Loading Tabular Data: {INPUT_TABULAR}")
df_tab = pd.read_csv(INPUT_TABULAR)
print(f"   Shape: {df_tab.shape}")

print(f"🔹 Loading Text Data: {INPUT_TEXT}")
if not INPUT_TEXT.exists():
    raise FileNotFoundError(f"Missing text file at: {INPUT_TEXT}")
    
df_text = pd.read_csv(INPUT_TEXT)
print(f"   Shape: {df_text.shape}")

# ==========================================
# 3. MERGE & FILTER (LỌC BẢN GHI CÓ TEXT)
# ==========================================
print("\n🔄 Merging Tabular and Text data...")

# 1. Inner Join: Chỉ lấy hadm_id xuất hiện ở cả 2 bảng
df_merged = df_tab.merge(df_text, on='hadm_id', how='inner')
print(f"   Shape after merge: {df_merged.shape}")

# 2. Lọc Text rỗng (Data Cleaning)
# Đôi khi có bản ghi nhưng text là NaN hoặc chuỗi rỗng "" hoặc " "
print("🧹 Filtering empty/invalid text...")

def is_valid_text(text):
    if pd.isna(text): return False
    s = str(text).strip()
    if len(s) < 5: return False # Quá ngắn (ví dụ "None") coi như rỗng
    if s.lower() in ['nan', 'null', 'none']: return False
    return True

# Kiểm tra: Phải có ít nhất Clinical Text HOẶC Radiology Text hợp lệ
# (Tùy chiến lược, ở đây ta yêu cầu Clinical Text bắt buộc phải có vì nó là triệu chứng nền)
valid_mask = df_merged['clinical_text'].apply(is_valid_text)

df_final = df_merged[valid_mask].copy()
dropped = len(df_merged) - len(df_final)

print(f"   Dropped {dropped} rows with empty/invalid clinical text.")
print(f"   Final Multimodal Shape: {df_final.shape}")

# ==========================================
# 4. THỐNG KÊ PHÂN PHỐI MỚI
# ==========================================
print("\n📊 New Class Distribution (Multimodal Subset):")
dist = df_final['stroke_label'].value_counts().sort_index()
print(dist)

total = len(df_final)
print(f"\n   0 (Non-Stroke):       {dist.get(0, 0)} ({dist.get(0, 0)/total:.1%})")
print(f"   1 (Ischemic Stroke):  {dist.get(1, 0)} ({dist.get(1, 0)/total:.1%})")
print(f"   2 (Hemorrhagic Stroke): {dist.get(2, 0)} ({dist.get(2, 0)/total:.1%})")

# ==========================================
# 5. LƯU FILE
# ==========================================
print(f"\n💾 Saving to: {OUTPUT_FILE}")
df_final.to_csv(OUTPUT_FILE, index=False)
print("✅ DONE. Dataset ready for Multimodal Training!")