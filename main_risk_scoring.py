import pandas as pd
import numpy as np
import os
from tqdm import tqdm
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, roc_curve

# Import module tính toán
from risk_calculators.factory import CalculatorFactory

# --- CONFIGURATION ---
DATA_PATH = 'data/stroke_multimodal_golden.csv'

# Tạo folder kết quả nếu chưa có
OUTPUT_DIR = 'results_calculator'
if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

# Định nghĩa đường dẫn file output
DETAILED_DATA_PATH = os.path.join(OUTPUT_DIR, 'stroke_data_with_risk_scores.csv') # File data kèm điểm
METRICS_REPORT_PATH = os.path.join(OUTPUT_DIR, 'benchmark_metrics_summary.csv')   # File bảng kết quả AUC/F1

def map_row_to_patient_data(row):
    """Mapping dữ liệu từ DataFrame sang Dictionary chuẩn."""
    bmi = row['calculated_bmi'] if not pd.isna(row['calculated_bmi']) else 25.0
    glucose = row['Glucose_mean'] if not pd.isna(row['Glucose_mean']) else 100.0
    
    return {
        'age': row['age'],
        'gender': row['gender'],
        'sbp': row['BP_Systolic_mean'],
        'heart_failure': row['Ischemic_Heart_Disease'],
        'hypertension': row['Hypertension'],
        'diabetes': row['Diabetes'],
        'vascular_disease': row['Ischemic_Heart_Disease'],
        'history_stroke': 0, 
        'smoker': row['Smoking_History'],
        'afib': row['Atrial_Fibrillation'],
        'cvd': row['Ischemic_Heart_Disease'],
        'bmi': bmi,
        'glucose_mean': glucose,
        'cholesterol': 190, 
        'lvh': 0
    }

def calculate_metrics_at_optimal_threshold(y_true, y_scores, method_name, higher_scores_are_worse=False):
    """Tính toán metrics tại ngưỡng tối ưu (Youden's Index)."""
    
    # 1. Chuẩn hóa chiều điểm số
    if higher_scores_are_worse:
        calc_scores = -1 * np.array(y_scores)
    else:
        calc_scores = np.array(y_scores)
        
    # 2. Tính AUC
    try:
        auc = roc_auc_score(y_true, calc_scores)
    except ValueError:
        auc = 0.5 

    # 3. Tìm Optimal Threshold
    fpr, tpr, thresholds = roc_curve(y_true, calc_scores)
    J = tpr - fpr
    ix = np.argmax(J)
    best_thresh_internal = thresholds[ix]
    
    # 4. Dự đoán nhãn
    y_pred = (calc_scores >= best_thresh_internal).astype(int)
    
    # 5. Tính metrics
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    
    # Convert threshold về giá trị gốc
    display_thresh = -best_thresh_internal if higher_scores_are_worse else best_thresh_internal
    
    return {
        "Method": method_name,
        "AUC": auc,
        "Optimal Threshold": display_thresh,
        "Accuracy": acc,
        "Precision": prec,
        "Recall": rec,
        "F1-Score": f1
    }

def main():
    print(f"[INFO] Loading data from {DATA_PATH}...")
    df = pd.read_csv(DATA_PATH)

    # --- TÍNH ĐIỂM ---
    calculators = CalculatorFactory.get_all_calculators()
    results = {calc.get_name(): [] for calc in calculators}

    print("[INFO] Calculating risk scores...")
    for _, row in tqdm(df.iterrows(), total=df.shape[0]):
        patient_data = map_row_to_patient_data(row)
        for calc in calculators:
            score = calc.calculate(patient_data)
            results[calc.get_name()].append(score)

    for name, scores in results.items():
        df[name] = scores
    
    # Lưu file data chi tiết
    df.to_csv(DETAILED_DATA_PATH, index=False)
    print(f"[SUCCESS] Detailed scores saved to: {DETAILED_DATA_PATH}")

    # --- ĐÁNH GIÁ (METRICS) ---
    print("\n" + "="*60)
    print("BENCHMARK REPORT: CLINICAL SCORES VS GROUND TRUTH")
    print("="*60)

    y_true_binary = (df['stroke_label'] > 0).astype(int)
    metrics_report = []

    # 1. Framingham
    metrics_report.append(calculate_metrics_at_optimal_threshold(
        y_true_binary, df['Framingham_10y_Risk'], 
        "Framingham (10y Risk)", higher_scores_are_worse=False
    ))

    # 2. CHA2DS2-VASc
    metrics_report.append(calculate_metrics_at_optimal_threshold(
        y_true_binary, df['CHA2DS2-VASc'], 
        "CHA2DS2-VASc", higher_scores_are_worse=False
    ))

    # 3. Brain Care Score
    metrics_report.append(calculate_metrics_at_optimal_threshold(
        y_true_binary, df['Brain_Care_Score'], 
        "Brain Care Score", higher_scores_are_worse=True
    ))

    # --- HIỂN THỊ VÀ LƯU BẢNG METRICS ---
    report_df = pd.DataFrame(metrics_report)
    
    # In ra màn hình
    print(report_df.round(4).to_string(index=False))
    
    # LƯU FILE METRICS (Đây là phần bạn cần)
    report_df.to_csv(METRICS_REPORT_PATH, index=False)
    print(f"\n[SUCCESS] Metrics summary saved to: {METRICS_REPORT_PATH}")

if __name__ == "__main__":
    main()