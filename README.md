# 🧠 Multimodal Stroke Classification (MIMIC-IV)

Dự án phân loại đột quỵ (Stroke Triage Binary Classification) sử dụng kỹ thuật **Multimodal Fusion** trên bộ dữ liệu MIMIC-IV. Hệ thống kết hợp dữ liệu bảng (Tabular) và dữ liệu văn bản (Clinical Notes) để tối ưu hóa hiệu suất dự đoán.

## 🔬 Modalities & Architecture

Dự án xử lý hai luồng dữ liệu riêng biệt trước khi kết hợp:

1.  **📊 Tabular Data (Structured):**
    *   **Dữ liệu:** Thông tin nhân khẩu học, chỉ số sinh tồn, kết quả xét nghiệm.
    *   **Mô hình:** Hỗ trợ các model SOTA Deep Learning (**StrokeFormer**, TabTransformer) và Machine Learning (XGBoost, CatBoost).
    *   **Xử lý:** Pipeline xử lý Numerical/Categorical features chuyên biệt.

2.  **📝 Text Data (Unstructured):**
    *   **Dữ liệu:** Ghi chú lâm sàng (Clinical History) và báo cáo chẩn đoán hình ảnh (Radiology Reports).
    *   **Mô hình:** Fine-tuning các mô hình ngôn ngữ y tế như **ClinicalBERT**.
    *   **Xử lý:** Preprocessing, làm sạch và nối chuỗi văn bản tự động.

3.  **🔗 Multimodal Fusion:**
    *   Kết hợp (Fusion) các đặc trưng (Embedding) từ hai model chuyên gia đã train ở trên.
    *   Chiến lược: Concatenation, Gated Fusion.

## 📂 Cấu trúc thư mục chính

```text
.
├── configs/               # Chứa file cấu hình YAML (quan trọng)
│   ├── config.yaml        # Cấu hình Tabular
│   ├── note_config.yaml   # Cấu hình Text
│   └── fusion_config.yaml # Cấu hình Fusion
├── src/                   # Source code (Model core, Loader, Trainer...)
├── main.py                # Chạy luồng Tabular
├── run_note_experiments.py # Chạy luồng Text
└── run_fusion.py          # Chạy luồng Fusion
```

## ⚙️ Cài đặt (Installation)

Dự án yêu cầu **Python 3.10+** và **PyTorch** (khuyến nghị sử dụng GPU để train Text/Fusion models).

1.  **Clone repository:**
    ```bash
    git clone https://github.com/your-username/stroke-multimodal.git
    cd stroke-multimodal
    ```

2.  **Tạo môi trường ảo (Khuyến nghị):**
    ```bash
    conda create -n stroke_env python=3.10
    conda activate stroke_env
    ```

3.  **Cài đặt thư viện:**
    ```bash
    pip install -r requirements.txt
    ```

## 📂 Chuẩn bị dữ liệu (Data Preparation)

Trước khi chạy, hãy đảm bảo bạn đã có các file dữ liệu MIMIC-IV và cập nhật đường dẫn trong thư mục `configs/`.

*   **Tabular Data:** File CSV chứa thông tin bệnh nhân, sinh hiệu, lab (vd: `stroke_triage_binary_golden.csv`).
*   **Text Data:** File CSV chứa ghi chú lâm sàng (vd: `stroke_clinical_notes.csv`).

> **Lưu ý:** Cập nhật đường dẫn `path` trong các file `configs/*.yaml` tương ứng với vị trí lưu dữ liệu trên máy của bạn.

---

## 🚀 Hướng dẫn chạy (Execution Pipeline)

Quy trình training gồm 3 giai đoạn tuần tự. **Lưu ý:** Giai đoạn 3 (Fusion) yêu cầu checkpoint model từ Giai đoạn 1 và 2.

### 1️⃣ Giai đoạn 1: Train Tabular Models
Huấn luyện các mô hình trên dữ liệu bảng (StrokeFormer, CatBoost, XGBoost...).

*   **Cấu hình:** `configs/config.yaml`
*   **Lệnh chạy:**
    ```bash
    python main.py
    ```
*   **Output:** Model được lưu tại `results_v3/models/`.

Huấn luyện với dữ liệu bảng filter theo số bản ghi và chiến lược text note (do dữ liệu text note ít hơn bảng, nên cần so sánh công bằng hơn)
*   **Cấu hình:** `configs/config.yaml`
*   **Lệnh chạy tạo ra text fold đã train của text note:**
    ```bash
    python tools/extract_text_folds.py
    ```
*   **Output:** File text_folds_snapshot.csv được lưu tại `configs/text_folds_snapshot.csv`.

*   **Lệnh train data:**
    ```bash
    python run_tabular_filter_data.py
    ```
*   **Output:** Model tốt nhất được lưu tại `run_tabular_filter_data/models/`.

### 2️⃣ Giai đoạn 2: Train Text Models
Fine-tune mô hình ngôn ngữ (như ClinicalBERT) trên dữ liệu văn bản.

*   **Cấu hình:** `configs/note_config.yaml`
*   **Lệnh chạy:**
    ```bash
    python run_note_experiments.py
    ```
*   **Output:** Model tốt nhất được lưu tại `results_text/<exp_name>/models/`.

### 3️⃣ Giai đoạn 3: Multimodal Fusion
Kết hợp (Fusion) hai mô hình đã train ở trên. Backbone sẽ được đóng băng (freeze) và chỉ train lớp Fusion head.

*   **Cấu hình:** `configs/fusion_config.yaml`
    *   *Quan trọng:* Kiểm tra mục `backbones` trong config này để trỏ đúng đường dẫn tới model đã train ở B1 và B2.
*   **Lệnh chạy:**
    ```bash
    python run_fusion.py
    ```
*   **Output:** Kết quả chi tiết tại `results_fusion/<tên_thí_nghiệm>/`.

---

## 📊 Kết quả & Logs (Results)

Hệ thống cung cấp logging chi tiết để theo dõi và so sánh:

*   **Logs:** Theo dõi quá trình train realtime tại `results_fusion/<exp_name>/logs/`.
*   **Loss History:** File CSV chứa loss/metric theo từng epoch để vẽ biểu đồ (`history_fold_X.csv`).
*   **Final Summary:** File `final_summary.csv` tổng hợp kết quả trung bình của 5-Fold CV (AUC, F1, Accuracy, Sensitivity, Specificity).

```text
Example Folder Structure:
results_fusion/
└── exp01_strokeformer_clinicalbert_concat/
    ├── configs/                # Snapshot config lúc chạy
    ├── logs/                   # Log file & History CSV
    ├── models/                 # Best checkpoints (.pth)
    └── evaluation/             # final_summary.csv
```

### Phân tích kết quả

``` bash
python run_sequence_analysis.py \
  --results-root results_sequence \
  --experiments exp01_lstm exp02_ode_gat exp03_ethos_supervised_cv exp04_ethos_corelike_cv \
  --output-dir results_sequence/analysis \
  --sequence-npz data/sequence/sequence_data.npz \
  --class-names non_stroke ischemic hemorrhagic
```