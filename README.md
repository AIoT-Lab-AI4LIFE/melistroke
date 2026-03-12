# Stroke Prediction Benchmarks (MIMIC-IV + Sequence + Fusion)

Repository này chứa nhiều pipeline học máy cho bài toán dự đoán đột quỵ, gồm:
1. Tabular benchmark (ML + DL, multiclass 3 lớp).
2. Text-note benchmark (hiện tại logic train/eval đang theo binary).
3. Multimodal fusion (tabular + text, multiclass).
4. Sequence time-series benchmark (4 experiments).
5. Sequence error analysis (OOF diagnostics, plots, casebook).
6. Ensemble cho tabular.
7. Clinical risk-score baseline.
8. CARER pipeline (MIMIC-III, tách riêng trong `src/sequence/carer-pipeline`).

## 1) Setup môi trường

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Gợi ý:
1. Dùng Python 3.10+.
2. Cần GPU cho text/fusion/sequence để train nhanh.
3. Một số script có đường dẫn hard-coded, cần chỉnh trong file trước khi chạy.

## 2) Cấu trúc chính

```text
.
├── configs/
│   ├── config.yaml              # Tabular benchmark
│   ├── note_config.yaml         # Text-note benchmark
│   ├── fusion_config.yaml       # Fusion benchmark
│   ├── sequence_config.yaml     # Sequence benchmark
│   └── config_ensemble.yaml     # Ensemble config
├── tools/                       # Scripts chuẩn bị dữ liệu/snapshot folds
├── src/                         # Core modules
├── main.py                      # Tabular benchmark
├── run_tabular_filter_data.py   # Tabular benchmark theo text fold snapshot
├── run_note_experiments.py      # Text-note benchmark
├── run_fusion.py                # Fusion benchmark
├── run_sequence_experiment.py   # Sequence benchmark
├── run_sequence_analysis.py     # Sequence analysis
├── run_ensemble.py              # Ensemble benchmark
└── main_risk_scoring.py         # Clinical risk calculators baseline
```

## 3) Chuẩn bị dữ liệu

### 3.1 Tạo multiclass tabular + multimodal

Lưu ý: 2 script dưới đang dùng path hard-coded trong file.

```bash
python tools/create_multiclass_dataset.py
python tools/create_multimodal_dataset.py
```

### 3.2 Tạo snapshot fold giống text pipeline

```bash
python tools/extract_text_folds.py
```

Output: `configs/text_folds_snapshot.csv`.

### 3.3 Tạo dataset cho sequence

Nếu chưa có `data/stroke_sequential_full_features.csv`, chạy script trích xuất (script này cũng đang hard-coded path):

```bash
python tools/extract_full_sequence_data.py
```

Sau đó build tensor sequence:

```bash
python tools/build_sequence_dataset.py \
  --input_csv data/stroke_sequential_full_features.csv \
  --mimic_root <MIMIC_IV_ROOT> \
  --output_dir data/sequence \
  --max_len 20 \
  --top_k_icd 200
```

Output chính:
1. `data/sequence/sequence_data.npz`
2. `data/sequence/sequence_meta.csv`
3. `data/sequence/sequence_feature_names.json`

## 4) Cách chạy từng bài toán

### 4.1 Tabular benchmark (multiclass)

Config: `configs/config.yaml`

```bash
python main.py
```

Output: `results_tabular_multiclass/`

### 4.2 Tabular benchmark theo text folds (fair comparison)

```bash
python tools/extract_text_folds.py
python run_tabular_filter_data.py
```

Output: `results_tabular_filter_data/`

### 4.3 Text-note benchmark

Config: `configs/note_config.yaml`

```bash
python run_note_experiments.py
```

Output: `results_text/<current_experiment>/`

Lưu ý quan trọng:
1. `note_config.yaml` mặc định trỏ tới path tuyệt đối, cần sửa theo máy chạy.
2. Logic metric trong `src/text/trainer.py` hiện đang dùng nhị phân (dùng xác suất lớp 1 + threshold 0.5).

### 4.4 Multimodal fusion

Config: `configs/fusion_config.yaml`, chọn `run_experiment` tương ứng.

```bash
python run_fusion.py
```

Output: `results_fusion_multiclass/<run_experiment>/`

Lưu ý:
1. Fusion phụ thuộc backbone/tabular và text checkpoints theo từng mode.
2. Kiểm tra kỹ các `checkpoint_dir` trong config trước khi chạy.

### 4.5 Sequence benchmark (4 experiments)

Config: `configs/sequence_config.yaml`

Chạy 1 experiment cụ thể:

```bash
python run_sequence_experiment.py --config configs/sequence_config.yaml --experiment exp01_lstm
python run_sequence_experiment.py --config configs/sequence_config.yaml --experiment exp02_ode_gat
python run_sequence_experiment.py --config configs/sequence_config.yaml --experiment exp03_ethos_supervised_cv
python run_sequence_experiment.py --config configs/sequence_config.yaml --experiment exp04_ethos_corelike_cv
```

Hoặc dùng `run_experiment` trong config:

```bash
python run_sequence_experiment.py
```

Lưu ý:
1. Alias tương thích cũ: `exp03_ethos_transformer` sẽ map sang `exp03_ethos_supervised_cv`.
2. `exp04_ethos_corelike_cv` có 2 stage: prefix LM pretrain + supervised calibration.

Output mỗi experiment: `results_sequence/<experiment_name>/`

### 4.6 Sequence error analysis

```bash
python run_sequence_analysis.py \
  --results-root results_sequence \
  --experiments exp01_lstm exp02_ode_gat exp03_ethos_supervised_cv exp04_ethos_corelike_cv \
  --output-dir results_sequence/analysis \
  --sequence-npz data/sequence/sequence_data.npz \
  --class-names non_stroke ischemic hemorrhagic
```

Output: `results_sequence/analysis/{metrics,tables,plots}/`

### 4.7 Ensemble cho tabular

```bash
python run_ensemble.py
```

Output: `results_tabular_multiclass/ensemble/`

### 4.8 Clinical risk calculators baseline

```bash
python main_risk_scoring.py
```

Output: `results_calculator/`

## 5) Mapping input/output nhanh

1. `main.py`  
Input: dataset trong `configs/config.yaml`  
Output: `results_tabular_multiclass/final_5fold_summary.csv` + `models/`

2. `run_note_experiments.py`  
Input: `note_config.yaml` (`note_path`, `tabular_path`)  
Output: `results_text/<exp>/fold_results.csv` + `models/`

3. `run_fusion.py`  
Input: `fusion_config.yaml` + backbone checkpoints  
Output: `results_fusion_multiclass/<exp>/evaluation/final_summary.csv`

4. `run_sequence_experiment.py`  
Input: `data/sequence/sequence_data.npz` + `sequence_meta.csv`  
Output: `results_sequence/<exp>/final_summary.csv`, `predictions/preds_fold_*.csv`

5. `run_sequence_analysis.py`  
Input: `results_sequence/<exp>/predictions/preds_fold_*.csv`  
Output: `results_sequence/analysis/*`

## 6) Luồng chạy khuyến nghị end-to-end

1. Chuẩn hóa dữ liệu tabular/multimodal (`tools/create_*`).
2. Train tabular (`main.py`).
3. Train text (`run_note_experiments.py`).
4. Train fusion (`run_fusion.py`).
5. Build sequence dataset (`tools/build_sequence_dataset.py`).
6. Train 4 sequence experiments (`run_sequence_experiment.py`).
7. Chạy phân tích sequence (`run_sequence_analysis.py`).

## 7) CARER pipeline (MIMIC-III, tùy chọn)

Pipeline này nằm ở `src/sequence/carer-pipeline`, độc lập với các script MIMIC-IV phía trên.

```bash
cd src/sequence/carer-pipeline
pip install -r requirements.txt
bash run_all.sh preprocess
bash run_all.sh retrieval
bash run_all.sh rationales
bash run_all.sh train
```

Tài liệu chi tiết: `src/sequence/carer-pipeline/README.md`.
