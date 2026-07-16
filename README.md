# Stroke Prediction Benchmarks (MIMIC-IV + Sequence + Fusion)

Repository này chứa nhiều pipeline học máy cho bài toán dự đoán đột quỵ, gồm:
1. Tabular benchmark (ML + DL, multiclass 3 lớp).
2. Text-note benchmark (hiện tại logic train/eval đang theo binary).
3. Multimodal fusion (tabular + text, multiclass).
4. Sequence time-series benchmark (4 experiments).
5. Sequence + visit-note fusion benchmark (LSTM / ODE-GAT).
6. Sequence error analysis (OOF diagnostics, plots, casebook).
7. Ensemble cho tabular.
8. Clinical risk-formula benchmark.
9. CARER XAI module.
10. CARER pipeline (MIMIC-III/MIMIC-IV adaptation, tách riêng trong `src/sequence/carer-pipeline`).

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
├── run_sequence_note_fusion.py  # Sequence benchmark + visit-note fusion
├── run_sequence_carer_benchmark.py # CARER model on unified sequence benchmark
├── run_carer_xai.py             # XAI analysis for trained CARER-based experiments
├── run_sequence_analysis.py     # Sequence analysis
├── run_ensemble.py              # Ensemble benchmark
└── run_clinical_formula_benchmark.py # Clinical risk-formula benchmark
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

Từ bây giờ dùng **1 tool duy nhất**:
`tools/build_sequence_data.py` (gồm cả extract visit-level + build tensor sequence).

Tool này hỗ trợ đúng 4 biến thể:
1. `early24` (24h đầu).
2. `early24 + drop_no_history`.
3. `full_admission` (không cắt 24h).
4. `full_admission + drop_no_history`.

Mặc định mới của tool được chỉnh theo đúng bài toán stroke sequence:
1. Target label lấy trực tiếp từ `data/stroke_multimodal_golden.csv` (`stroke_label` curated), không còn mặc định suy từ toàn bộ admissions.
2. History vẫn lấy toàn bộ admissions trước đó của cùng subject làm context chuỗi.
3. Cohort mặc định là `all_golden_subjects` (`--target_stroke_only 0`).
4. Lab panel mặc định là `stroke_core` (`--lab_profile stroke_core`).
5. Numeric sparse features có thêm cờ missingness (`--add_missing_indicators 1`).

Nếu muốn bám cấu hình stroke-oriented khuyến nghị, chỉ cần giữ nguyên các default trên khi chạy lệnh bên dưới.

### Chạy 1 biến thể cụ thể

1) Biến thể 1: `early24`
```bash
python tools/build_sequence_data.py \
  --time_window_mode early24 \
  --drop_no_history 0 \
  --mimic_root /mnt/disk1/aiotlab/hieupc/Stroke_prediction/dataset/physionet.org/files/mimiciv/3.1 \
  --note_root /mnt/disk1/aiotlab/hieupc/Stroke_prediction/dataset/physionet.org/files/mimic-iv-note/2.2 \
  --golden_file data/stroke_multimodal_golden.csv
```

2) Biến thể 2: `early24 + drop_no_history`
```bash
python tools/build_sequence_data.py \
  --time_window_mode early24 \
  --drop_no_history 1 \
  --mimic_root /mnt/disk1/aiotlab/hieupc/Stroke_prediction/dataset/physionet.org/files/mimiciv/3.1 \
  --note_root /mnt/disk1/aiotlab/hieupc/Stroke_prediction/dataset/physionet.org/files/mimic-iv-note/2.2 \
  --golden_file data/stroke_multimodal_golden.csv
```

3) Biến thể 3: `full_admission`
```bash
python tools/build_sequence_data.py \
  --time_window_mode full_admission \
  --drop_no_history 0 \
  --mimic_root /mnt/disk1/aiotlab/hieupc/Stroke_prediction/dataset/physionet.org/files/mimiciv/3.1 \
  --note_root /mnt/disk1/aiotlab/hieupc/Stroke_prediction/dataset/physionet.org/files/mimic-iv-note/2.2 \
  --golden_file data/stroke_multimodal_golden.csv
```

4) Biến thể 4: `full_admission + drop_no_history`
```bash
python tools/build_sequence_data.py \
  --time_window_mode full_admission \
  --drop_no_history 1 \
  --mimic_root /mnt/disk1/aiotlab/hieupc/Stroke_prediction/dataset/physionet.org/files/mimiciv/3.1 \
  --note_root /mnt/disk1/aiotlab/hieupc/Stroke_prediction/dataset/physionet.org/files/mimic-iv-note/2.2 \
  --golden_file data/stroke_multimodal_golden.csv
```

### Chạy 1 lệnh sinh đủ 4 biến thể

```bash
python tools/build_sequence_data.py \
  --build_all_variants 1 \
  --mimic_root /mnt/disk1/aiotlab/hieupc/Stroke_prediction/dataset/physionet.org/files/mimiciv/3.1 \
  --note_root /mnt/disk1/aiotlab/hieupc/Stroke_prediction/dataset/physionet.org/files/mimic-iv-note/2.2 \
  --golden_file data/stroke_multimodal_golden.csv
```

Output mặc định theo từng biến thể:
1. `early24`: `data/stroke_sequential_full_features.csv` + `data/sequence/`
2. `early24_drop_no_history`: `data/stroke_sequential_full_features_drop_no_history.csv` + `data/sequence_drop_no_history/`
3. `full_admission`: `data/stroke_sequential_full_features_full_admission.csv` + `data/sequence_full_admission/`
4. `full_admission_drop_no_history`: `data/stroke_sequential_full_features_full_admission_drop_no_history.csv` + `data/sequence_full_admission_drop_no_history/`

Bạn có thể override output ở chế độ chạy 1 biến thể với:
1. `--output_visit_csv`
2. `--output_sequence_dir`
3. `--output_filtered_visit_csv`

### 3.4 Chạy track sequence + note fusion

Track này dùng sequence tensor hiện có, sau đó reconstruct lại history `hadm_id` từ `meta_csv` + full visit CSV để lấy `note_text` cho từng visit quá khứ, encode note theo chunk, pool thành 1 vector/visit, rồi fusion với structured sequence.

Config riêng:
- `configs/sequence_note_fusion_config.yaml`

Runbook chi tiết:
- `docs/sequence_note_fusion_pipeline.md`

Lệnh chạy ví dụ:

```bash
python run_sequence_note_fusion.py \
  --config configs/sequence_note_fusion_config.yaml \
  --experiment exp01_lstm_note_concat
```

Các experiment hiện có:
1. `exp01_lstm_note_concat`
2. `exp02_lstm_note_gated`
3. `exp03_lstm_note_cross_attention`
4. `exp04_ode_gat_note_concat`
5. `exp05_ode_gat_note_gated`
6. `exp06_ode_gat_note_cross_attention`
7. `exp07_ethos_corelike_note_concat`
8. `exp08_ethos_corelike_note_gated`
9. `exp09_ethos_corelike_note_cross_attention`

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

Đổi số lớp ở block `task`:

```yaml
task:
  num_classes: 3          # hoặc 2
  positive_labels: [1, 2] # khi num_classes=2, gộp ischemic + hemorrhagic -> stroke
```

`task.num_classes` là nguồn điều khiển chính; các `model.num_classes` trong từng experiment sẽ bị override khi chạy.

Với tool unified, chọn đúng biến thể bằng cách trỏ `paths` tới thư mục sequence tương ứng:

```yaml
paths:
  root_output_dir: "./results_sequence"
  sequence_npz: "data/sequence/sequence_data.npz"
  meta_csv: "data/sequence/sequence_meta.csv"
  feature_meta_json: "data/sequence/sequence_feature_names.json"
```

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

#### CARER-style benchmark configs

Các benchmark sequence mới có thể đọc trực tiếp cohort JSONL kiểu CARER (`patients_with_docs.jsonl`) thay vì chỉ đọc `sequence_npz` cũ:

- Structured baselines: `configs/sequence_carer_benchmark_config.yaml`
- Note-fusion baselines: `configs/sequence_note_fusion_carer_benchmark_config.yaml`
- CARER model benchmark: `configs/sequence_carer_model_benchmark_config.yaml`

Ví dụ:

```bash
python run_sequence_experiment.py \
  --config configs/sequence_carer_benchmark_config.yaml \
  --experiment exp01_lstm

python run_sequence_note_fusion.py \
  --config configs/sequence_note_fusion_carer_benchmark_config.yaml \
  --experiment exp01_lstm_note_concat

python run_sequence_carer_benchmark.py \
  --config configs/sequence_carer_model_benchmark_config.yaml \
  --experiment exp01_carer_rationale_cv
```

Output:

- Structured CARER-style benchmark: `results/sequence_carer_benchmark/<experiment_name>/`
- Note-fusion CARER-style benchmark: `results/sequence_note_fusion_carer_benchmark/<experiment_name>/`
- CARER model benchmark: `results/sequence_carer_model_benchmark/<experiment_name>/`

### 4.6 Sequence error analysis

Nếu chạy biến thể khác, đổi `--sequence-npz` theo thư mục bạn đã build (`data/sequence*`):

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

### 4.8 Clinical risk-formula benchmark

Config:
- `configs/clinical_risk_formula_config.yaml`

Các experiment hiện có:
1. `exp01_framingham`
2. `exp02_cha2ds2_vasc`
3. `exp03_brain_care`

Chạy từng công thức:

```bash
python run_clinical_formula_benchmark.py \
  --config configs/clinical_risk_formula_config.yaml \
  --experiment exp01_framingham

python run_clinical_formula_benchmark.py \
  --config configs/clinical_risk_formula_config.yaml \
  --experiment exp02_cha2ds2_vasc

python run_clinical_formula_benchmark.py \
  --config configs/clinical_risk_formula_config.yaml \
  --experiment exp03_brain_care
```

Output:
- `results/sequence_stroke_prediction_standard_clinical_formulas/<experiment>/`
- mỗi experiment có `final_summary.json`, `final_summary.csv`, `protocol.json`

Runbook chi tiết:
- `docs/clinical_formula_benchmark.md`

### 4.9 CARER XAI module

Script này dùng cho các checkpoint CARER đã train xong, không train lại model.

Với full cohort hiện tại, dùng config:

- `configs/sequence_stroke_prediction_standard_carer_full_config.yaml`

Các experiment chính:

1. `exp02_carer_no_rationale`
2. `exp04_timeaware_grounded_no_rationale`
3. `exp05a_chrono_concept_no_rationale`
4. `exp06_lteg`

Các model CARER + notes thường có score rất thấp nên không nên mặc định dùng
threshold `0.5` để định nghĩa TP/FP/FN/TN. Khi phân tích XAI, nên chọn
operating threshold bằng `--threshold-strategy fpr --target-fpr 0.10` hoặc
`--threshold-strategy top_pct --top-risk-fraction 0.05`.

Nếu đang ở conda env `(mimiciv)`, chạy trực tiếp bằng `python`.

Chạy toàn bộ test fold, chia thành đủ 4 bucket `tp/fp/fn/tn`:

```bash
python run_carer_xai.py \
  --config configs/sequence_stroke_prediction_standard_carer_full_config.yaml \
  --experiment exp06_lteg \
  --fold 1 \
  --selection-suite buckets \
  --max-samples 0 \
  --threshold-strategy fpr \
  --target-fpr 0.10 \
  --disable-visit-ablation
```

`--max-samples 0` nghĩa là lấy toàn bộ sample thuộc selection đó. Với
`--selection-suite buckets`, script chạy `tp`, `fp`, `fn`, `tn`, nên phủ toàn bộ
test set trong fold và tự tách output vào subfolder:

- `xai/fold_1/tp_fpr10/`
- `xai/fold_1/fp_fpr10/`
- `xai/fold_1/fn_fpr10/`
- `xai/fold_1/tn_fpr10/`

Chạy bộ view quan trọng hơn cho phân tích lỗi/risk ranking:

```bash
python run_carer_xai.py \
  --config configs/sequence_stroke_prediction_standard_carer_full_config.yaml \
  --experiment exp06_lteg \
  --fold 1 \
  --selection-suite important \
  --max-samples 200 \
  --threshold-strategy fpr \
  --target-fpr 0.10
```

`important` = `top_risk`, `fn`, `fp`, `borderline`. Không nên dùng
`--max-samples 0` với suite này vì `top_risk` và `borderline` có thể quét gần
toàn bộ test set và bị trùng nhiều với các bucket khác.

Chạy toàn bộ bucket cho cả 4 experiment:

```bash
python run_carer_xai.py \
  --config configs/sequence_stroke_prediction_standard_carer_full_config.yaml \
  --experiment exp02_carer_no_rationale \
  --fold 1 \
  --selection-suite buckets \
  --max-samples 0 \
  --threshold-strategy fpr \
  --target-fpr 0.10 \
  --disable-visit-ablation

python run_carer_xai.py \
  --config configs/sequence_stroke_prediction_standard_carer_full_config.yaml \
  --experiment exp04_timeaware_grounded_no_rationale \
  --fold 1 \
  --selection-suite buckets \
  --max-samples 0 \
  --threshold-strategy fpr \
  --target-fpr 0.10 \
  --disable-visit-ablation

python run_carer_xai.py \
  --config configs/sequence_stroke_prediction_standard_carer_full_config.yaml \
  --experiment exp05a_chrono_concept_no_rationale \
  --fold 1 \
  --selection-suite buckets \
  --max-samples 0 \
  --threshold-strategy fpr \
  --target-fpr 0.10 \
  --disable-visit-ablation

python run_carer_xai.py \
  --config configs/sequence_stroke_prediction_standard_carer_full_config.yaml \
  --experiment exp06_lteg \
  --fold 1 \
  --selection-suite buckets \
  --max-samples 0 \
  --threshold-strategy fpr \
  --target-fpr 0.10 \
  --disable-visit-ablation
```

Chạy sâu visit ablation cho một nhóm lỗi cụ thể:

```bash
python run_carer_xai.py \
  --config configs/sequence_stroke_prediction_standard_carer_full_config.yaml \
  --experiment exp06_lteg \
  --fold 1 \
  --selection fn \
  --max-samples 100 \
  --threshold-strategy fpr \
  --target-fpr 0.10
```

Visit ablation sẽ lần lượt xóa từng visit trong chuỗi lịch sử và đo mức thay đổi
`pred_prob_stroke`. Nó giúp biết visit nào thật sự làm output đổi, nhưng rất
chậm nếu chạy toàn bộ test set, đặc biệt với model dùng ClinicalLongformer notes.
Vì vậy full sweep nên dùng `--disable-visit-ablation`, sau đó bật visit ablation
cho các nhóm nhỏ như `fn`, `fp`, `top_risk`, `borderline`.

Chạy 1 ca cụ thể:

```bash
python run_carer_xai.py \
  --config configs/sequence_stroke_prediction_standard_carer_full_config.yaml \
  --experiment exp06_lteg \
  --fold 1 \
  --sample-idx 125 \
  --threshold-strategy fpr \
  --target-fpr 0.10

python run_carer_xai.py \
  --config configs/sequence_stroke_prediction_standard_carer_full_config.yaml \
  --experiment exp06_lteg \
  --fold 1 \
  --patient-id 10013310 \
  --threshold-strategy fpr \
  --target-fpr 0.10
```

Output:

- Single selection: `results/sequence_stroke_prediction_standard_carer_full/<experiment>/xai/fold_<k>/`
- Suite mode: `results/sequence_stroke_prediction_standard_carer_full/<experiment>/xai/fold_<k>/<selection>_<threshold_tag>/`
- Fold aggregate: `results/sequence_stroke_prediction_standard_carer_full/<experiment>/xai/all_folds/`

Các file chính:

- `threshold_summary.csv`
- `selected_cases.csv`
- `explained_cases.csv`
- `summary.json`
- `local_explanations.jsonl`
- `modality_summary.csv`
- `structured_group_summary.csv`
- `visit_summary.csv`
- `fold_summary.csv` (chỉ có ở `all_folds`)

### 4.10 ChronoConcept-CARER

Config:
- `configs/sequence_stroke_prediction_standard_carer_balanced_config.yaml`

Experiment chính:
- `exp05_chrono_concept_carer_cv`

Các ablation đã để sẵn trong config:
1. `exp05a_chrono_concept_no_rationale_cv`
2. `exp05b_chrono_concept_no_notes_cv`
3. `exp05c_chrono_concept_no_concept_cv`
4. `exp05d_chrono_concept_no_prior_cv`
5. `exp05e_chrono_concept_no_dual_timescale_cv`
6. `exp05f_dualtimescale_blackbox_carer_cv`

`exp05f_dualtimescale_blackbox_carer_cv` là biến thể black-box:
- giữ visit grounding
- giữ rationale và notes
- giữ dual-timescale branches
- giữ CARER alignment loss (`gamma=0.1`)
- bỏ concept bottleneck và clinical-prior alignment

Chạy experiment chính:

```bash
python run_sequence_carer_benchmark.py \
  --config configs/sequence_stroke_prediction_standard_carer_balanced_config.yaml \
  --experiment exp05_chrono_concept_carer_cv
```

Chạy một ablation ví dụ:

```bash
python run_sequence_carer_benchmark.py \
  --config configs/sequence_stroke_prediction_standard_carer_balanced_config.yaml \
  --experiment exp05b_chrono_concept_no_notes_cv
```

Chạy biến thể black-box dual-timescale:

```bash
python run_sequence_carer_benchmark.py \
  --config configs/sequence_stroke_prediction_standard_carer_balanced_config.yaml \
  --experiment exp05f_dualtimescale_blackbox_carer_cv
```

Output:
- `results/sequence_stroke_prediction_standard_carer_balanced/<experiment>/`

Thiết kế phương pháp:
- `docs/chrono_concept_carer_proposal.md`

### 4.11 Latent Temporal Evidence Grounding

Config:
- `configs/sequence_stroke_prediction_standard_carer_balanced_config.yaml`

Experiment chính:
- `exp06_lteg_cv`

Ý nghĩa:
- giữ visit-level structured/text grounding
- học `persistent` và `episodic` latent evidence streams
- dùng self-supervised temporal grounding losses
- không dùng `8 clinical concepts`
- không dùng `Framingham` hoặc `CHA2DS2-VASc` prior loss
- mặc định không dùng rationale để tránh phụ thuộc LLM-generated reasoning

Chạy experiment chính:

```bash
python run_sequence_carer_benchmark.py \
  --config configs/sequence_stroke_prediction_standard_carer_balanced_config.yaml \
  --experiment exp06_lteg_cv
```

Ablation tối thiểu không dùng self-supervised losses:

```bash
python run_sequence_carer_benchmark.py \
  --config configs/sequence_stroke_prediction_standard_carer_balanced_config.yaml \
  --experiment exp06a_lteg_no_ssl_cv
```

Output:
- `results/sequence_stroke_prediction_standard_carer_balanced/<experiment>/`

Thiết kế phương pháp:
- `docs/latent_temporal_evidence_grounding_proposal.md`

### 4.12 Run evaluate when disrupt training:
```bash
/home/azureuser/anaconda3/envs/mimiciv/bin/python tools/evaluate_multihorizon_checkpoint.py \
  --config configs/sequence_ami_v2_1_existing_methods_config.yaml \
  --experiment exp02_ode_gat
```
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
Input: `sequence_npz` + `meta_csv` trong `configs/sequence_config.yaml`  
Output: `results_sequence/<exp>/final_summary.csv`, `predictions/preds_fold_*.csv`

5. `run_sequence_analysis.py`  
Input: `results_sequence/<exp>/predictions/preds_fold_*.csv`  
Output: `results_sequence/analysis/*`

6. `run_clinical_formula_benchmark.py`
Input: `patients.jsonl` cohort chuẩn + `configs/clinical_risk_formula_config.yaml`
Output: `results/sequence_stroke_prediction_standard_clinical_formulas/<exp>/final_summary.json`

7. `run_carer_xai.py`
Input: CARER checkpoint + `predictions/preds_fold_*.csv` + config CARER benchmark
Output: `results/sequence_stroke_prediction_standard_carer_balanced/<exp>/xai/*`

## 6) Luồng chạy khuyến nghị end-to-end

1. Chuẩn hóa dữ liệu tabular/multimodal (`tools/create_*`).
2. Train tabular (`main.py`).
3. Train text (`run_note_experiments.py`).
4. Train fusion (`run_fusion.py`).
5. Build sequence dataset bằng tool unified (`tools/build_sequence_data.py`).
6. Train 4 sequence experiments (`run_sequence_experiment.py`).
7. Chạy phân tích sequence (`run_sequence_analysis.py`).
8. Chạy benchmark công thức lâm sàng (`run_clinical_formula_benchmark.py`) nếu cần baseline rule-based.
9. Chạy XAI cho CARER/exp04 (`run_carer_xai.py`) khi đã có checkpoint.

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
