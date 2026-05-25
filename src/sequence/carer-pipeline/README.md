# CARER Pipeline

## Current Scope

This folder now supports a **MIMIC-IV longitudinal stroke prediction workflow** built around:

- `1 patient = 1 sample`
- `input_visits = v1..v(n-1)`
- `label_visit = vn`
- `labels.stroke` inferred from the ICD codes of `label_visit`

The recommended source dataset is:

- [data/stroke_prediction_standard](/mnt/disk1/aiotlab/minhnn225043/Stroke/mimic-iv/data/stroke_prediction_standard)

The current working steps are:

1. standard raw collection from MIMIC-IV
2. PrimeKG retrieval on that dataset
3. rationale generation on the full dataset or on a balanced subset

The legacy `step01_preprocess.py` and legacy training code are still present, but this README documents the **current MIMIC-IV stroke workflow**.

## Requirements

Install Python dependencies for this module:

```bash
pip install -r src/sequence/carer-pipeline/requirements.txt
```

## Data Access

### MIMIC-IV

You need credentialed access to:

- [MIMIC-IV v3.1](https://physionet.org/content/mimiciv/3.1/)
- [MIMIC-IV-Note v2.2](https://physionet.org/content/mimic-iv-note/2.2/)

The current configs expect local copies of:

- `hosp/*.csv.gz`
- `note/discharge.csv.gz`
- `note/radiology.csv.gz`

See:

- [config_collect.yaml](/mnt/disk1/aiotlab/minhnn225043/Stroke/mimic-iv/data/stroke_prediction_standard/config_collect.yaml)
- [config_carer_stroke.yaml](/mnt/disk1/aiotlab/minhnn225043/Stroke/mimic-iv/data/stroke_prediction_standard/config_carer_stroke.yaml)

### PrimeKG disease features

Step 02 requires:

- `data/primekg/disease_features.csv`

This is the disease text corpus used for retrieval.

## Recommended Workflow

### Step 01 — Collect Standard Stroke Dataset

Script:

- [step01_collect_standard.py](/mnt/disk1/aiotlab/minhnn225043/Stroke/mimic-iv/src/sequence/carer-pipeline/step01_collect_standard.py)

Command:

```bash
python src/sequence/carer-pipeline/step01_collect_standard.py \
  --config data/stroke_prediction_standard/config_collect.yaml
```

What it does:

- reads MIMIC-IV structured and note domains
- keeps patients with `min_visits >= 2`
- writes a canonical raw patient-level stroke dataset
- does **not** compute:
  - z-score
  - high/low flags
  - verbalized lab text
  - grouped risk-factor indicators

Output:

- `data/stroke_prediction_standard/patients.jsonl`
- `data/stroke_prediction_standard/train.jsonl`
- `data/stroke_prediction_standard/val.jsonl`
- `data/stroke_prediction_standard/test.jsonl`
- `data/stroke_prediction_standard/split.json`
- `data/stroke_prediction_standard/dataset_manifest.json`
- `data/stroke_prediction_standard/stats.json`

Per visit, the raw schema includes:

- `visit_id`
- `admit_time`
- `discharge_time`
- `visit_context`
- `demographics`
- `diagnoses_icd`
- `procedures_icd`
- `labs`
- `medications`
- `omr`
- `notes`
- `note_counts`

### Step 02 — PrimeKG Retrieval

Script:

- [step02_retrieval.py](/mnt/disk1/aiotlab/minhnn225043/Stroke/mimic-iv/src/sequence/carer-pipeline/step02_retrieval.py)

Command:

```bash
python src/sequence/carer-pipeline/step02_retrieval.py \
  --config data/stroke_prediction_standard/config_carer_stroke.yaml
```

What it does:

- builds the PrimeKG disease corpus from `disease_features.csv`
- embeds corpus documents with MedCPT
- builds visit-level queries from:
  - diagnosis names
  - abnormal lab findings inferred on the fly from raw values + reference ranges
- retrieves disease documents per visit
- appends:
  - `retrieved_docs`
  - `retrieval_by_query`

Output:

- `data/stroke_prediction_standard/patients_with_docs.jsonl`
- `data/stroke_prediction_standard/train_with_docs.jsonl`
- `data/stroke_prediction_standard/val_with_docs.jsonl`
- `data/stroke_prediction_standard/test_with_docs.jsonl`
- `data/stroke_prediction_standard/disease_corpus.jsonl`
- `data/stroke_prediction_standard/corpus_embeddings.npy`
- `data/stroke_prediction_standard/corpus_embeddings_title.npy`
- `data/stroke_prediction_standard/query_embeddings_<hash>.npy`

### Optional — Build a Balanced Pilot Subset

Script:

- [make_stroke_subset.py](/mnt/disk1/aiotlab/minhnn225043/Stroke/mimic-iv/src/sequence/carer-pipeline/make_stroke_subset.py)

Recommended for pilot rationale generation and quick experiments before running the full cohort.

Command:

```bash
python src/sequence/carer-pipeline/make_stroke_subset.py \
  --config data/stroke_prediction_standard/config_carer_stroke.yaml \
  --subset_output data/stroke_prediction_standard/balanced_binary_r1 \
  --sampling_mode balanced_binary \
  --negative_ratio 1.0
```

What it does:

- reads the split files produced by Step 01 / Step 02
- keeps all stroke-positive patients per split
- samples an equal number of stroke-negative patients per split
- writes both plain and `_with_docs` versions
- writes a subset config that points to the subset directory

Output directory example:

- [balanced_binary_r1](/mnt/disk1/aiotlab/minhnn225043/Stroke/mimic-iv/data/stroke_prediction_standard/balanced_binary_r1)

Files written there:

- `patients.jsonl`
- `patients_with_docs.jsonl`
- `train.jsonl`
- `train_with_docs.jsonl`
- `val.jsonl`
- `val_with_docs.jsonl`
- `test.jsonl`
- `test_with_docs.jsonl`
- `split.json`
- `subset_summary.json`
- `config_carer_stroke.yaml`
- `config_stroke_subset.yaml`

### Step 03 — Generate Rationales

Script:

- [step03_rationales.py](/mnt/disk1/aiotlab/minhnn225043/Stroke/mimic-iv/src/sequence/carer-pipeline/step03_rationales.py)

The script now reads the **standard raw schema** and builds CARER-style prompts from:

- demographics
- visit-level diagnosis names
- visit-level lab summaries
- note text from:
  - `notes.discharge`
  - `notes.radiology`
- retrieved PrimeKG docs

#### Transport

For the current Ollama-compatible gateway, the script uses:

- `backend: openai_compatible`
- `transport: curl`

This is intentional. The OpenAI SDK path was blocked by the gateway, while raw HTTP / curl-style requests succeeded.

Config fields:

- [config_carer_stroke.yaml](/mnt/disk1/aiotlab/minhnn225043/Stroke/mimic-iv/data/stroke_prediction_standard/config_carer_stroke.yaml)

Relevant keys:

```yaml
rationale:
  backend: openai_compatible
  transport: curl
  model: qwen3:latest
  base_url: https://ollama-cig04.devt.vn/v1
  request_timeout_sec: 120
```

#### Dry-run on a subset

```bash
python src/sequence/carer-pipeline/step03_rationales.py \
  --config data/stroke_prediction_standard/balanced_binary_r1/config_carer_stroke.yaml \
  --dry-run \
  --max-patients 50
```

#### Live-run small smoke test

```bash
python src/sequence/carer-pipeline/step03_rationales.py \
  --config data/stroke_prediction_standard/balanced_binary_r1/config_carer_stroke.yaml \
  --max-patients 5
```

#### Live-run full balanced subset

```bash
python src/sequence/carer-pipeline/step03_rationales.py \
  --config data/stroke_prediction_standard/balanced_binary_r1/config_carer_stroke.yaml
```

#### Resume after interruption

```bash
python src/sequence/carer-pipeline/step03_rationales.py \
  --config data/stroke_prediction_standard/balanced_binary_r1/config_carer_stroke.yaml \
  --resume
```

Output:

- `rationales.jsonl`
- `prompts.jsonl`
- `prompts_dryrun.jsonl` for dry-runs

Each rationale record:

```json
{
  "patient_id": 12345,
  "rationale": "...",
  "tokens_in": 3067,
  "tokens_out": 1654
}
```

## Sequence-Style CARER Benchmark Runs

The new benchmark training path for `stroke_prediction_standard` is now:

- [run_sequence_carer_benchmark.py](/mnt/disk1/aiotlab/minhnn225043/Stroke/mimic-iv/run_sequence_carer_benchmark.py)
- config:
  - [sequence_stroke_prediction_standard_carer_balanced_config.yaml](/mnt/disk1/aiotlab/minhnn225043/Stroke/mimic-iv/configs/sequence_stroke_prediction_standard_carer_balanced_config.yaml)

This runner uses:

- the balanced subset `balanced_binary_r1`
- `5-fold` stratified CV
- inner validation split
- sequence-style output folders under `results/`

### Existing CARER experiments

1. `exp01_carer_rationale_cv`
- structured history + rationale
- no direct raw-note branch

2. `exp02_carer_no_rationale_cv`
- structured history only
- rationale branch replaced with dummy rationale

3. `exp03_carer_rationale_rawtext_cv`
- structured history + direct raw-note branch + rationale
- raw notes are concatenated at patient level from `input_visits`

4. `exp04_timeaware_grounded_carer_hitanet_cv`
- **Time-Aware Grounded CARER**
- HiTANet-style structured backbone
- visit-level structured states `h_t`
- visit-level raw-note grounding
- visit-aware rationale grounding
- patient-level readout + patient-level alignment loss

### Run one fold first

```bash
python run_sequence_carer_benchmark.py \
  --config configs/sequence_stroke_prediction_standard_carer_balanced_config.yaml \
  --experiment exp04_timeaware_grounded_carer_hitanet_cv \
  --start-fold 1 \
  --end-fold 1
```

### Run full 5 folds

```bash
python run_sequence_carer_benchmark.py \
  --config configs/sequence_stroke_prediction_standard_carer_balanced_config.yaml \
  --experiment exp04_timeaware_grounded_carer_hitanet_cv
```

### Resume a later fold range after interruption

```bash
python run_sequence_carer_benchmark.py \
  --config configs/sequence_stroke_prediction_standard_carer_balanced_config.yaml \
  --experiment exp04_timeaware_grounded_carer_hitanet_cv \
  --start-fold 3 \
  --end-fold 5
```

## Current Status of Training

The current `train.py` and `utils.py` still reflect the older CARER tensor-building path and are **not yet the documented training path for `stroke_prediction_standard` in this README**.

In other words:

- Step 01: ready
- Step 02: ready
- balanced subset creation: ready
- Step 03: ready
- Step 04 on the new raw standard dataset: still to be wired cleanly in the same style

Until that wiring is finished, use this README as the source of truth for the data and rationale-generation steps only.

## Legacy Files Still Present

These files remain in the folder for legacy experiments and reference:

- `step01_preprocess.py`
- `config.yaml`
- `train.py`
- `utils.py`

They should not be confused with the new standard MIMIC-IV stroke collection path documented above.
