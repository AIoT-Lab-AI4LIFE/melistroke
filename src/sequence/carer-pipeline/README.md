# CARER Pipeline

---

## Requirements

```bash
pip install -r requirements.txt
```c

---

## Data Access

**MIMIC-III** — requires credentialed access via [PhysioNet](https://physionet.org/content/mimiciii/1.4/). Complete CITI training, sign the DUA, then place these files in `data/mimic3_raw/`:

```
ADMISSIONS.csv  PATIENTS.csv  DIAGNOSES_ICD.csv
D_ICD_DIAGNOSES.csv  LABEVENTS.csv  NOTEEVENTS.csv
```

Both `.csv` and `.csv.gz` are accepted.

**OpenAI API key** — needed for step 03. Add to `.env`:

```
OPENAI_API_KEY=sk-...
```

---

## Pipeline

### Step 01 — Preprocess

```bash
python step01_preprocess.py
```

Reads raw MIMIC-III CSVs. Filters to patients with ≥2 visits, processes lab values (median aggregation, outlier clipping, z-score normalisation, flag assignment), and splits into train/val/test.

**Output** — `data/output/`:
```
patients.jsonl          all patients
train.jsonl             70% split
val.jsonl               10% split
test.jsonl              20% split
icd9_vocab.json         ICD code → index mapping
lab_stats.json          per-lab mean / std
```

Each patient record:
```json
{
  "patient_id": 12345,
  "input_visits": [
    {
      "admit_time": "2101-01-01",
      "icd9_codes": ["428.0", "401.9"],
      "icd9_names": ["Congestive heart failure", "Essential hypertension"],
      "lab_values": [
        { "name": "creatinine", "value": 1.4, "z_value": 0.82,
          "flag": "high", "verbalized": "high creatinine, 1.4 mg/dL" }
      ],
      "demographics": { "age": 72, "gender": "M", "race": "WHITE" },
      "clinical_notes": "..."
    }
  ],
  "labels": {
    "heart_failure": 1,
    "diagnosis_codes": ["428.0"],
    "diagnosis_indices": [0]
  }
}
```

---

### Step 02 — Retrieval

```bash
python step02_retrieval.py
```

Downloads PrimeKG disease features automatically. Builds a disease corpus and embeds it with MedCPT. For each patient visit, retrieves relevant disease documents using two paths: ICD code names matched against title-only embeddings, lab findings matched against full prose embeddings. Appends retrieved docs to each visit.

**Output** — appended to each visit in `patients_with_docs.jsonl`:
```json
"retrieved_docs": [
  {
    "disease_name": "congestive heart failure",
    "similarity": 0.97,
    "text": "Failure of the heart to pump sufficient blood..."
  }
]
```

Also writes `{train,val,test}_with_docs.jsonl` splits.

---

### Step 03 — Rationale Generation

```bash
python step03_rationales.py --workers 8
```

Builds a prompt for each patient from their visit history and retrieved docs, calls GPT-3.5-turbo to generate a clinical chain-of-thought rationale, and writes results to disk. Workers run API requests in parallel. Completed patients are tracked by ID so runs can be interrupted and resumed freely.

Flags:
- `--workers N` — parallel API threads (default 8)
- `--dry-run` — build and inspect prompts without calling the API
- `--patient ID` — process a single patient

**Output** — `data/output/rationales.jsonl`:
```json
{ "patient_id": 12345, "rationale": "[Start Visit-level reasoning]\n- Visit 1 ..." }
```

A `prompts.jsonl` is also written with the exact prompt sent for each patient, including per-segment token counts.

---

### Step 04 — Train

```bash
python train.py                        # diagnosis prediction
python train.py --task heart_failure   # heart failure prediction
python train.py --resume checkpoints/best_diagnosis.pt
python train.py --no-rationale         # run without rationales (pipeline smoke test)
```

Loads the preprocessed splits and rationales, trains the CARER model, and evaluates on the test set using the best validation checkpoint. Metrics and per-epoch history are saved to `checkpoints/`.

**Output** — `checkpoints/`:
```
best_diagnosis.pt
best_heart_failure.pt
history_diagnosis.json
history_heart_failure.json
```