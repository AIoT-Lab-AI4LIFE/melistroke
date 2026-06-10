# Stroke Prediction Standard v2 Data Builder

## Purpose

This builder creates a leakage-aware multi-horizon stroke time-series cohort from raw MIMIC-IV and MIMIC-IV-Note:

```text
data/raw/physionet.org/files/mimiciv/3.1/hosp
data/raw/physionet.org/files/mimic-iv-note/2.2/note
```

The v2/v2.1 cohort is designed for the next paper-oriented roadmap:

- one sample per index admission,
- completed history visits strictly before `index_time`,
- multi-horizon labels,
- lab availability filtering,
- note availability filtering by `storetime` when available, otherwise `charttime`,
- hard-negative tags,
- leakage audit.

## Main Command

Run a full build:

```bash
/home/azureuser/anaconda3/envs/mimiciv/bin/python tools/build_stroke_v2_dataset.py \
  --mimiciv-hosp-root data/raw/physionet.org/files/mimiciv/3.1/hosp \
  --mimiciv-note-root data/raw/physionet.org/files/mimic-iv-note/2.2/note \
  --output-dir data/stroke_prediction_standard_v2_1 \
  --horizons 7,30,90,180,365 \
  --min-history-visits 1 \
  --max-history-visits 50 \
  --censoring-policy observed_only
```

The full build scans `labevents.csv.gz`, `discharge.csv.gz`, and `radiology.csv.gz`, so it can take a while.

## Smoke Test Commands

Core schema/label/split audit:

```bash
/home/azureuser/anaconda3/envs/mimiciv/bin/python tools/build_stroke_v2_dataset.py \
  --output-dir /tmp/stroke_v21_smoke_core \
  --max-patients 50 \
  --max-samples 50 \
  --skip-notes \
  --skip-labs \
  --skip-omr
```

Notes and note-leakage smoke:

```bash
/home/azureuser/anaconda3/envs/mimiciv/bin/python tools/build_stroke_v2_dataset.py \
  --output-dir /tmp/stroke_v21_smoke_notes \
  --max-patients 20 \
  --max-samples 20 \
  --skip-labs \
  --skip-omr
```

Lab aggregation smoke:

```bash
/home/azureuser/anaconda3/envs/mimiciv/bin/python tools/build_stroke_v2_dataset.py \
  --output-dir /tmp/stroke_v21_smoke_labs \
  --max-patients 20 \
  --max-samples 20 \
  --skip-notes \
  --skip-omr
```

## Outputs

The output directory contains:

```text
patients_multihorizon.jsonl
split.json
label_stats.json
hard_negative_tags.csv
leakage_audit.json
dataset_manifest.json
cohort_manifest.md
```

### `patients_multihorizon.jsonl`

Each row is one index-admission sample:

```text
history before index_time -> stroke labels at 7/30/90/180/365 days
```

Important fields:

- `sample_id`
- `patient_id` / `subject_id`
- `index_visit_id`
- `index_time`
- `input_visits`
- `labels`
- `label_masks`
- `event`
- `followup`
- `hard_negative_tags`
- `split`

### `labels`

Labels are cumulative over horizons:

```json
{
  "stroke_7d": 0,
  "stroke_30d": 1,
  "stroke_90d": 1,
  "stroke_180d": 1,
  "stroke_365d": 1
}
```

### `label_masks`

With `--censoring-policy observed_only`, a negative label is observed only if follow-up reaches that horizon. A positive label is always observed for horizons containing the event.

With `--censoring-policy assume_negative`, all non-events are treated as observed negatives.

## Leakage Rules

Input visits:

```text
history_visit.admittime < index_time
history_visit.dischtime < index_time
```

Historical ICD diagnoses are included only from completed admissions satisfying
the same history rule.

Labs:

```text
lab.charttime <= source_admission.dischtime
history lab aggregate last_charttime < index_time
```

Notes:

```text
availability_time = storetime if present else charttime
availability_time < index_time
```

If a note belongs to a historical admission but was stored after the index time, it is excluded and counted in:

```text
leakage_audit.json -> leakage.notes_excluded_after_index
```

The expected hard violations are:

```text
input_visit_time_violations = 0
input_visit_discharge_time_violations = 0
note_leakage_violations = 0
lab_future_violations = 0
```

## Full v2.1 Dataset Audit

This audit summarizes the full build produced with:

```bash
python tools/build_stroke_v2_dataset.py \
  --output-dir data/stroke_prediction_standard_v2_1
```

The build completed on 2026-05-24 with schema version
`stroke_prediction_standard_v2_1`.

### Cohort Size

| Quantity | Count |
|---|---:|
| Eligible subjects before availability filtering | 100,163 |
| Candidate index-admission samples considered | 322,576 |
| Samples skipped for insufficient available history | 1,067 |
| Final samples written | 321,509 |
| Patients with at least one final sample | 99,457 |

Only `1,067 / 322,576 = 0.33%` candidate samples were removed by the v2.1
availability rules. This is a small cost for a cleaner paper-facing cohort.

### Split Integrity

Splits are patient-level and have no patient overlap.

| Split | Patients | Samples |
|---|---:|---:|
| Train | 69,628 | 225,200 |
| Validation | 9,934 | 31,915 |
| Test | 19,895 | 64,394 |

Direct JSONL scan:

```text
patient_split_overlap = 0
```

### Leakage And Availability

The v2.1 build fixed the two remaining risks found in v2:

- history admissions that had not discharged before `index_time`,
- lab aggregates containing measurements charted after the source admission
  discharge or after the prediction index.

Full-build audit:

| Check | Count |
|---|---:|
| Input visit admit-time violations | 0 |
| Input visit discharge-time violations | 0 |
| Lab future violations | 0 |
| Note leakage violations | 0 |
| Notes excluded because availability was after index | 7,491 |

Feature filtering:

| Feature filter | Count |
|---|---:|
| Candidate lab rows | 14,850,761 |
| Lab rows excluded after source admission discharge | 6,767 |
| Lab rows kept | 14,843,994 |
| Aggregated lab concepts | 2,749,024 |

History visit placements excluded before sample construction:

| Reason | Count |
|---|---:|
| `discharge_at_or_after_index` | 2,131 |
| `admit_at_or_after_index` | 1 |

Independent full JSONL scan confirmed:

```text
bad_history_times = 0
bad_lab_times = 0
bad_note_meta_times = 0
label_monotonic_bad = 0
mask_monotonic_bad = 0
positive_mask_bad = 0
```

### Sequence And Follow-Up

History length remains suitable for a sequence-learning task:

| Statistic | History visits |
|---|---:|
| Mean | 5.43 |
| Median | 3 |
| p75 | 6 |
| p90 | 13 |
| p95 | 20 |
| p99 | 46 |
| Max | 50 |

The median gap from the latest history admission to the index admission is
about `90.7` days. The p10 gap is `8.86` days, so the cohort contains both
near-term longitudinal signals and longer historical patterns.

Follow-up is expectedly shorter for longer horizons:

| Statistic | Follow-up days |
|---|---:|
| Median | 268.75 |
| p75 | 1,165.67 |
| p90 | 2,382.38 |
| Max | 5,643.16 |

There are `69,287` samples with all label masks equal to zero. They are valid
under `observed_only` censoring, but training code should drop them or ensure
the masked loss gives them no contribution.

### Label Distribution

Observed prevalence increases monotonically with horizon, as expected for
cumulative labels.

| Horizon | Observed | Positive | Observed prevalence | Observed fraction |
|---|---:|---:|---:|---:|
| 7d | 252,222 | 5,863 | 2.32% | 78.45% |
| 30d | 226,390 | 6,494 | 2.87% | 70.41% |
| 90d | 202,627 | 7,521 | 3.71% | 63.02% |
| 180d | 181,762 | 8,490 | 4.67% | 56.53% |
| 365d | 152,740 | 9,861 | 6.46% | 47.51% |

Test-set positives are sufficient for stable evaluation:

| Horizon | Test observed | Test positive | Test prevalence |
|---|---:|---:|---:|
| 7d | 50,464 | 1,206 | 2.39% |
| 30d | 45,334 | 1,351 | 2.98% |
| 90d | 40,667 | 1,570 | 3.86% |
| 180d | 36,442 | 1,750 | 4.80% |
| 365d | 30,692 | 2,026 | 6.60% |

First positive horizon among 365d-positive samples:

| First positive horizon | Samples |
|---|---:|
| 7d | 5,863 |
| 30d only | 631 |
| 90d only | 1,027 |
| 180d only | 969 |
| 365d only | 1,371 |

This means 365d positives are dominated by short-term events. Models should
therefore use a real multi-horizon objective rather than treating the longest
horizon as a generic single binary label.

### Modality Coverage

Sample-level coverage is strong:

| Modality combination | Samples | Fraction |
|---|---:|---:|
| Any note | 272,491 | 84.75% |
| Any lab | 293,769 | 91.37% |
| Any OMR | 231,713 | 72.07% |
| Note + lab | 257,357 | 80.05% |
| Note + lab + OMR | 193,701 | 60.25% |

Visit-level coverage:

| Visit feature | Visits | Fraction of input visits |
|---|---:|---:|
| Any lab | 1,372,727 | 78.67% |
| Any note | 1,337,930 | 76.67% |
| Any OMR | 1,247,251 | 71.48% |

The final dataset is therefore suitable for multimodal time-series experiments,
not only code-only or diagnosis-only baselines.

### Hard-Negative And Risk-Strata Audit

Hard-negative tags in the full cohort:

| Tag | Samples |
|---|---:|
| `hard_negative_candidate` | 212,538 |
| `high_vascular_burden` | 174,998 |
| `severe_renal_burden` | 118,607 |
| `note_mentions_stroke_but_no_target` | 94,020 |
| `focal_neuro_symptom_without_target` | 70,983 |
| `prior_stroke_or_tia` | 41,238 |
| `stroke_ruleout_language` | 10,616 |
| `prior_intracranial_hemorrhage` | 5,747 |
| `traumatic_hemorrhage` | 4,565 |
| `prior_sah_subdural` | 2,975 |

`hard_negative_candidate` is intentionally a negative-only evaluation slice:
it should be used to measure false positives, not as a clinical risk stratum.
For clinical risk-stratified analysis, use the component tags.

365d observed risk by broad stratum:

| Stratum | Samples | Observed 365d | Positive 365d | 365d rate |
|---|---:|---:|---:|---:|
| Neither neuro nor comorbidity | 100,344 | 39,980 | 1,234 | 3.09% |
| Comorbidity only | 90,636 | 42,627 | 2,369 | 5.56% |
| Neuro only | 37,531 | 19,030 | 1,588 | 8.34% |
| Neuro + comorbidity | 92,998 | 51,103 | 4,670 | 9.14% |

Key component-tag 365d rates:

| Tag | Observed 365d | Positive 365d | Rate |
|---|---:|---:|---:|
| `prior_stroke_or_tia` | 20,990 | 3,626 | 17.27% |
| `stroke_ruleout_language` | 6,395 | 725 | 11.34% |
| `focal_neuro_symptom_without_target` | 39,286 | 3,527 | 8.98% |
| `note_mentions_stroke_but_no_target` | 52,754 | 4,589 | 8.70% |
| `high_vascular_burden` | 89,644 | 6,849 | 7.64% |
| `severe_renal_burden` | 60,921 | 4,443 | 7.29% |

These strata are clinically plausible: prior stroke/TIA is the strongest risk
slice, neuro-history slices are higher risk than vascular comorbidity alone,
and the lowest-risk group is the group with neither neuro nor comorbidity tags.

### Paper-Readiness Assessment

The v2.1 dataset is clean enough to freeze as the primary data protocol for
experiments:

- patient-level split is valid,
- temporal feature availability checks are clean,
- label and mask monotonicity are clean,
- test positives are sufficient at every horizon,
- multimodal coverage is high,
- hard-negative and clinical risk strata support meaningful XAI/error analysis.

Remaining caveats to state in the paper:

- Stroke labels are ICD-coded admission labels, not exact neurologic symptom
  onset times.
- `observed_only` censoring requires masked training/evaluation.
- Samples with all-zero masks should be ignored by the loss.
- The default target includes ICD-10 `I64`; report an optional sensitivity
  analysis with `--exclude-i64` if needed.
- This is a MIMIC-IV single-dataset protocol until external validation or
  multi-disease extensions are added.

## Stroke ICD Target Rules

Target stroke labels:

- ICD-10 hemorrhagic: `I60`, `I61`, `I62`
- ICD-10 ischemic: `I63`
- ICD-10 unspecified: `I64` by default
- ICD-9 hemorrhagic: `430`, `431`, `432`
- ICD-9 ischemic: `433.x1`, `434.x1`, `436`

Excluded from target but used for hard-negative/history tags:

- ICD-10 TIA: `G45`
- ICD-10 sequela/history: `I69`, `Z86.73`
- ICD-9 TIA: `435`
- ICD-9 late effects/history: `438`, `V12.54`
- traumatic intracranial hemorrhage: ICD-10 `S06.3-S06.6`, ICD-9 `851-853`

To exclude ICD-10 `I64` from target:

```bash
--exclude-i64
```

## Tests

Run helper logic tests:

```bash
/home/azureuser/anaconda3/envs/mimiciv/bin/python -m unittest tests/test_mimiciv_stroke_v2.py
```

These tests cover:

- ICD stroke/TIA/traumatic hemorrhage rules,
- cumulative multi-horizon labels,
- censoring masks,
- note leakage filtering,
- completed-history availability filtering,
- lab after-discharge filtering,
- hard-negative tags.

