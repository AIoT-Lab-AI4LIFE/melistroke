# Clinical Scores for Internal Stroke Admission-v3

`run_risk_calculators.py` evaluates three non-learned clinical comparators with
the cohort, masks, test folds, and metric code used by HACED. The definitions
live in the same unified config as the learned baselines:
`configs/baselines_stroke_internal_admission_v3.yaml`.

These are rank comparators, not calibrated 7/30/90-day models:

| Comparator | Valid scope in this run | Full-cohort coverage |
|---|---|---:|
| Framingham stroke profile | Age 55-84, stroke-free at baseline, required fields present | 188/2,579 (7.3%) |
| CHA2DS2-VASc | Documented atrial fibrillation and required fields present | 168/2,579 (6.5%) |
| Brain Care observed-component proxy | At least one of BP, HbA1c, total cholesterol, BMI, or smoking observed | 2,484/2,579 (96.3%) |

Framingham estimates first-stroke risk over ten years, not short-horizon
recurrence. CHA2DS2-VASc is an AF-specific point score. The Brain Care row is
explicitly a normalized five-component proxy because seven lifestyle/social
components are unavailable; it is not labeled as the official total score.
Therefore AUROC, AUPRC and Recall@FPR are retained, while Brier, ECE,
F1/precision/recall at a universal 0.5 threshold are set to NaN.

## Admission-v3 adapter

Only `input_visits` are read; the index/label visit is never used. The adapter:

- maps `visit.vitals` to the OMR representation expected by the shared feature
  extractor;
- preserves explicit mg/dL lipids and converts only explicit or conservative
  legacy mmol/L values;
- reads standardized ICD codes directly;
- detects smoking in both retained Vietnamese and faithful English notes;
- treats an antihypertensive name in the latest note as positive treatment
  evidence and records that assumption; absence is documented as unknown and
  assumed untreated for Framingham rather than called observed.

Framingham's CVD definition includes myocardial infarction, angina/coronary
insufficiency, heart failure, and peripheral vascular disease/intermittent
claudication. Its age/stroke-free eligibility is enforced. The Brain Care proxy
uses total cholesterol only; LDL is not substituted.

## Commands and artifacts

```bash
python run_risk_calculators.py --selftest

python run_risk_calculators.py \
  --config configs/baselines_stroke_internal_admission_v3.yaml
```

Use `--calculator framingham`, `--calculator cha2ds2_vasc`, or
`--calculator brain_care` to run one. Each output directory contains
`calculator_manifest.json`, `eligibility.json`, fold results, and pooled OOF
results. The root also contains feature coverage and per-sample formula inputs
for audit.

Definitions were checked against the official Framingham risk-function table,
the original CHA2DS2-VASc validation, and the published Brain Care component
table:

- https://www.framinghamheartstudy.org/fhs-for-researchers/fhs-risk-functions/stroke/
- https://pubmed.ncbi.nlm.nih.gov/20569748/
- https://www.frontiersin.org/journals/neurology/articles/10.3389/fneur.2023.1291020/full
