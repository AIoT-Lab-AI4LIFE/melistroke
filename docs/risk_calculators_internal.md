# Clinical Risk Formulas on the Internal Cohort

`run_risk_calculators.py` scores the three clinician formulas the doctors already use — Framingham 10-year stroke risk, CHA2DS2-VASc, and the Brain Care Score — on the internal recurrent-stroke cohort, and writes them into the same results tree as every model so the rows line up.

The formula code under `src/risk_calculators/` is a byte-identical copy of `risk_calculators/` on the `main` branch: `base_calculator.py`, `cha2ds2_vasc.py`, `framingham.py`, `brain_care.py`, `factory.py`, `metrics.py` and `feature_extractor.py`. Point tables, thresholds and eligibility rules are untouched, so a score here is the score the clinician's calculator produces. The one new file is `internal_adapter.py`, which reshapes an internal record into the MIMIC-IV schema the extractor was written for rather than editing the extractor.

## What the adapter bridges

The internal cohort has no OMR channel; the builder writes vital signs into the `labs` list as `vital_sbp`, `vital_dbp` and `vital_bmi`. The extractor reads blood pressure only from `visit["omr"]` and only as a single "SBP/DBP" string, so the adapter synthesises that entry. Without it Framingham is unscorable for every patient and Brain Care loses both its blood-pressure and BMI components; with it, systolic and diastolic pressure reach 94.2 percent of samples and BMI 94.8 percent.

Cholesterol and LDL are stored in mmol/L because the dataset was built with `--lab-units native`. Brain Care compares them against 190 and 70 mg/dL, and any mmol/L value clears both thresholds, which would hand every patient a free cholesterol point. The adapter applies the same conversion factor `build_internal_dataset.py` uses for `--lab-units mimic`. Framingham and CHA2DS2-VASc read no laboratory values and are untouched.

Notes are word-segmented for the PhoBERT-family encoder, so they are de-segmented before the extractor's keyword passes. The extractor's smoking patterns and smoking ICD codes are English and absent from this cohort, so a short Vietnamese pass runs afterwards, and only when the extractor already returned "unknown".

Diagnosis matching needs no adaptation. `_split_code` parses the `version:CODE` form the internal builder already writes, so every ICD rule works unchanged.

## Two gaps left open

There is no medication channel, so `hypertension_treatment` is False for all 4912 samples and Framingham always reads the untreated systolic-pressure table. For a treated hypertensive this understates the score. Left rather than guessed, because inferring treatment from Vietnamese narrative would put an invented variable inside a published formula.

Smoking is undocumented for 98.9 percent of samples: 50 current, 5 former or never, 4857 unknown. Framingham's own rule assumes non-current when it is unknown and records `smoking_undocumented_assumed_noncurrent`; Brain Care drops the component. Left-ventricular hypertrophy never appears in this cohort's codes, so Framingham's LVH term is always absent.

## Coverage, and why the rows have different denominators

| Formula | Eligible | Scorable | Reason |
|---|---:|---:|---|
| Framingham | 4912 (100%) | 4629 (94.2%) | 283 samples have no systolic blood pressure |
| Brain Care | 4912 (100%) | 4743 (96.6%) | 169 have none of the five observed components |
| CHA2DS2-VASc | 292 (5.9%) | 292 (5.9%) | defined only for atrial fibrillation |

CHA2DS2-VASc is not a general stroke-risk score and must not be read as one: it estimates stroke risk *given* atrial fibrillation, and only 292 samples qualify. Its row is computed on that subgroup and is not comparable to a row computed on 4912. Each run writes `eligibility.json` listing its scorable `sample_id`s so a model row can be restricted to the identical subset when a like-for-like number is needed.

## Protocol

A formula needs no training, so this is evaluation only. Fold membership still comes from `iter_grouped_cv_splits` with the settings read out of `configs/haced_internal.yaml`, which reproduces the same GroupKFold(5) test partition every model was scored on. Observation masks, horizon keys and the metric code are the repo's own. A calculator returns one risk per patient rather than one per horizon, so that single score is evaluated against each horizon's labels in turn; all three are oriented so larger means riskier.
