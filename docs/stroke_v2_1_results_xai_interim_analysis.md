# Stroke v2.1 Interim Results and XAI Analysis

Date: 2026-06-06

This document summarizes the current experimental results and XAI findings for the
MIMIC-IV stroke multi-horizon prediction task. The goal is not to claim that the
current HACED-Surv method is paper-ready. The goal is to consolidate evidence,
identify failure modes, and define the next decision points while diagnostic
ablations are still running.

## Scope

Evaluated task:

- Dataset: `data/stroke_prediction_standard_v2_1`
- Prediction targets: stroke risk at 7, 30, 90, 180, and 365 days
- Split: fixed v2.1 split, fold 1
- Primary metrics: macro AUPRC, macro AUC, Recall@FPR10, Brier, ECE

Experiment groups currently available:

- Existing structured / sequence baselines:
  - `results/sequence_stroke_v2_1_existing_methods/exp01_lstm`
  - `results/sequence_stroke_v2_1_existing_methods/exp02_ode_gat`
  - `results/sequence_stroke_v2_1_existing_methods/exp03_ethos_corelike_cv`
  - `results/sequence_stroke_v2_1_existing_methods/exp04_hitanet`
  - `results/sequence_stroke_v2_1_existing_methods/exp05_gt_behrt`
  - `results/sequence_stroke_v2_1_existing_methods/exp06_kedgn`
- Existing CARER-family baselines:
  - `results/sequence_stroke_v2_1_carer_existing_methods/exp02_carer_no_rationale`
  - `results/sequence_stroke_v2_1_carer_existing_methods/exp04_timeaware_grounded_no_rationale`
  - `results/sequence_stroke_v2_1_carer_existing_methods/exp06_lteg`
- HACED-Surv:
  - `results/sequence_stroke_v2_1_haced_surv/exp10_haced_surv_full`
- Diagnostic ablation currently in progress:
  - `results/sequence_stroke_v2_1_haced_surv/exp11_haced_bce_full_head_ablation`

XAI status:

- Prediction-level XAI is available for the major baseline and HACED experiments.
- Model-level XAI is available for the important CARER-family experiments and
  HACED-Surv.
- Model-level XAI currently has the most useful mechanistic evidence.

## Main Result Summary

Current ranking by macro AUPRC:

| Method | Macro AUPRC | Macro AUC | Recall@FPR10 | Brier | ECE |
|---|---:|---:|---:|---:|---:|
| LTEG | **0.143952** | **0.743529** | **0.382615** | 0.041066 | 0.039220 |
| Timeaware grounded | 0.142984 | 0.736677 | 0.367817 | 0.040426 | 0.032412 |
| HACED-Surv | 0.137436 | 0.735310 | 0.371369 | **0.040210** | 0.036970 |
| GT-BEHRT | 0.116961 | 0.737707 | 0.339131 | 0.061542 | 0.119973 |
| HiTANet | 0.114372 | 0.730119 | 0.351858 | 0.171005 | 0.280308 |
| CARER no rationale | 0.099726 | 0.720673 | 0.278482 | 0.066428 | 0.119312 |
| ODE-GAT | 0.097759 | 0.698591 | 0.280875 | 0.211856 | 0.381779 |
| KEDGN | 0.094894 | 0.669522 | 0.303956 | **0.040084** | **0.026602** |
| ETHOS-corelike | 0.080148 | 0.697523 | 0.245843 | 0.102919 | 0.200190 |
| LSTM | 0.071322 | 0.645523 | 0.223574 | 0.088593 | 0.102120 |

Key result:

- LTEG is currently the strongest model by macro AUPRC, macro AUC, and
  Recall@FPR10.
- Timeaware grounded is very close to LTEG and has better calibration than LTEG.
- HACED-Surv has competitive calibration but does not beat LTEG or timeaware on
  ranking metrics.
- GT-BEHRT and KEDGN do not currently outperform the CARER-family methods in
  this setup.
- KEDGN has good Brier/ECE but weak ranking, suggesting conservative
  probabilities rather than useful risk ordering.

## Per-Horizon Pattern

Top three CARER-family methods:

| Horizon | Timeaware AUPRC | LTEG AUPRC | HACED-Surv AUPRC |
|---|---:|---:|---:|
| 7d | **0.101715** | 0.097190 | 0.100583 |
| 30d | **0.120673** | 0.116138 | 0.116095 |
| 90d | 0.139310 | **0.140307** | 0.135316 |
| 180d | 0.157250 | **0.162290** | 0.150786 |
| 365d | 0.195972 | **0.203838** | 0.184402 |

Per-horizon interpretation:

- AUPRC increases with horizon mainly because the event prevalence increases.
- AUC and Recall@FPR10 tend to decline slightly at longer horizons, reflecting
  the harder risk-ordering problem.
- HACED-Surv is near-competitive for 7d and 30d, but loses to LTEG more clearly
  at 90d, 180d, and 365d.
- This is not ideal for HACED-Surv because the method was designed to model
  chronic / historical evidence for longer horizons.

## Prediction-Level XAI: What It Adds

Prediction-level XAI gives casebook and operating-point evidence:

- threshold at FPR10
- TP, FP, FN, TN counts
- score distributions
- hard-negative FP counts
- selected case lists for top-risk, FP, FN, hard-negative FP, and borderline

It is useful for error profiling, but it is not sufficient to explain model
mechanism. The most important prediction-level evidence is the hard-negative FP
analysis.

Hard-negative FP counts at FPR10:

| Method | 7d | 30d | 90d | 180d | 365d |
|---|---:|---:|---:|---:|---:|
| Timeaware grounded | 3932 | 3556 | 3204 | 2902 | **2501** |
| LTEG | 4237 | 3829 | 3464 | 3081 | 2604 |
| HACED-Surv | 4298 | 3885 | 3490 | 3128 | 2645 |

Interpretation:

- HACED-Surv does not reduce hard-negative false positives compared with LTEG or
  timeaware.
- This is currently the strongest evidence against claiming that HACED-Surv
  solves historical target-like confounding.
- Timeaware is surprisingly strong on this error mode, especially at 180d and
  365d.

## Model-Level XAI: Mechanistic Insights

Model-level XAI includes:

- modality ablation: structured vs notes
- structured-group ablation: ICD, labs, demographics, time
- visit-level ablation and visit attention
- architecture-specific gates
- hard-negative tag aggregation
- selected explained cases

Important output files:

- `summary.json`
- `modality_summary.csv`
- `structured_group_summary.csv`
- `stream_gate_summary.csv`
- `visit_summary.csv`
- `hard_negative_summary.csv`
- `explained_cases.csv`
- `local_explanations.jsonl`
- `modality_share_mean.png`
- `visit_attention_mean.png`

### LTEG: Strong Metric, But Gate Collapse

Model-level XAI for LTEG shows:

- `episodic_share = 1.000`
- `persistent_share = 0.000`

This is consistent across horizons and selections.

Interpretation:

- LTEG is currently the best performing model, but its intended latent temporal
  evidence decomposition is not functioning as a balanced persistent / episodic
  mechanism.
- The model appears to route essentially all evidence through the episodic
  stream.
- This weakens LTEG as a mechanistically convincing method, even though it is a
  strong empirical baseline.

Useful evidence to cite:

- `results/sequence_stroke_v2_1_carer_existing_methods/exp06_lteg/xai/fold_1/stroke_365d/top_risk_fpr10/stream_gate_summary.csv`
- `results/sequence_stroke_v2_1_carer_existing_methods/exp06_lteg/xai/fold_1/stroke_365d/hard_negative_fp_fpr10/stream_gate_summary.csv`

### Timeaware Grounded: Strong, Stable, But Less Novel

Top-risk timeaware XAI shows:

- notes contribute around 0.52 to 0.56 of modality ablation share
- structured features contribute around 0.44 to 0.48
- labs dominate structured ablation, often around 0.65 to 0.70
- global / persistent-style gate is high, around 0.87 to 0.88 in top-risk cases

Interpretation:

- Timeaware uses both notes and structured data meaningfully.
- It is heavily driven by lab abnormalities and note evidence.
- Its good calibration and lower hard-negative FP suggest that the simpler
  time-aware representation is currently a robust baseline.
- However, it does not provide a strong new methodological story by itself.

Useful evidence to cite:

- `results/sequence_stroke_v2_1_carer_existing_methods/exp04_timeaware_grounded_no_rationale/xai/fold_1/stroke_365d/top_risk_fpr10/modality_summary.csv`
- `results/sequence_stroke_v2_1_carer_existing_methods/exp04_timeaware_grounded_no_rationale/xai/fold_1/stroke_365d/top_risk_fpr10/structured_group_summary.csv`
- `results/sequence_stroke_v2_1_carer_existing_methods/exp04_timeaware_grounded_no_rationale/xai/fold_1/stroke_365d/top_risk_fpr10/visit_summary.csv`

### HACED-Surv: Gate Has Signal, But The Method Is Not Yet Effective

HACED-Surv top-risk stream gates:

| Horizon | Acute | Chronic | Historical |
|---|---:|---:|---:|
| 7d | 0.430 | 0.506 | 0.064 |
| 30d | 0.485 | 0.447 | 0.068 |
| 90d | 0.228 | 0.699 | 0.072 |
| 180d | 0.164 | 0.750 | 0.086 |
| 365d | 0.135 | 0.764 | 0.101 |

Positive interpretation:

- HACED-Surv does not collapse like LTEG.
- The horizon-conditioned gate learns a plausible transition:
  - short horizons use more acute evidence
  - longer horizons use more chronic evidence
  - historical evidence rises slightly with horizon

Negative interpretation:

- Historical share remains low, around 6% to 10%.
- The branch designed to handle historical target-like confounding is
  under-utilized.
- Hard-negative FP is not reduced compared with LTEG or timeaware.
- Therefore, the current HACED-Surv implementation is not yet sufficient as a
  main paper method.

Useful evidence to cite:

- `results/sequence_stroke_v2_1_haced_surv/exp10_haced_surv_full/xai/fold_1/stroke_365d/top_risk_fpr10/stream_gate_summary.csv`
- `results/sequence_stroke_v2_1_haced_surv/exp10_haced_surv_full/xai/fold_1/stroke_365d/hard_negative_fp_fpr10/stream_gate_summary.csv`

### HACED-Surv Modality Pattern

HACED-Surv top-risk modality pattern:

- 7d: structured 0.495, notes 0.505
- 30d: structured 0.496, notes 0.504
- 90d: structured 0.494, notes 0.506
- 180d: structured 0.502, notes 0.498
- 365d: structured 0.564, notes 0.436

Structured-group pattern:

- labs dominate short and mid horizons
- demographics and time become more important at longer horizons
- ICD contribution is smaller than expected

Interpretation:

- HACED-Surv uses both notes and structured data.
- At long horizons, it shifts toward structured chronic/demographic/time
  evidence.
- The model is learning some horizon-dependent behavior, but this behavior has
  not translated into better ranking.

### False Negatives

False-negative model-level XAI shows very low median scores:

- Timeaware FN median score is around 0.0002 to 0.0004.
- LTEG FN median score is around 0.0008.
- HACED-Surv FN median score is around 0.0004.

Interpretation:

- Many FNs are not borderline errors.
- The model often assigns almost no risk to eventual positive cases.
- This suggests a representation / evidence extraction problem, not merely a
  threshold problem.
- Future work should inspect FN casebooks and determine whether these cases lack
  predictive signal, contain subtle note evidence, or reflect label-window
  ambiguity.

Useful evidence to cite:

- `*/xai/fold_1/stroke_*/fn_fpr10/explained_cases.csv`
- `*/xai/fold_1/stroke_*/fn_fpr10/summary.json`

## Visit-Level Pattern

Top-risk visit attention and visit ablation show that earlier retained visit
positions dominate, especially for short horizons.

HACED-Surv top-risk fused attention at visit position 1:

| Horizon | Visit 1 attention | Visit 1 ablation delta |
|---|---:|---:|
| 7d | 0.748 | 0.0402 |
| 30d | 0.661 | 0.0389 |
| 90d | 0.639 | 0.0410 |
| 180d | 0.551 | 0.0371 |
| 365d | 0.384 | 0.0270 |

Interpretation:

- Short-horizon predictions are highly concentrated on the first retained visit
  position.
- Longer-horizon predictions distribute attention more broadly across visits.
- Before writing this as "recent visit" or "earliest visit", verify the exact
  ordering of retained visits in the dataset and dataloader. The current wording
  should be "visit position 1 in the retained sequence" unless the order is
  confirmed.

Useful figures:

- `results/sequence_stroke_v2_1_haced_surv/exp10_haced_surv_full/xai/fold_1/stroke_365d/top_risk_fpr10/visit_attention_mean.png`
- equivalent `visit_attention_mean.png` files for LTEG and timeaware.

## Token-Level XAI Caveat

The current note token summaries are based on subword tokens. They are useful for
debugging, but not yet clean enough to show directly in a paper.

Observed tokens frequently point to neuro / hemorrhage / subdural language, but
because many tokens are fragments, paper figures should prioritize:

- modality ablation
- structured-group ablation
- stream gates
- visit attention
- hard-negative tags
- de-identified casebook summaries

Do not use raw token fragments as a central paper figure unless token aggregation
is improved.

## What To Show In An Internal Slide Or Paper Draft

Recommended tables and figures:

1. Main performance table:
   - macro AUPRC
   - macro AUC
   - Recall@FPR10
   - Brier
   - ECE

2. Per-horizon line plot:
   - AUPRC by horizon
   - Recall@FPR10 by horizon

3. Hard-negative FP table:
   - FP count at FPR10 for Timeaware, LTEG, HACED-Surv
   - optional comparison with GT-BEHRT and HiTANet

4. Gate figure:
   - LTEG persistent vs episodic collapse
   - HACED acute / chronic / historical across horizons

5. Modality ablation figure:
   - structured vs notes by horizon

6. Structured-group ablation figure:
   - ICD, labs, demographics, time

7. Visit attention figure:
   - attention and visit-ablation delta across visit positions

8. Casebook table:
   - one TP
   - one FN
   - one hard-negative FP
   - include model probability, horizon, hard-negative tags, top modality,
     top structured group, top visit position
   - avoid raw note text unless properly de-identified and approved.

## Current Interpretation For Method Development

The current results do not support using HACED-Surv as-is as the main method for
a top-tier submission.

However, the analysis gives a useful direction:

- LTEG is empirically strong but mechanistically collapsed.
- Timeaware is robust but methodologically less novel.
- HACED-Surv has a plausible horizon-conditioned gate but does not yet solve the
  hard-negative confounding problem.

Therefore, the next method iteration should not simply add complexity. It should
target the observed failure mode directly.

## Diagnostic Ablation Decision Rules

Priority ablations:

1. `exp11_haced_bce_full_head_ablation`
   - Question: is the survival head hurting ranking?
   - If BCE head beats HACED-Surv, then survival objective should be revised or
     replaced for the main method.

2. `exp09_haced_surv_no_historical`
   - Question: does the historical stream help or hurt?
   - If no-historical is equal or better, the current historical branch is not
     useful and needs redesign.

3. `exp08_haced_surv_no_counterfactual`
   - Question: are auxiliary / counterfactual losses helping?
   - If no-counterfactual is equal or better, the auxiliary objectives are
     likely misweighted or misaligned with ranking.

4. `exp07_timeaware_surv`
   - Question: does the survival head alone explain HACED behavior?
   - If timeaware-surv is close to HACED-Surv, the HACED decomposition is not
     adding enough value.

Current note on `exp11`:

- The log indicates that training has started and reached validation macro AUPRC
  around 0.1645 by epoch 2.
- This is not final test evidence.
- Do not draw a conclusion until `final_summary.json` and test metrics are
  available.

## Likely Next Method Direction

The most promising direction is not "HACED-Surv with more losses" in its current
form. The more promising direction is a revised method focused on:

**historical target-like confounding and hard-negative ranking.**

Possible method direction:

- Treat historical evidence as a confounder / suppressor / control signal rather
  than just another positive risk stream.
- Add an explicit hard-negative ranking objective:
  - true future stroke positives should rank above target-like historical
    negatives.
  - prior stroke / ICH / rule-out language without future stroke should be
    penalized if ranked too highly.
- Keep horizon-conditioned acute/chronic modeling because the gate behavior is
  plausible.
- Redesign the historical branch so it can reduce risk when evidence indicates
  prior or ruled-out events rather than incident future risk.
- Separate ranking performance from calibration:
  - optimize ranking with AUPRC / low-FPR surrogate objectives
  - calibrate probabilities after the ranking model is satisfactory.

Short name for this direction can remain HACED-v2 for now, but the real
contribution should be framed around:

> incident clinical risk prediction under historical target-like evidence
> confounding.

## Immediate Next Steps

1. Finish diagnostic ablations.
2. Compare each ablation against HACED-Surv, LTEG, and timeaware on:
   - macro AUPRC
   - macro AUC
   - Recall@FPR10
   - hard-negative FP
   - calibration
3. Run model-level XAI for any ablation that looks competitive.
4. Decide whether to:
   - abandon HACED-Surv as-is,
   - keep only part of it,
   - or redesign into a hard-negative / confounder-aware HACED-v2.
5. If HACED-v2 is pursued, implement it around the observed failure mode rather
   than adding broad architectural complexity.

