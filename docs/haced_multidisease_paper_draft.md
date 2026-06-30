# HACED: Horizon-Aware Acute-Chronic Evidence Decomposition for Multi-Horizon Clinical Time-Series Risk Prediction

> Draft manuscript for later LaTeX conversion. This document intentionally contains placeholders, TODO comments, and executable commands for experiments or analyses that are not yet complete. The proposed paper name uses **HACED** only; avoid using implementation names such as `haced_rank` in the manuscript.

## Current Completion State

| Component | Status | Notes |
|---|---:|---|
| Stroke dataset v2.1 | Done | Leakage-audited MIMIC-IV + MIMIC-IV-Note cohort. |
| AMI dataset v2.1 | Done | Same cohort protocol, disease-specific ICD target. |
| AKI dataset v2.1 | Done | Same cohort protocol, disease-specific ICD target. |
| Stroke external baselines | Done | LSTM, ODE-GAT, ETHOS-like, HiTANet, GT-BEHRT, KEDGN, CARER. |
| AMI external baselines | Partial | LSTM, ETHOS-like, HiTANet, CARER, HACED main available. GT-BEHRT/KEDGN not yet shown in results. |
| AKI external baselines | TODO | No `final_summary.json` found yet under AKI result dirs. |
| HACED main | Done for Stroke + AMI | Stroke `exp21`; AMI `exp21`; AKI TODO. |
| Paper-aligned HACED ablations | Partial | Stroke `w/o monotonic` done as `exp25`; other paper-clean ablations newly configured as `exp26-30`. |
| XAI | Done for Stroke main | Stroke main XAI available; AMI/AKI and final ablation XAI TODO. |

---

## Abstract

Accurate prediction of future clinical events from longitudinal electronic health records (EHRs) requires models that can reason across heterogeneous time scales. Near-term events are often driven by acute evidence, such as recent abnormal laboratory values or symptom-bearing notes, whereas longer-term risk is shaped by chronic comorbidity, historical disease burden, and persistent physiologic vulnerability. Existing EHR sequence models typically compress all history into a single patient representation or use generic temporal attention, making it difficult to align the model's prediction behavior with horizon-specific clinical reasoning.

We introduce **HACED**, a horizon-aware acute-chronic evidence decomposition model for multi-horizon clinical time-series prediction. HACED encodes completed historical visits from structured diagnoses, laboratory measurements, demographics, and clinical notes, then decomposes patient evidence into acute and chronic streams. A horizon-conditioned gate adaptively combines these streams for prediction horizons of 7, 30, 90, 180, and 365 days. The model is trained with a compact objective consisting of masked multi-horizon binary cross entropy, a monotonic horizon regularizer, a hard-negative ranking loss for clinically confusable negative cases, and a weak gate prior. We evaluate HACED on leakage-audited MIMIC-IV/MIMIC-IV-Note cohorts for stroke, acute myocardial infarction (AMI), and acute kidney injury (AKI).

On the completed stroke experiments, HACED improves macro-AUPRC from the strongest external baseline's 0.1170 to 0.1595, while improving macro-AUC from 0.7377 to 0.7556 and Recall@10%FPR from 0.3519 to 0.3936. On AMI, HACED improves macro-AUPRC from 0.1772 to 0.2015 and Recall@10%FPR from 0.4009 to 0.4404. Model-level explanations show a clinically coherent transition from acute-dominant predictions at 7 days to chronic-dominant predictions at 365 days, with zero observed gate-collapse rate in top-risk stroke explanations. These results suggest that horizon-conditioned evidence decomposition is a promising and interpretable direction for longitudinal clinical risk prediction.

<!-- TODO before final submission: update abstract after AKI, final ablations, paired bootstrap CIs, and full AMI/AKI XAI are complete. -->

---

## 1. Introduction

Clinical time-series prediction from EHRs is fundamentally a multi-scale problem. A patient may have a recent emergency admission with focal neurologic symptoms, abnormal coagulation labs, and notes mentioning stroke-like concerns, all of which may signal high short-term risk. The same patient may also carry a long history of vascular disease, renal burden, prior transient ischemic attacks, or chronic metabolic abnormalities, which influence risk over months rather than days. A single prediction horizon obscures these different mechanisms. A model that performs well at 365-day prediction may not be appropriate for 7-day triage, and a model that relies heavily on acute signals may over-predict long-term risk in clinically confusable negative cases.

Most EHR sequence models encode a patient's longitudinal record into a single latent state and attach either a binary classifier or a multi-label head. Transformer-based models improve temporal context modeling, graph-based methods incorporate code interactions, and multimodal CARER-style models incorporate notes and structured data. However, these approaches often leave the time-scale semantics implicit. They do not explicitly ask whether a prediction is being supported by acute evidence, chronic evidence, or historical target-like confounding. This limitation matters in clinical deployment: a high-risk prediction should be explainable not only by which features were attended to, but also by whether the model is reasoning from short-term deterioration or long-term burden.

This paper studies multi-horizon risk prediction for three clinically important events: stroke, AMI, and AKI. All tasks are built from the same leakage-aware MIMIC-IV/MIMIC-IV-Note protocol. Each sample is an index admission; the input consists only of completed prior admissions and features available strictly before the index time. Labels are cumulative event indicators over five future horizons: 7, 30, 90, 180, and 365 days, with observed-only censoring masks. This setting yields a realistic and challenging benchmark: event rates are low for stroke and AMI, censoring increases with horizon, and many negative patients contain disease mentions, prior events, or rule-out language that can fool naive models.

We propose **HACED**, a horizon-aware acute-chronic evidence decomposition model. HACED first encodes structured and note-derived visit representations. It then constructs two clinically motivated evidence streams: a chronic stream that summarizes persistent longitudinal burden through recurrent temporal encoding, and an acute stream that captures residual recent deviations after accounting for chronic state. A horizon-conditioned gate combines these streams differently for each future horizon. The resulting representation is passed to a multi-horizon BCE head. In addition, HACED uses hard-negative ranking to improve discrimination between true future events and clinically similar non-events, and a monotonic regularizer to reflect the cumulative nature of risk over longer horizons.

The contributions are:

1. **A leakage-aware multi-disease EHR prediction protocol.** We construct stroke, AMI, and AKI cohorts from MIMIC-IV and MIMIC-IV-Note using strict temporal availability rules for admissions, laboratory values, and notes, with patient-level splits and observed-only multi-horizon labels.
2. **HACED, a horizon-aware evidence decomposition architecture.** HACED separates acute and chronic longitudinal evidence and learns horizon-conditioned gates that adapt the evidence mixture across 7 to 365 days.
3. **A compact training objective for rare-event multi-horizon prediction.** HACED combines masked BCE, monotonic cumulative-risk regularization, hard-negative ranking, and a weak gate prior, avoiding the many-auxiliary-loss design that made earlier prototypes difficult to interpret and optimize.
4. **A model-level interpretability protocol.** We analyze modality ablations, acute/chronic gate trajectories, top-risk cases, hard-negative false positives, and false negatives to evaluate whether performance gains correspond to clinically plausible behavior.
5. **Empirical gains on completed stroke and AMI experiments.** HACED substantially improves discrimination over external baselines on stroke and AMI, while producing horizon-specific acute-to-chronic behavior on stroke XAI.

---

## 2. Related Work

### 2.1 Longitudinal EHR Sequence Modeling

Early EHR sequence models used recurrent networks over visits or codes to summarize patient history. Later approaches introduced time-aware recurrence, attention over visits, and hierarchical representations to handle irregular visit timing and variable-length histories. Transformer-based models such as BEHRT-style architectures improved long-range dependency modeling by representing codes and visits with self-attention. HiTANet-style models introduced explicit temporal attention mechanisms, combining local visit relevance with time-aware global attention. These methods are strong baselines for longitudinal prediction, but they usually learn a single patient representation per task and do not explicitly decompose evidence by clinical time scale.

### 2.2 Graph and Knowledge-Enhanced EHR Models

Graph-based EHR models use relationships among diagnoses, medications, labs, or clinical variables to encode medical structure. GT-BEHRT-style models use graph transformers inside visits to model code interactions before temporal aggregation. KEDGN-style models use knowledge-enhanced dynamic graphs to represent variable relationships over time. These approaches can improve local code or variable interactions, but their prediction head is generally not designed to explain how acute versus chronic evidence should vary across prediction horizons.

### 2.3 Multimodal EHR Prediction With Clinical Notes

Clinical notes contain rich context about symptoms, rule-out diagnoses, prior events, and clinician impressions. Multimodal models such as CARER-style architectures fuse structured EHR features with note encoders. In our setting, notes are especially important because hard-negative cases often contain target mentions without future target events. However, adding notes increases leakage risk: note `storetime` or `charttime` must be strictly before the prediction index. Our dataset builder enforces this temporal availability rule.

### 2.4 Multi-Horizon and Time-to-Event Prediction

Clinical risk is often cumulative over time: the probability of an event within 365 days should not be lower than the probability within 30 days under the same event definition and observation policy. Survival models directly parameterize time-to-event risk, while multi-horizon binary heads are easier to compare fairly with common baselines. HACED uses the latter for experimental fairness, but introduces a monotonic regularizer to respect cumulative horizon structure.

### 2.5 Interpretability and Error Analysis

Post-hoc feature importance alone is often insufficient for clinical models. A model can attend to clinically relevant tokens but still fail by over-weighting historical mentions or target-like confounders. We therefore evaluate explanations at multiple levels: modality ablation, structured-group ablation, visit attention, stream-gate behavior, hard-negative false positives, and false negatives. This paper treats interpretability as a behavioral diagnostic rather than as a decorative afterthought.

<!-- TODO: replace generic related-work language with exact citations and BibTeX keys. Candidate citation families: RETAIN, Dipole, GRAM, BEHRT, Med-BERT, HiTANet, CARER, GT-BEHRT, KEDGN, MOTOR/time-to-event foundation models, clinical Longformer, MIMIC-IV, MIMIC-IV-Note. -->

---

## 3. Problem Formulation

For each patient sample, let the input history be a sequence of completed visits

\[
\mathcal{V} = \{v_1, v_2, \ldots, v_T\}, \quad T \leq 50,
\]

where each visit occurs strictly before the prediction index time. Each visit contains diagnosis codes, laboratory aggregates, elapsed time features, optional note text, and demographic context. The prediction target is a disease-specific event type \(d\), with cumulative future horizons

\[
\mathcal{H} = \{7, 30, 90, 180, 365\}\; \text{days}.
\]

For each horizon \(k\), the label is

\[
y_k = \mathbb{1}\{\text{first future event of type } d \text{ occurs within horizon } h_k\},
\]

and the observation mask \(m_k \in \{0,1\}\) indicates whether the label is observed under the observed-only censoring policy. Positive labels are observed for all horizons containing the event; negative labels are observed only if the patient's follow-up reaches the corresponding horizon. The model predicts

\[
\hat{p}_k = P(y_k = 1 \mid \mathcal{V}), \quad k=1,\ldots,5.
\]

The primary metrics are macro-AUPRC, macro-AUC, Recall@FPR thresholds, Brier score, and expected calibration error (ECE), all computed over observed horizon labels.

---

## 4. Data

### 4.1 Source Data

We use MIMIC-IV hospital data and MIMIC-IV-Note. The raw sources include admissions, patients, diagnoses, laboratory events, outpatient measurement records, discharge notes, and radiology notes. Each prediction sample is an index admission. The model input is all available historical admissions satisfying:

\[
\text{history.admittime} < \text{index\_time}, \quad
\text{history.dischtime} < \text{index\_time}.
\]

Notes are included only if

\[
\text{availability\_time} = \text{storetime if available else charttime} < \text{index\_time}.
\]

Laboratory values are included only if charted no later than the source admission discharge time and before the prediction index.

### 4.2 Task Definitions

We evaluate three event families:

| Task | Target ICD Families | Related Non-Target Signals |
|---|---|---|
| Stroke | ICD-10 `I60-I64`; ICD-9 `430`, `431`, `432`, `433.x1`, `434.x1`, `436` | TIA, stroke history/sequelae, traumatic hemorrhage, rule-out stroke language. |
| AMI | ICD-10 `I21`, `I22`; ICD-9 `410` | Angina, chronic ischemic disease, old MI, CABG/PCI status, chest pain/troponin signals. |
| AKI | ICD-10 `N17`; ICD-9 `584` | CKD, dialysis, renal failure, resolved/rule-out AKI language. |

### 4.3 Cohort Statistics

All three tasks use the same sample construction protocol and patient-level split. Disease labels differ by target ICD rules.

| Quantity | Value |
|---|---:|
| Eligible subjects | 100,163 |
| Candidate index admissions | 322,576 |
| Skipped for insufficient available history | 1,067 |
| Final samples | 321,509 |
| Train samples | 225,200 |
| Validation samples | 31,915 |
| Test samples | 64,394 |
| Median history visits | 3 |
| 75th percentile history visits | 6 |
| 95th percentile history visits | 20 |
| Maximum history visits | 50 |
| Samples with any note | 272,491 (84.75%) |
| Visits with any note | 1,337,930 (76.67%) |
| Lab rows kept after leakage filtering | 14,843,994 |
| Aggregated lab concepts | 2,749,024 |

### 4.4 Label Statistics

| Task | Horizon | Observed | Positive | Observed Prevalence |
|---|---:|---:|---:|---:|
| Stroke | 7d | 252,222 | 5,863 | 2.32% |
| Stroke | 30d | 226,390 | 6,494 | 2.87% |
| Stroke | 90d | 202,627 | 7,521 | 3.71% |
| Stroke | 180d | 181,762 | 8,490 | 4.67% |
| Stroke | 365d | 152,740 | 9,861 | 6.46% |
| AMI | 7d | 252,372 | 8,563 | 3.39% |
| AMI | 30d | 226,714 | 9,488 | 4.19% |
| AMI | 90d | 203,206 | 11,070 | 5.45% |
| AMI | 180d | 182,861 | 12,677 | 6.93% |
| AMI | 365d | 154,765 | 15,031 | 9.71% |
| AKI | 7d | 257,427 | 50,957 | 19.79% |
| AKI | 30d | 238,148 | 57,236 | 24.03% |
| AKI | 90d | 222,038 | 66,278 | 29.85% |
| AKI | 180d | 208,561 | 74,055 | 35.51% |
| AKI | 365d | 190,575 | 83,756 | 43.95% |

### 4.5 Leakage Audit

All three tasks have the same leakage audit profile:

| Check | Count |
|---|---:|
| Input visit admit-time violations | 0 |
| Input visit discharge-time violations | 0 |
| Lab future violations | 0 |
| Note leakage violations | 0 |
| Notes excluded because availability was after index | 7,491 |

This audit is important for the paper because MIMIC-IV notes can be stored after an admission event. Using note text without availability filtering would create target leakage.

---

## 5. Method: HACED

### 5.1 Overview

HACED is designed around the clinical assumption that different prediction horizons depend on different evidence time scales. Short-horizon risk should emphasize acute deviations and recent evidence; long-horizon risk should increasingly depend on chronic burden and persistent vulnerability. Rather than asking a single latent vector to represent all time scales, HACED explicitly builds acute and chronic evidence streams and lets each horizon learn its own mixture.

Let \(B\) be the batch size, \(T\) the maximum number of history visits, \(D\) the hidden dimension, and \(K=5\) the number of horizons.

Input tensors:

\[
X^{icd} \in \mathbb{R}^{B \times T \times C}, \quad
X^{lab} \in \mathbb{R}^{B \times T \times L}, \quad
M^{lab} \in \{0,1\}^{B \times T \times L},
\]

\[
\Delta \in \mathbb{R}^{B \times T \times 1}, \quad
M^{visit} \in \{0,1\}^{B \times T}, \quad
X^{demo} \in \mathbb{R}^{B \times D_{demo}}.
\]

Optional visit-level notes are tokenized as

\[
X^{note} \in \mathbb{N}^{B \times T \times S}, \quad
M^{note} \in \{0,1\}^{B \times T \times S}.
\]

### 5.2 Visit Encoding

A structured visit encoder maps diagnosis codes, lab values, lab masks, demographics, and elapsed-time features into visit states:

\[
S = \mathrm{Enc}_{struct}(X^{icd}, X^{lab}, M^{lab}, \Delta, M^{visit}, X^{demo}),
\]

where

\[
S \in \mathbb{R}^{B \times T \times d_s}.
\]

For models using notes, a frozen Clinical-Longformer encodes note tokens for each visit, and attention pooling aligns note context with structured visit states:

\[
N_t = \mathrm{Pool}_{note}(S_t, \mathrm{Longformer}(X^{note}_t)).
\]

The fused visit representation is

\[
H_t = W_v(S_t + \phi(N_t)), \quad H \in \mathbb{R}^{B \times T \times D}.
\]

A base patient state is obtained by time-aware visit attention from the structured backbone:

\[
z_{base} = \sum_{t=1}^{T} a_t H_t.
\]

### 5.3 Chronic Evidence Stream

The chronic stream models persistent longitudinal burden. HACED applies a GRU over visit states and uses time-aware attention:

\[
C_{1:T} = \mathrm{GRU}(H_{1:T}),
\]

\[
e^{chronic}_t = w_c^\top \tanh(W_c [C_t; \psi_t]),
\]

\[
a^{chronic}_t = \mathrm{masked\_softmax}(e^{chronic}_t), \quad
z_{chronic} = \sum_t a^{chronic}_t C_t.
\]

Here \(\psi_t\) contains normalized recency, visit position, and visit-validity features. The chronic stream is expected to capture stable disease burden, repeated abnormal labs, and long-running comorbid structure.

### 5.4 Acute Evidence Stream

The acute stream captures residual short-term deviations after accounting for prior chronic trajectory. HACED computes a previous-chronic projection and subtracts it from the current visit state:

\[
\tilde{C}_t = \mathrm{shift}(C_t), \quad
R_t = H_t - W_r \tilde{C}_t.
\]

Acute attention is recency-biased:

\[
e^{acute}_t = w_a^\top R_t - \mathrm{softplus}(\lambda) \log(1 + \Delta_t),
\]

\[
a^{acute}_t = \mathrm{masked\_softmax}(e^{acute}_t), \quad
z_{acute} = \sum_t a^{acute}_t R_t.
\]

This encourages recent residual evidence to dominate short-horizon risk when clinically appropriate.

### 5.5 Historical Target-Like Stream

Earlier HACED prototypes included a third historical target-like stream intended to capture target mentions, prior related events, and rule-out language. Diagnostic experiments showed that the historical stream could improve some settings but also created behavior that was harder to defend for the final method. The selected main model therefore disables this stream:

\[
z_{historical} = 0.
\]

We keep the notation in equations for implementation compatibility, but the paper's main HACED model uses only acute and chronic evidence.

<!-- Important manuscript decision: do not present the old historical-stream variants as main ablations. They are internal design explorations. -->

### 5.6 Horizon-Conditioned Evidence Gate

For each horizon \(h_k\), HACED learns a horizon embedding \(e_k \in \mathbb{R}^{D}\). A gate network predicts the mixture over evidence streams:

\[
\alpha_k = \mathrm{softmax}\left(\mathrm{MLP}_{gate}([z_{chronic}, z_{acute}, z_{historical}, z_{base}, g, e_k])\right),
\]

where \(g\) summarizes history length, mean/max recency, note availability, and target-like feature density. With the historical stream disabled, its gate component is masked out and the remaining acute/chronic weights are normalized.

The horizon-specific evidence state is

\[
z_k = \alpha_{k,c} z_{chronic} + \alpha_{k,a} z_{acute}.
\]

### 5.7 Prediction Head

For each horizon, the classifier receives the horizon-specific evidence state, the two stream states, the horizon embedding, and a target query vector:

\[
r_k = [z_k; z_{chronic}; z_{acute}; z_{historical}; e_k; q].
\]

The prediction is

\[
\ell_k = \mathrm{MLP}_{bce}(r_k), \quad
\hat{p}_k = \sigma(\ell_k).
\]

This is intentionally the same multi-horizon BCE head family used by fair baselines, rather than a survival head, so that improvements are attributable to representation and training objective rather than to an incompatible task formulation.

### 5.8 Training Objective

HACED uses four loss terms:

\[
\mathcal{L} = \mathcal{L}_{BCE} + \lambda_{mono}\mathcal{L}_{mono} + \lambda_{rank}\mathcal{L}_{rank} + \lambda_{gate}\mathcal{L}_{gate}.
\]

#### Masked Multi-Horizon BCE

\[
\mathcal{L}_{BCE} = -\frac{1}{\sum_{i,k} m_{ik}} \sum_{i,k} m_{ik}\left[w_k y_{ik}\log \hat{p}_{ik} + (1-y_{ik})\log(1-\hat{p}_{ik})\right],
\]

where \(w_k\) is the positive class weight estimated from the training split for horizon \(k\).

#### Monotonic Horizon Regularization

Since labels are cumulative across horizons, risk should be non-decreasing:

\[
\mathcal{L}_{mono} = \frac{1}{B(K-1)}\sum_{i=1}^B\sum_{k=1}^{K-1}\max(0, \hat{p}_{i,k} - \hat{p}_{i,k+1}).
\]

#### Hard-Negative Pair Ranking

For each horizon, let \(\mathcal{P}_k\) be observed positives and \(\mathcal{N}^{hard}_k\) be observed negative samples with target-like confounding tags. The ranking loss is

\[
\mathcal{L}_{rank} = \frac{1}{K}\sum_k \mathbb{E}_{i\in\mathcal{P}_k, j\in\mathcal{N}^{hard}_k}
\max(0, \gamma - \hat{p}_{ik} + \hat{p}_{jk}).
\]

This term directly addresses a common clinical failure mode: non-event patients with prior target mentions, rule-out language, or related disease history receiving high predicted risk.

#### Weak Gate Prior

A weak KL penalty encourages broad acute-to-chronic behavior while still allowing data-driven gates:

\[
\mathcal{L}_{gate} = \frac{1}{BK}\sum_{i,k}\mathrm{KL}(\pi_k \;||\; \alpha_{ik}),
\]

where \(\pi_k\) gives more acute mass to short horizons and more chronic mass to long horizons. The gate prior is intentionally weak and is tested in ablation.

---

## 6. Experimental Setup

### 6.1 Splits and Training

All experiments use the fixed patient-level split from the v2.1 cohort. We train with one fold because the split is fixed for all methods and test-set size is large. Model selection uses validation macro-AUPRC. Evaluation is performed on the held-out test split using the best validation checkpoint.

Training hyperparameters for HACED:

| Hyperparameter | Value |
|---|---:|
| Epochs | 50 |
| Early stopping patience | 5 |
| Batch size | 4 |
| Learning rate | 1e-4 |
| Weight decay | 1e-5 |
| Gradient clipping | 1.0 |
| Max visits | 50 |
| Note tokens per visit | 384 |
| Clinical note encoder | Clinical-Longformer, frozen |
| Hidden dimension | 256 |
| ICD embedding dimension | 64 |
| Transformer heads | 4 |
| Transformer layers | 1 |
| Positive class weight | Auto per horizon |

### 6.2 Baselines

We compare against:

- LSTM sequence baseline.
- ODE-GAT temporal graph baseline.
- ETHOS-core-like convolutional sequence baseline.
- HiTANet temporal attention baseline.
- GT-BEHRT graph transformer EHR baseline.
- KEDGN knowledge-empowered dynamic graph baseline.
- CARER no-rationale multimodal baseline.

Internal custom prototypes such as LTEG and time-aware grounded variants are useful for development analysis but should not be included as main paper competitors, because they are not external SOTA baselines and would blur the contribution story.

### 6.3 Metrics

We report macro-averaged metrics across the five horizons:

- AUPRC: primary metric for rare-event discrimination.
- AUC: threshold-independent ranking metric.
- Recall@FPR5/10/20: clinically relevant sensitivity at controlled false-positive rates.
- Brier score: probabilistic accuracy.
- ECE: calibration.

For per-horizon analysis, we report the same metrics separately at 7, 30, 90, 180, and 365 days.

---

## 7. Main Results

### 7.1 Stroke

HACED improves stroke prediction over external baselines on discrimination and recall at controlled false-positive rates.

| Model | macro-AUPRC | macro-AUC | Recall@FPR5 | Recall@FPR10 | Recall@FPR20 | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|
| LSTM | 0.0713 | 0.6455 | 0.1309 | 0.2236 | 0.3667 | 0.0886 | 0.1021 |
| ODE-GAT | 0.0978 | 0.6986 | 0.1786 | 0.2809 | 0.4313 | 0.2119 | 0.3818 |
| ETHOS-like | 0.0801 | 0.6975 | 0.1403 | 0.2458 | 0.4306 | 0.1029 | 0.2002 |
| HiTANet | 0.1144 | 0.7301 | 0.2270 | 0.3519 | 0.4978 | 0.1710 | 0.2803 |
| GT-BEHRT | 0.1170 | 0.7377 | 0.2176 | 0.3391 | 0.5024 | 0.0615 | 0.1200 |
| KEDGN | 0.0949 | 0.6695 | 0.1977 | 0.3040 | 0.4552 | **0.0401** | **0.0266** |
| CARER no-rationale | 0.0997 | 0.7207 | 0.1673 | 0.2785 | 0.4588 | 0.0664 | 0.1193 |
| **HACED** | **0.1595** | **0.7556** | **0.2707** | **0.3936** | **0.5467** | 0.0405 | 0.0377 |

HACED improves macro-AUPRC by 36.4% relative to GT-BEHRT, the strongest external baseline by AUPRC. It also improves Recall@FPR10 relative to HiTANet, the strongest external baseline by that metric. KEDGN remains the best calibrated by Brier/ECE in this table, suggesting that future work should investigate calibration post-processing for HACED without sacrificing ranking quality.

### 7.2 Stroke Per-Horizon Results

| Horizon | AUPRC | AUC | Recall@FPR10 | Brier | ECE |
|---|---:|---:|---:|---:|---:|
| 7d | 0.1144 | 0.7603 | 0.4121 | 0.0237 | 0.0220 |
| 30d | 0.1368 | 0.7599 | 0.4086 | 0.0294 | 0.0275 |
| 90d | 0.1571 | 0.7579 | 0.3949 | 0.0381 | 0.0356 |
| 180d | 0.1758 | 0.7501 | 0.3800 | 0.0472 | 0.0440 |
| 365d | 0.2133 | 0.7496 | 0.3722 | 0.0643 | 0.0594 |

AUPRC increases with horizon because event prevalence increases. Recall@FPR10 is strongest at short horizons and decreases gradually for longer horizons, reflecting the increasing uncertainty of longer-term prediction.

### 7.3 AMI

| Model | macro-AUPRC | macro-AUC | Recall@FPR5 | Recall@FPR10 | Recall@FPR20 | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|
| LSTM | 0.1300 | 0.7065 | 0.1825 | 0.2994 | 0.4707 | 0.1036 | 0.1108 |
| ETHOS-like | 0.1551 | 0.7435 | 0.1957 | 0.3313 | 0.5044 | 0.1612 | 0.2766 |
| HiTANet | 0.1772 | 0.7729 | 0.2497 | 0.4009 | 0.5905 | 0.1514 | 0.2027 |
| CARER no-rationale | 0.1731 | 0.7838 | 0.2290 | 0.3923 | 0.5981 | 0.1293 | 0.1844 |
| **HACED** | **0.2015** | **0.7944** | **0.2791** | **0.4404** | **0.6294** | **0.0562** | **0.0526** |
| GT-BEHRT | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| KEDGN | TODO | TODO | TODO | TODO | TODO | TODO | TODO |

<!-- TODO: Run GT-BEHRT and KEDGN for AMI if they are intended as cross-task external baselines. -->

### 7.4 AMI Per-Horizon Results

| Horizon | AUPRC | AUC | Recall@FPR10 | Brier | ECE |
|---|---:|---:|---:|---:|---:|
| 7d | 0.1329 | 0.7922 | 0.4427 | 0.0331 | 0.0308 |
| 30d | 0.1617 | 0.7965 | 0.4485 | 0.0409 | 0.0386 |
| 90d | 0.1891 | 0.7948 | 0.4418 | 0.0521 | 0.0490 |
| 180d | 0.2218 | 0.7910 | 0.4294 | 0.0655 | 0.0612 |
| 365d | 0.3019 | 0.7975 | 0.4396 | 0.0895 | 0.0834 |

### 7.5 AKI

AKI has a higher observed prevalence than stroke and AMI, so the metric profile is expected to differ substantially. At the time of this draft, AKI HACED and baseline final summaries were not found in the result folders.

| Model | macro-AUPRC | macro-AUC | Recall@FPR5 | Recall@FPR10 | Recall@FPR20 | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|
| LSTM | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| ETHOS-like | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| HiTANet | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| CARER no-rationale | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| GT-BEHRT | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| KEDGN | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| **HACED** | TODO | TODO | TODO | TODO | TODO | TODO | TODO |

Commands to run HACED main and ablations for AKI:

```bash
for EXP in \
  exp21_haced_rank_no_historical \
  exp25_haced_rank_no_historical_no_monotonic \
  exp26_haced_rank_no_historical_no_hard_negative_rank \
  exp27_haced_rank_no_historical_no_gate_prior \
  exp28_haced_rank_no_historical_single_stream \
  exp29_haced_rank_no_historical_acute_only \
  exp30_haced_rank_no_historical_chronic_only
do
  python run_sequence_carer_multihorizon.py \
    --config configs/sequence_aki_v2_1_haced_rank_config.yaml \
    --experiment "$EXP"
done
```

---

## 8. Ablation Study

The final ablation suite should be centered on the selected HACED main model, which disables the historical stream. Ablations that re-enable the historical stream are internal design explorations and should not be presented as core paper ablations.

### 8.1 Planned Paper Ablations

| Variant | Config | Purpose | Expected Insight | Status |
|---|---|---|---|---|
| HACED full | `exp21_haced_rank_no_historical` | Main method | Acute/chronic decomposition + compact losses. | Done for Stroke + AMI; AKI TODO. |
| w/o monotonic | `exp25_haced_rank_no_historical_no_monotonic` | Test cumulative horizon constraint | Should reveal whether monotonicity stabilizes gates/ranking. | Stroke done; AMI/AKI TODO. |
| w/o hard-negative ranking | `exp26_haced_rank_no_historical_no_hard_negative_rank` | Test confounder discrimination | Should worsen hard-negative FP and/or Recall@FPR. | TODO. |
| w/o gate prior | `exp27_haced_rank_no_historical_no_gate_prior` | Test whether weak prior is needed | If performance/XAI is unchanged, remove gate prior from final method. | TODO. |
| single stream | `exp28_haced_rank_no_historical_single_stream` | Test architecture contribution | Should show whether acute/chronic decomposition matters beyond capacity. | TODO. |
| acute-only | `exp29_haced_rank_no_historical_acute_only` | Analyze short-term stream | Expected stronger short-horizon behavior but weaker long-horizon behavior. | Optional/Appendix. |
| chronic-only | `exp30_haced_rank_no_historical_chronic_only` | Analyze chronic stream | Expected weaker 7d behavior but competitive long-horizon behavior. | Optional/Appendix. |

### 8.2 Current Stroke Ablation Snapshot

Only the monotonic ablation is already paper-aligned with the selected main model. Older ablations `exp22-24` used the historical branch and should not be treated as final paper ablations.

| Variant | macro-AUPRC | macro-AUC | Recall@FPR10 | Brier | ECE | Comment |
|---|---:|---:|---:|---:|---:|---|
| HACED full (`exp21`) | 0.1595 | 0.7556 | 0.3936 | 0.0405 | 0.0377 | Main selected model. |
| w/o monotonic (`exp25`) | 0.1511 | 0.7545 | 0.3853 | **0.0399** | **0.0371** | Better calibration but worse ranking and worse top-risk behavior. |
| w/o hard-negative ranking (`exp26`) | TODO | TODO | TODO | TODO | TODO | Run newly configured paper-clean ablation. |
| w/o gate prior (`exp27`) | TODO | TODO | TODO | TODO | TODO | Decide whether gate prior belongs in final method. |
| single stream (`exp28`) | TODO | TODO | TODO | TODO | TODO | Most important architectural ablation. |
| acute-only (`exp29`) | TODO | TODO | TODO | TODO | TODO | Appendix stream-semantics ablation. |
| chronic-only (`exp30`) | TODO | TODO | TODO | TODO | TODO | Appendix stream-semantics ablation. |

Training commands for missing stroke ablations:

```bash
for EXP in \
  exp26_haced_rank_no_historical_no_hard_negative_rank \
  exp27_haced_rank_no_historical_no_gate_prior \
  exp28_haced_rank_no_historical_single_stream \
  exp29_haced_rank_no_historical_acute_only \
  exp30_haced_rank_no_historical_chronic_only
do
  python run_sequence_carer_multihorizon.py \
    --config configs/sequence_stroke_v2_1_haced_rank_config.yaml \
    --experiment "$EXP"
done
```

### 8.3 How To Interpret Each Ablation

The ablations should not be presented as a long checklist. Each should answer one reviewer-facing question:

- **w/o monotonic:** Does respecting cumulative risk matter? If performance falls or gate collapse increases, monotonicity is not only a mathematical constraint but a behavioral stabilizer.
- **w/o hard-negative ranking:** Does the model actually learn to separate true events from clinically similar negatives? This should be analyzed using hard-negative FP tags, not only macro-AUPRC.
- **w/o gate prior:** Is the weak clinical prior necessary? If removing it does not hurt metrics or XAI, the final method can be simplified to three losses.
- **single stream:** Is acute/chronic decomposition the core contribution? This is the most important architectural ablation.
- **acute-only/chronic-only:** Do streams correspond to meaningful time scales? These are strongest as appendix figures showing short-vs-long horizon tradeoffs.

---

## 9. Interpretability and Error Analysis

### 9.1 XAI Protocol

For each trained model, we run model-level and prediction-level explanations at an operating point defined by 10% false-positive rate. The important selection suite includes:

- top-risk cases,
- false negatives,
- false positives,
- borderline cases near the threshold,
- hard-negative false positives.

The main outputs are:

- modality ablation shares: structured vs notes,
- structured group ablation: ICD, labs, demographics, time,
- visit attention profiles,
- horizon-conditioned stream gate summaries,
- gate entropy and collapse diagnostics,
- hard-negative tag summaries.

### 9.2 Stroke HACED Gate Behavior

On top-risk stroke explanations, HACED exhibits a smooth acute-to-chronic transition across horizons:

| Horizon | TP in top-300 | FP in top-300 | Acute Gate | Chronic Gate | Collapse Rate | Structured Share | Note Share |
|---|---:|---:|---:|---:|---:|---:|---:|
| 7d | 88 | 212 | 0.722 | 0.278 | 0.000 | 0.529 | 0.471 |
| 30d | 106 | 194 | 0.630 | 0.370 | 0.000 | 0.532 | 0.468 |
| 90d | 117 | 183 | 0.478 | 0.522 | 0.000 | 0.506 | 0.494 |
| 180d | 125 | 175 | 0.314 | 0.686 | 0.000 | 0.509 | 0.491 |
| 365d | 136 | 164 | 0.208 | 0.792 | 0.000 | 0.513 | 0.487 |

This is the central interpretability result. The model uses acute evidence for short-term prediction and chronic evidence for long-term prediction without gate collapse. The transition is not merely imposed by the prior: it is observed in top-risk cases after training and should be compared against `w/o gate prior` and `single stream` ablations.

Suggested figure:

- **Figure 3:** Line plot of mean acute and chronic gate weights over horizons for top-risk, FP, FN, and hard-negative FP selections.
- Current source: `results/sequence_stroke_v2_1_haced_rank/exp21_haced_rank_no_historical/xai/all_folds/*/*/stream_gate_by_horizon.png` and `summary.json`.

### 9.3 Modality and Structured Group Contributions

In top-risk stroke explanations, structured and note modalities contribute comparably, with structured share around 0.51-0.53 and note share around 0.47-0.49. Within structured features, lab contributions dominate ICD and time features in top-risk cases, while time features become more important at longer horizons.

| Horizon | Labs Share | ICD Share | Time Share |
|---|---:|---:|---:|
| 7d | 0.634 | 0.196 | 0.122 |
| 30d | 0.617 | 0.206 | 0.126 |
| 90d | 0.573 | 0.202 | 0.173 |
| 180d | 0.566 | 0.197 | 0.185 |
| 365d | 0.538 | 0.179 | 0.227 |

This suggests that HACED is not simply a code-history model. It uses laboratory and note evidence substantially, and temporal features gain relevance as the prediction horizon increases.

Suggested figure:

- **Figure 4:** Stacked bar chart of modality shares and structured-group shares by horizon.

### 9.4 Hard-Negative False Positives

The most frequent hard-negative false-positive tags in stroke are target-like but non-event signals:

| Horizon | Most Frequent Hard-Negative FP Tags |
|---|---|
| 7d | note mentions stroke but no target; prior stroke/TIA; focal neuro symptom without target; high vascular burden |
| 30d | note mentions stroke but no target; prior stroke/TIA; focal neuro symptom without target; high vascular burden |
| 90d | note mentions stroke but no target; prior stroke/TIA; focal neuro symptom without target; high vascular burden |
| 180d | note mentions stroke but no target; prior stroke/TIA; focal neuro symptom without target; high vascular burden |
| 365d | note mentions stroke but no target; prior stroke/TIA; focal neuro symptom without target; high vascular burden |

This error pattern is clinically plausible: many false positives are not random; they are patients with prior or rule-out neurologic evidence and high vascular burden. The hard-negative ranking loss is intended to reduce this failure mode. The paper should report whether `exp26` increases these hard-negative FP scores or counts.

Suggested figure:

- **Figure 5:** Bar chart of hard-negative FP tag frequency for HACED vs `w/o hard-negative ranking`.

### 9.5 False Negatives

<!-- TODO: Add false-negative analysis after extracting representative FN summaries and local explanations. -->

Required analysis:

1. Compare FN vs TP modality shares.
2. Check whether FNs have weaker notes, fewer labs, shorter history, or lower target-like features.
3. Inspect top FN cases for each horizon and summarize clinical patterns.
4. Report whether acute-only/chronic-only ablations reveal missed short-term or long-term patterns.

Command:

```bash
python run_carer_xai.py \
  --config configs/sequence_stroke_v2_1_haced_rank_config.yaml \
  --experiment exp21_haced_rank_no_historical \
  --fold all \
  --horizon all \
  --selection fn \
  --threshold-strategy fpr \
  --target-fpr 0.10 \
  --max-samples 0 \
  --disable-visit-ablation
```

---

## 10. Additional Analyses Needed Before Submission

### 10.1 Paired Statistical Testing

The paper should include paired bootstrap confidence intervals or significance tests comparing HACED with the strongest external baselines using patient-level or sample-level resampling.

<!-- TODO: implement or run paired bootstrap over prediction CSVs. Report 95% CI for macro-AUPRC, macro-AUC, Recall@FPR10. -->

Suggested output table:

| Task | Comparison | Delta AUPRC | 95% CI | p-value |
|---|---|---:|---:|---:|
| Stroke | HACED - GT-BEHRT | TODO | TODO | TODO |
| Stroke | HACED - HiTANet | TODO | TODO | TODO |
| AMI | HACED - HiTANet | TODO | TODO | TODO |
| AMI | HACED - CARER | TODO | TODO | TODO |
| AKI | HACED - best baseline | TODO | TODO | TODO |

### 10.2 Calibration

KEDGN has better stroke Brier/ECE than HACED. This does not invalidate HACED's discrimination gains, but the paper should acknowledge the tradeoff and optionally apply calibration on validation predictions.

Potential analyses:

- temperature scaling,
- isotonic calibration per horizon,
- reliability plots by task and horizon,
- calibration stratified by hard-negative tags.

### 10.3 External Validity Across Diseases

The strongest claim will be that HACED is disease-agnostic: it improves not only stroke but also AMI and AKI. AMI currently supports this claim. AKI results are needed before making it a central claim.

---

## 11. Reproducibility Commands

### 11.1 HACED Main

Stroke:

```bash
python run_sequence_carer_multihorizon.py \
  --config configs/sequence_stroke_v2_1_haced_rank_config.yaml \
  --experiment exp21_haced_rank_no_historical
```

AMI:

```bash
python run_sequence_carer_multihorizon.py \
  --config configs/sequence_ami_v2_1_haced_rank_config.yaml \
  --experiment exp21_haced_rank_no_historical
```

AKI:

```bash
python run_sequence_carer_multihorizon.py \
  --config configs/sequence_aki_v2_1_haced_rank_config.yaml \
  --experiment exp21_haced_rank_no_historical
```

### 11.2 Paper Ablations

```bash
for CONFIG in \
  configs/sequence_stroke_v2_1_haced_rank_config.yaml \
  configs/sequence_ami_v2_1_haced_rank_config.yaml \
  configs/sequence_aki_v2_1_haced_rank_config.yaml
do
  for EXP in \
    exp25_haced_rank_no_historical_no_monotonic \
    exp26_haced_rank_no_historical_no_hard_negative_rank \
    exp27_haced_rank_no_historical_no_gate_prior \
    exp28_haced_rank_no_historical_single_stream \
    exp29_haced_rank_no_historical_acute_only \
    exp30_haced_rank_no_historical_chronic_only
  do
    python run_sequence_carer_multihorizon.py \
      --config "$CONFIG" \
      --experiment "$EXP"
  done
done
```

### 11.3 XAI For Paper

Full important-suite XAI for the selected stroke main model:

```bash
python run_carer_xai.py \
  --config configs/sequence_stroke_v2_1_haced_rank_config.yaml \
  --experiment exp21_haced_rank_no_historical \
  --fold all \
  --horizon all \
  --selection-suite important \
  --threshold-strategy fpr \
  --target-fpr 0.10 \
  --max-samples 0 \
  --disable-visit-ablation
```

For final paper ablations, run at least `max-samples 300` for speed:

```bash
for EXP in \
  exp25_haced_rank_no_historical_no_monotonic \
  exp26_haced_rank_no_historical_no_hard_negative_rank \
  exp27_haced_rank_no_historical_no_gate_prior \
  exp28_haced_rank_no_historical_single_stream
do
  python run_carer_xai.py \
    --config configs/sequence_stroke_v2_1_haced_rank_config.yaml \
    --experiment "$EXP" \
    --fold all \
    --horizon all \
    --selection-suite important \
    --threshold-strategy fpr \
    --target-fpr 0.10 \
    --max-samples 300 \
    --disable-visit-ablation
done
```

For AMI and AKI, use the corresponding config paths. If runtime is acceptable, use `--max-samples 0` for main models and `--max-samples 300` for ablations.

---

## 12. Discussion

The completed stroke and AMI results suggest that horizon-aware evidence decomposition is useful for longitudinal clinical prediction. HACED improves rare-event discrimination and recall at controlled false-positive rates, which are more clinically meaningful than accuracy or F1 at a default threshold. The interpretability analysis provides a coherent explanation for these gains: short-horizon predictions emphasize acute evidence, whereas long-horizon predictions emphasize chronic evidence. This behavior matches clinical intuition and is not visible in a standard single-stream model.

The hard-negative analysis highlights a key challenge in EHR prediction: many false positives are clinically reasonable near misses. Stroke false positives frequently contain prior stroke/TIA, target mentions without future target events, focal neurologic symptoms, and high vascular burden. These cases are exactly where a model must learn fine-grained distinctions between historical evidence, rule-out language, and true future events. HACED's hard-negative ranking loss is designed for this setting, but the final claim requires the newly configured `w/o hard-negative ranking` ablation.

The results also show limitations. HACED's stroke calibration is not the best among all baselines; KEDGN has lower Brier and ECE. This suggests that the current model prioritizes ranking and early detection over probability calibration. A final paper should either include calibration post-processing or present calibration as a limitation. Additionally, all experiments are currently single-dataset MIMIC-IV experiments. The multi-disease design improves internal generality, but external validation would be needed for deployment claims.

---

## 13. Limitations

1. **Single-source data.** All tasks are built from MIMIC-IV and MIMIC-IV-Note; external validation is not yet performed.
2. **ICD-coded outcomes.** Labels are based on future admission ICD codes, not adjudicated event onset times.
3. **Observed-only censoring.** Negative labels require sufficient follow-up; masked loss and evaluation are necessary.
4. **Calibration tradeoff.** HACED improves discrimination but is not always the best calibrated model on stroke.
5. **Note encoder cost.** Clinical-Longformer improves multimodal modeling but increases compute cost.
6. **Ablations incomplete.** Paper-clean ablations around the selected main model are newly configured and must be completed before final claims.

---

## 14. Conclusion

We present HACED, a horizon-aware acute-chronic evidence decomposition model for multi-horizon clinical event prediction. HACED is motivated by a simple clinical principle: different future horizons should depend on different time scales of evidence. On leakage-audited MIMIC-IV/MIMIC-IV-Note cohorts, HACED improves stroke and AMI discrimination over strong sequence, graph, temporal-attention, and multimodal baselines. Model-level explanations show clinically coherent acute-to-chronic gating over prediction horizons and expose meaningful hard-negative failure modes. Once AKI experiments, paper-aligned ablations, and statistical confidence intervals are complete, HACED will form a strong candidate for a top-tier machine learning paper on interpretable multi-horizon EHR time-series prediction.

---

## Appendix A. Tables To Update Before LaTeX

| Table/Figure | Current Status | Required Action |
|---|---|---|
| Main stroke table | Ready | Verify if custom internal baselines should stay out. |
| Main AMI table | Partial | Add GT-BEHRT/KEDGN if run. |
| Main AKI table | Empty | Run AKI baselines and HACED. |
| Ablation table | Partial | Run exp26-30 for stroke; run exp25-30 for AMI/AKI. |
| Gate behavior figure | Ready for stroke main | Regenerate polished plot from XAI JSON. |
| Hard-negative FP figure | Needs ablation comparison | Run XAI for exp26. |
| Calibration plots | TODO | Add reliability curves per task/horizon. |
| Statistical CI table | TODO | Run paired bootstrap. |

## Appendix B. Result File Map

Current key files:

```text
results/sequence_stroke_v2_1_haced_rank/exp21_haced_rank_no_historical/final_summary.json
results/sequence_stroke_v2_1_haced_rank/exp21_haced_rank_no_historical/results/test_metrics_by_horizon_fold_1.csv
results/sequence_stroke_v2_1_haced_rank/exp21_haced_rank_no_historical/xai/all_folds/all_horizons/top_risk_fpr10/summary.json
results/sequence_stroke_v2_1_haced_rank/exp21_haced_rank_no_historical/xai/all_folds/all_horizons/hard_negative_fp_fpr10/summary.json
results/sequence_ami_v2_1_haced_rank/exp21_haced_rank_no_historical/final_summary.json
results/sequence_ami_v2_1_haced_rank/exp21_haced_rank_no_historical/results/test_metrics_by_horizon_fold_1.csv
```

Dataset files:

```text
data/stroke_prediction_standard_v2_1/cohort_manifest.md
data/stroke_prediction_standard_v2_1/label_stats.json
data/stroke_prediction_standard_v2_1/leakage_audit.json
data/ami_prediction_standard_v2_1/cohort_manifest.md
data/ami_prediction_standard_v2_1/label_stats.json
data/ami_prediction_standard_v2_1/leakage_audit.json
data/aki_prediction_standard_v2_1/cohort_manifest.md
data/aki_prediction_standard_v2_1/label_stats.json
data/aki_prediction_standard_v2_1/leakage_audit.json
```
