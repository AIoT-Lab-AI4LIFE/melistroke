# Method Blueprint: HACED-Surv

## 1. Short Thesis

`HACED-Surv` stands for:

```text
Horizon-Aware Counterfactual Evidence Decomposition for Censored Clinical Time Series
```

The method targets leakage-safe multi-horizon clinical forecasting from longitudinal EHR histories. The first disease domain is stroke prediction on MIMIC-IV v2.1, but the design should later generalize to other target conditions by changing the target-condition embedding and label builder.

The central paper claim is:

```text
Clinical time-series models often confuse future event risk with three mixed
signals: chronic disease burden, recent acute evidence, and historical
target-like confounders. HACED-Surv separates these evidence types and trains
the separation with counterfactual temporal interventions under a censored
survival objective.
```

This is intentionally stronger than `LTEG`. `LTEG` decomposes persistent and episodic evidence, but it still uses a masked BCE multi-horizon head and does not explicitly identify a historical target-like confounder stream. `HACED-Surv` changes the prediction head to interval survival hazards and adds counterfactual objectives that test whether the model reacts to time and history in clinically meaningful ways.

## 2. Task And Dataset Contract

The primary dataset is:

```text
data/stroke_prediction_standard_v2_1/patients_multihorizon.jsonl
```

Each row is one index-admission sample:

```text
completed history before index_time -> future stroke risk after index_time
```

Required sample fields:

```text
sample_id
patient_id / subject_id
index_visit_id
index_time
history_start_time
history_end_time
history_length
input_visits
index_visit
labels
label_masks
event
followup
hard_negative_tags
split
```

The input must obey the v2.1 leakage rules:

```text
history_visit.admittime < index_time
history_visit.dischtime < index_time
note availability_time < index_time
lab aggregate last_charttime < index_time
```

The output task remains multi-horizon cumulative risk:

```text
H = [7, 30, 90, 180, 365] days
K = 5 horizons
Y in {0,1}^{B x K}
M in {0,1}^{B x K}
```

where:

```text
Y[i,k] = 1 if the target stroke event happens within horizon H[k]
M[i,k] = 1 if the label is observed for horizon H[k]
```

The current task labels are cumulative:

```text
stroke_7d <= stroke_30d <= stroke_90d <= stroke_180d <= stroke_365d
```

The model output is also cumulative risk:

```text
R in [0,1]^{B x K}
R[:,0] <= R[:,1] <= R[:,2] <= R[:,3] <= R[:,4]
```

The difference from current BCE baselines is internal: `HACED-Surv` predicts interval hazards and derives cumulative risks from survival.

## 3. Default Dimensions

Current stroke v2.1 CARER-style setup:

```text
B  = batch size
T  = 50 max history visits
C  = 257 ICD input dimension               # top 256 ICD codes + OTHER
L  = 15 lab variables
D  = 8 demographic features                # age + male/female + 5 race buckets
S  = 384 note tokens per visit
N  = 768 Clinical-Longformer hidden size
d  = 64 shared visit embedding size
Hh = 256 HACED hidden size
K  = 5 horizons / survival intervals
R  = 3 evidence streams                    # chronic, acute, historical-confounder
G  = number of target-like weak visit features
```

Default horizons and survival interval boundaries:

```text
bounds = [0, 7, 30, 90, 180, 365]
intervals:
  k=1: (0, 7]
  k=2: (7, 30]
  k=3: (30, 90]
  k=4: (90, 180]
  k=5: (180, 365]

duration = [7, 23, 60, 90, 185] days
```

## 4. Input Tensors

For a batch of `B` samples:

```text
X_icd      in R^{B x T x C}
X_lab      in R^{B x T x L}
M_lab      in {0,1}^{B x T x L}
Delta_rev  in R^{B x T x 1}     # days from visit t to last history visit
Delta_fwd  in R^{B x T x 1}     # days since previous history visit
V          in {0,1}^{B x T}     # valid visit mask
x_demo     in R^{B x D}

note_ids   in N^{B x T x S}
note_mask  in {0,1}^{B x T x S}

Y          in {0,1}^{B x K}
M          in {0,1}^{B x K}
```

Survival-specific fields derived from JSON metadata:

```text
event_time_days[i] = event.days_to_event
censor_time_days[i] = followup.censor_time - index_time
```

For the 365-day task window:

```text
tau_i = min(event_time_days_i, 365)       if event occurs within 365 days
c_i   = min(censor_time_days_i, 365)      if no event occurs within 365 days
```

Hard-negative tags are sample-level binary metadata. They are used for auxiliary supervision, subgroup evaluation, and case analysis, but they must not be fed directly into the prediction pathway because `hard_negative_candidate` is label-derived.

```text
hard_negative_tags:
  prior_stroke_or_tia
  prior_intracranial_hemorrhage
  prior_sah_subdural
  traumatic_hemorrhage
  stroke_ruleout_language
  focal_neuro_symptom_without_target
  note_mentions_stroke_but_no_target
  high_vascular_burden
  severe_renal_burden
  hard_negative_candidate
```

For `HACED-Surv`, the dataset loader should also expose visit-level target-like weak features when possible:

```text
W_hist in {0,1 or R}^{B x T x G}
```

Suggested `G = 6` initial features:

```text
target_icd_family_t
prior_or_sequelae_icd_t
traumatic_intracranial_hemorrhage_t
note_target_mention_t
note_ruleout_language_t
focal_neuro_symptom_t
```

These can be derived from the same ICD and note regex rules already used by the v2.1 data builder. If visit-level `W_hist` is not implemented at first, a weaker version can broadcast sample-level hard-negative indicators across visits, but the paper version should prefer visit-level features.

## 5. Step-By-Step Pipeline

### Step 1: Structured Visit Encoding

The base structured encoder can reuse the current HiTANet-style CARER encoder.

For each visit:

```text
x_t = concat(
    X_icd[:,t,:],              # R^C
    X_lab[:,t,:],              # R^L
    M_lab[:,t,:],              # R^L
    x_demo,                    # R^D
    time features              # Delta_rev / Delta_fwd handled by encoder
)
```

The encoder returns:

```text
S_visit = StructuredEncoder(X_icd, X_lab, M_lab, Delta_rev, V, x_demo)

h_t^S   in R^{B x T x d}
h_*^S   in R^{B x d}
```

`h_t^S` is the structured representation for visit `t`; `h_*^S` is the global structured patient representation.

### Step 2: Visit-Level Note Grounding

Clinical notes are encoded per visit. The default implementation should freeze Clinical-Longformer in early experiments to keep GPU memory and optimization stable.

```text
E_note = ClinicalLongformer(note_ids, note_mask)
       in R^{B x T x S x N}
```

Project note token states to the visit dimension:

```text
K_note = W_K E_note                         # R^{B x T x S x d}
V_note = W_V E_note                         # R^{B x T x S x d}
Q_visit = W_Q h_t^S                         # R^{B x T x 1 x d}
```

Visit-to-note cross-attention:

```text
A_note = masked_softmax(Q_visit K_note^T / sqrt(d), note_mask)
       in R^{B x T x 1 x S}

c_t = A_note V_note
    in R^{B x T x d}
```

Fuse structured and note evidence:

```text
h_t = LayerNorm(h_t^S + Dropout(MLP_note(c_t)))
    in R^{B x T x d}
```

If a visit has no available note:

```text
note_mask[:,t,:] = 0
c_t = 0
h_t = LayerNorm(h_t^S)
```

### Step 3: Target-Condition Embedding

For the stroke-only version, the target id is always `stroke`. For multi-disease expansion, the target id changes per task.

```text
q_target = Embedding(target_id)
         in R^{Hh}
```

For stroke:

```text
target_id = 0
q_stroke in R^{Hh}
```

This target embedding is used by the historical target-like stream and the survival hazard head.

### Step 4: Project Visit States To HACED Hidden Space

```text
u_t = W_u h_t + b_u
    in R^{B x T x Hh}

u_* = W_* h_*^S + b_*
    in R^{B x Hh}
```

Optionally add a target-conditioned visit state:

```text
u_t^q = LayerNorm(u_t + W_q q_target)
      in R^{B x T x Hh}
```

For the first implementation, `u_t` is enough; `u_t^q` becomes useful when adding multi-disease targets.

## 6. Evidence Decomposition

HACED-Surv uses three evidence streams:

```text
z^C : chronic burden
z^A : acute trigger
z^H : historical target-like confounder
```

The intended semantics are:

```text
chronic   = slow disease burden and baseline vulnerability
acute     = recent changes or near-index clinical events
historical = target-like text/codes that may reflect history, rule-out,
             copied note mentions, or non-target neurological concern
```

### Step 5: Chronic Burden Stream

The chronic stream should be relatively insensitive to small shifts in the most recent visit timing.

```text
C_seq = GRU_C(u_1, ..., u_T)
      in R^{B x T x Hh}
```

Attention score:

```text
s_t^C = w_C^T tanh(W_C C_t + W_time phi_t^C)
      in R^{B x T}
```

where `phi_t^C` can include coarse longitudinal features:

```text
log1p(Delta_rev_t)
log1p(Delta_fwd_t)
visit_position_t / T
```

Masked attention:

```text
a^C = masked_softmax(s^C, V)
    in R^{B x T}
```

Chronic representation:

```text
z^C = sum_t a_t^C C_t
    in R^{B x Hh}
```

Expected behavior:

```text
a^C may attend to multiple historical visits
z^C should encode hypertension, diabetes, AFib, CKD, vascular burden,
prior comorbidities, age/race/sex context, and long-term severity
```

### Step 6: Acute Trigger Stream

The acute stream should emphasize recent residual evidence that is not explained by the chronic trajectory accumulated before the current visit.

First remove a shifted chronic baseline:

```text
C_prior_t = 0                 if t = 1
C_prior_t = C_{t-1}           otherwise

r_t = u_t - W_res C_prior_t
    in R^{B x T x Hh}
```

This avoids subtracting the same visit's newly observed evidence from itself. A current neurological change should remain visible to the acute stream instead of being absorbed into `C_t` before residualization.

Recency-aware acute score:

```text
s_t^A = w_A^T tanh(W_A r_t)
        - softplus(beta_A) * log1p(Delta_rev_t)
      in R^{B x T}
```

Masked attention:

```text
a^A = masked_softmax(s^A, V)
    in R^{B x T}
```

Acute representation:

```text
z^A = sum_t a_t^A r_t
    in R^{B x Hh}
```

Expected behavior:

```text
a^A should concentrate near the index time when recent neurological,
bleeding, hemodynamic, or acute admission evidence exists.
```

### Step 7: Historical Target-Like Confounder Stream

This is the key stream missing from ChronoConcept and LTEG.

Build per-visit historical target features:

```text
W_hist_t in R^G
```

Examples for stroke:

```text
prior stroke/TIA ICD
prior intracranial hemorrhage ICD
traumatic hemorrhage ICD
note says "history of CVA"
note says "rule out stroke"
note mentions focal neurological symptoms
```

Build a target-aware visit feature:

```text
g_t^H = concat(
    u_t,                         # R^{Hh}
    q_target,                    # R^{Hh}
    W_hist_t,                    # R^G
    log1p(Delta_rev_t),          # R^1
    visit_position_t / T         # R^1
)
```

Shape:

```text
g_t^H in R^{B x T x (2Hh + G + 2)}
```

Historical score:

```text
s_t^H = MLP_H(g_t^H)
      in R^{B x T}
```

Masked attention focuses on target-like historical evidence when it exists and falls back to the valid visit mask otherwise:

```text
M^H_t = V_t and indicator(||W_hist_t||_1 > 0)

if sum_t M^H_t = 0 for a patient:
    M^H = V

a^H = masked_softmax(s^H, M^H)
    in R^{B x T}
```

Historical target-like representation:

```text
z^H = sum_t a_t^H u_t
    in R^{B x Hh}
```

Expected behavior:

```text
z^H should identify target-like historical evidence, but the final survival
head should learn not to convert this stream directly into high short-term
future risk for hard-negative patients.
```

## 7. Horizon-Aware Stream Gate

For each survival interval `k`, create an interval embedding:

```text
e_k = Embedding(k)
    in R^{Hh}
```

Construct a patient time summary:

```text
rho = [
    log1p(mean_valid(Delta_rev)) / 10,
    log1p(max_valid(Delta_rev)) / 10,
    num_valid_visits / T,
    has_any_note,
    target_like_density
]
in R^5

target_like_density =
    mean_t indicator(||W_hist_t||_1 > 0) over valid visits
```

Gate input for interval `k`:

```text
g_input_k = concat(z^C, z^A, z^H, u_*, e_k, rho)
          in R^{B x (5Hh + 5)}
```

Three-way evidence gate:

```text
alpha_k = softmax(MLP_gate(g_input_k))
        in R^{B x 3}

alpha_k = [alpha_k^C, alpha_k^A, alpha_k^H]
```

Stacked over intervals:

```text
Alpha in R^{B x K x 3}
```

Interval-specific representation:

```text
z_k = alpha_k^C z^C + alpha_k^A z^A + alpha_k^H z^H
    in R^{B x Hh}
```

Stacked:

```text
Z_interval in R^{B x K x Hh}
```

Expected gate behavior:

```text
short intervals: alpha^A should be higher
long intervals:  alpha^C should increase
hard negatives:  alpha^H may be high for explanation, but hazard should
                 not become high unless acute/chronic evidence supports it

`hard_negative_candidate` is never part of `rho` or any predictor input.
```

## 8. Survival Head

HACED-Surv predicts interval hazards, not independent horizon logits.

For interval `k`:

```text
eta_k = MLP_hazard(concat(z_k, z^C, z^A, z^H, e_k, q_target))
      in R^{B x 1}

lambda_k = softplus(eta_k) + eps
         in R_{>0}^{B x 1}
```

Stacked:

```text
Lambda in R_{>0}^{B x K}
```

Here `lambda_k` is a piecewise-constant daily event rate for interval `k`.

Interval cumulative hazard:

```text
CH_k = lambda_k * duration_k
     in R^{B x K}
```

Cumulative hazard up to each horizon:

```text
CumHaz_k = sum_{j <= k} CH_j
         in R^{B x K}
```

Survival and cumulative risk:

```text
S_k = exp(-CumHaz_k)
    in (0,1]^{B x K}

R_k = 1 - S_k
    in [0,1)^{B x K}
```

Because `lambda_k > 0`, cumulative risk is monotonic by construction:

```text
R_7d <= R_30d <= R_90d <= R_180d <= R_365d
```

This removes the need for the BCE-style post-hoc monotonicity penalty used in LTEG.

## 9. Main Survival Loss

The primary loss is a censored piecewise exponential survival likelihood over the 0-365 day window.

For sample `i`, define:

```text
event_i = 1 if target event occurs within 365 days after index_time
tau_i   = days_to_event if event_i = 1
c_i     = observed censor/followup time if event_i = 0
```

Clamp time to the modeling window:

```text
t_i = min(tau_i, 365) if event_i = 1
t_i = min(c_i, 365)   if event_i = 0
```

Let `k(t_i)` be the interval containing `t_i`.

Partial cumulative hazard up to time `t_i`:

```text
Haz_i(t_i) =
    sum_{j < k(t_i)} lambda_{i,j} * duration_j
    + lambda_{i,k(t_i)} * (t_i - bound_{k(t_i)-1})
```

Event negative log-likelihood:

```text
L_event_i = Haz_i(t_i) - log(lambda_{i,k(t_i)} + eps)
```

Censored negative log-likelihood:

```text
L_censor_i = Haz_i(t_i)
```

Main survival loss:

```text
L_surv = mean_i [
    event_i * L_event_i
    + (1 - event_i) * L_censor_i
]
```

Important handling:

```text
If event_time is after 365 days, treat the sample as censored at 365
for this 365-day prediction window.

If censor_time is before a horizon, that horizon is masked in metric BCE
and the survival likelihood only contributes up to censor_time.
```

## 10. Auxiliary Horizon Calibration Loss

The model reports the same 5 cumulative risks as the current benchmark. To keep direct alignment with `labels` and `label_masks`, add a light masked calibration BCE over derived risks:

```text
P = clamp(R, eps, 1 - eps)

L_horizon =
    sum_{i,k} M_{i,k} * BCE(P_{i,k}, Y_{i,k})
    / sum_{i,k} M_{i,k}
```

This is not the main objective. It stabilizes training and makes the survival risks align with the exact horizon labels used by the existing evaluation code.

Recommended initial weight:

```text
alpha_horizon = 0.10
```

## 11. Counterfactual Training Objectives

The counterfactual losses are what make HACED-Surv more than an architectural variant.

### 11.1 Temporal Aging Counterfactual

Create a counterfactual copy by making recent evidence older without changing clinical content:

```text
X_age = temporal_age(X)
```

Initial intervention:

```text
For visits with Delta_rev_t <= recent_window:
    Delta_rev_t <- Delta_rev_t + shift_days

recent_window = 30 or 90 days
shift_days    = 180 days
```

The model is run twice, and the aged branch recomputes the time-aware structured encoder, patient attention, base state, and HACED evidence streams under the aged `Delta_rev`. Clinical content is unchanged; note token encodings may be reused, but the note-to-visit pooling query is recomputed from the aged visit states.

```text
R      = model(X)
R_age  = model(X_age)

D_age_k = R_k - R_age_k
```

Do not reuse the factual `u_*` / base state for `R_age`; otherwise the counterfactual is contaminated by factual temporal attention.

Expected behavior:

```text
Short-horizon risk should decrease more than long-horizon risk when acute
evidence is moved farther into the past.
```

Loss:

```text
L_age_order =
    mean_i ReLU(m_age - D_age_{7d} + D_age_{365d})
```

Optional short-horizon margin for observed positives with recent acute evidence:

```text
L_age_pos =
    mean_i A_i * Y_{i,30d} * M_{i,30d}
           * ReLU(m_short - D_age_{30d})
```

where `A_i` is a binary or soft indicator that recent acute evidence exists.

Combined:

```text
L_age = L_age_order + L_age_pos
```

Recommended initial weight:

```text
alpha_age = 0.05
```

### 11.2 Historical Target-Mask Counterfactual

Create a counterfactual copy by masking visit-level historical target-like weak features. The current implementation masks `W_hist` only; erasing note spans or raw codes is a stronger future extension and should be reported separately if added.

```text
X_hist_mask = mask_W_hist(X)
```

This is a targeted stream intervention and should mainly alter the historical stream:

```text
z^H changes strongly
z^C and z^A should change weakly
```

For hard-negative samples:

```text
HN_i = hard_negative_candidate_i
Y_{i,k} = 0 for observed horizons
```

The model should not assign high short-term risk just because historical target-like evidence exists:

```text
L_hist_neg =
    mean_{i,k in short horizons}
        HN_i * M_{i,k} * (1 - Y_{i,k}) * ReLU(R_{i,k} - tau_neg)^2
```

Suggested:

```text
short horizons = [7d, 30d]
tau_neg = validation prevalence calibrated threshold, or 0.05 initially
```

Historical invariance for hard negatives:

```text
L_hist_inv =
    mean_i HN_i * || R_i - R_hist_mask_i ||_1
```

This says that removing historical target-like confounders should not be the only reason a hard-negative patient becomes safe; the model should already learn to keep risk controlled.

For positives with recent acute evidence, masking historical evidence should not erase the event signal:

```text
L_hist_pos =
    mean_i Y_{i,30d} * A_i * ReLU(m_preserve - R_hist_mask_{i,30d})
```

Combined:

```text
L_hist = L_hist_neg + beta_inv * L_hist_inv + beta_pos * L_hist_pos
```

Recommended initial weight:

```text
alpha_hist = 0.05
```

### 11.3 Hard-Negative Pairwise Ranking Loss

Within a minibatch, find pairs:

```text
i = future positive sample
j = hard-negative sample
```

The pair is useful when chronic burden is similar:

```text
sim(z_i^C, z_j^C) high
```

For a selected horizon `k`, enforce:

```text
R_{i,k} >= R_{j,k} + margin_pair
```

Loss:

```text
L_pair =
    mean_{(i,j,k)} ReLU(margin_pair - R_{i,k} + R_{j,k})
```

Recommended first horizons:

```text
k in [30d, 90d]
```

Reason:

```text
7d positives may be very rare; 365d positives may be dominated by chronic burden.
30d and 90d are likely the most informative for separating acute future event
from prior target-like history.
```

Recommended initial weight:

```text
alpha_pair = 0.05
```

## 12. Regularization And Auxiliary Losses

### 12.1 Soft Gate Prior

Use a weak prior, not a hard rule.

Suggested interval prior:

```text
pi_0_7     = [0.20 chronic, 0.70 acute, 0.10 historical]
pi_7_30    = [0.25 chronic, 0.65 acute, 0.10 historical]
pi_30_90   = [0.40 chronic, 0.45 acute, 0.15 historical]
pi_90_180  = [0.55 chronic, 0.30 acute, 0.15 historical]
pi_180_365 = [0.65 chronic, 0.20 acute, 0.15 historical]
```

Loss:

```text
L_gate = mean_{i,k} KL(pi_k || Alpha_{i,k})
```

Recommended initial weight:

```text
alpha_gate = 0.01
```

This prevents early collapse but should not dominate the data likelihood.

### 12.2 Stream Decorrelation

Encourage different streams to encode different information:

```text
L_decor =
    mean_i [
        cos(z_i^C, z_i^A)^2
      + cos(z_i^C, z_i^H)^2
      + cos(z_i^A, z_i^H)^2
    ]
```

Recommended initial weight:

```text
alpha_decor = 0.01
```

### 12.3 Visit-Note Contrastive Alignment

Reuse the useful idea from exp04/LTEG: the structured visit representation and note representation for the same visit should align better than mismatched visits.

```text
v_m = normalize(W_v h_m^S)
n_m = normalize(W_n c_m)

S_{m,n} = v_m^T n_n / temperature
L_note = CrossEntropy(S, target=m)
```

Only include visits with available notes.

Recommended:

```text
temperature = 0.10
alpha_note = 0.05 to 0.10
```

### 12.4 Stream Smoothness

Optional for attention stability:

```text
L_smooth =
    sum_stream mean_t |a_{t+1}^{stream} - a_t^{stream}|
```

Recommended:

```text
alpha_smooth = 0.001 to 0.01
```

Use carefully; too much smoothness can suppress true acute spikes.

## 13. Full Objective

Initial full objective:

```text
L_total =
      L_surv
    + alpha_horizon * L_horizon
    + alpha_age     * L_age
    + alpha_hist    * L_hist
    + alpha_pair    * L_pair
    + alpha_gate    * L_gate
    + alpha_decor   * L_decor
    + alpha_note    * L_note
    + alpha_smooth  * L_smooth
```

Recommended first weights:

```text
alpha_horizon = 0.10
alpha_age     = 0.05
alpha_hist    = 0.05
alpha_pair    = 0.05
alpha_gate    = 0.01
alpha_decor   = 0.01
alpha_note    = 0.05
alpha_smooth  = 0.001
```

Recommended staged training:

```text
Stage 1:
  train with L_surv + L_horizon + L_note

Stage 2:
  add L_gate + L_decor

Stage 3:
  add L_age + L_hist + L_pair
```

Reason:

```text
The survival head and encoder should learn a stable risk surface before strong
counterfactual constraints shape the evidence decomposition.
```

## 14. Outputs For Evaluation And XAI

The forward pass should return:

```text
interval_hazard        Lambda       R^{B x K}
cumulative_hazard      CumHaz       R^{B x K}
survival               S            R^{B x K}
risk                   R            R^{B x K}

stream_gate            Alpha        R^{B x K x 3}
stream_gate_logits     logits_gate   R^{B x K x 3}

attention_chronic      a^C          R^{B x T}
attention_acute        a^A          R^{B x T}
attention_historical   a^H          R^{B x T}

z_chronic              z^C          R^{B x Hh}
z_acute                z^A          R^{B x Hh}
z_historical           z^H          R^{B x Hh}
z_interval             Z_interval   R^{B x K x Hh}
```

For compatibility with existing metric code, expose:

```text
logits_for_metrics = logit(clamp(risk, eps, 1 - eps))
probabilities      = risk
```

Prediction CSV should contain one row per sample, with columns:

```text
sample_id
patient_id
split
y_7d, y_30d, y_90d, y_180d, y_365d
mask_7d, mask_30d, mask_90d, mask_180d, mask_365d
pred_7d, pred_30d, pred_90d, pred_180d, pred_365d
hazard_0_7, hazard_7_30, hazard_30_90, hazard_90_180, hazard_180_365
gate_chronic_0_7, gate_acute_0_7, gate_hist_0_7, ...
hard_negative_candidate
hard_negative_tag fields
```

## 15. Required Metrics

Report the same metrics as existing multi-horizon experiments:

```text
AUROC
AUPRC
Recall@FPR5
Recall@FPR10
Recall@FPR20
Top 1% precision / recall
Top 5% precision / recall
Brier
ECE
```

Aggregate:

```text
macro average across 5 horizons
short horizon average: 7d, 30d
medium horizon average: 90d
long horizon average: 180d, 365d
```

Survival-specific diagnostics:

```text
monotonic violation count        # should be 0 by construction
mean interval hazard by horizon
calibration curve by horizon
survival NLL on validation/test
```

## 16. Hard-Negative Evaluation

This should be a key paper table, not just an appendix.

For each subgroup:

```text
prior_stroke_or_tia
prior_intracranial_hemorrhage
prior_sah_subdural
traumatic_hemorrhage
stroke_ruleout_language
focal_neuro_symptom_without_target
note_mentions_stroke_but_no_target
high_vascular_burden
severe_renal_burden
hard_negative_candidate
```

Report:

```text
subgroup size
positive rate by horizon
mean predicted risk by horizon
FP rate at chosen operating threshold
Recall@FPR10 within subgroup
Top 5% subgroup enrichment
delta vs TimeAware-BCE
delta vs LTEG-H-BCE
```

Expected win condition:

```text
HACED-Surv should reduce false positives among target-like hard negatives
without losing recall for true future stroke positives.
```

## 17. Explanation And Case Analysis

For each selected TP / FP / FN / TN case, export:

```text
patient timeline
predicted risk by horizon
interval hazards
stream gate by interval
top chronic visits
top acute visits
top historical target-like visits
top note snippets if notes are enabled
counterfactual risk before/after temporal aging
counterfactual risk before/after historical target masking
```

Main explanation questions:

```text
1. Why did the model assign short-term risk?
2. Is the risk coming from acute evidence or chronic burden?
3. Did historical target-like evidence inflate risk?
4. For FP cases, is the model reacting to a real hard negative pattern?
5. For FN cases, is the miss due to absent notes, sparse history, weak acute evidence,
   censoring, or label ambiguity?
```

Faithfulness checks:

```text
Remove top acute-attended visit:
  short-horizon risk should drop more than random visit removal.

Remove top chronic-attended visit:
  long-horizon risk should drop more than short-horizon risk.

Mask historical target-like evidence:
  hard-negative short-horizon risk should remain controlled.

Temporal aging:
  7d/30d risk should be more sensitive than 180d/365d risk.
```

## 18. Required Ablation Experiments

### 18.1 Minimum Paper Ablations

These are required to defend the contribution.

```text
A0  TimeAware-BCE
    Current strong baseline with independent masked BCE horizon logits.

A1  TimeAware-Surv
    Same base encoder, no evidence decomposition, survival head only.
    Purpose: isolate the benefit of survival parameterization.

A2  LTEG-H-BCE
    Current exp06-style horizon-conditioned persistent/episodic gate with BCE.
    Purpose: strong evidence-decomposition baseline.

A3  HACED-Surv no counterfactual
    Three streams + survival head + gate, but no L_age, L_hist, L_pair.
    Purpose: isolate architecture from counterfactual supervision.

A4  HACED-Surv no historical stream
    Only chronic + acute streams.
    Purpose: test whether the historical confounder stream matters.

A5  HACED-Surv full
    Full proposed method.
```

The most important comparison:

```text
A1 vs A5:
  Does evidence decomposition + counterfactual supervision improve beyond
  merely replacing BCE with a survival head?

A3 vs A5:
  Do counterfactual losses actually help?

A4 vs A5:
  Is the historical confounder stream necessary?
```

### 18.2 Loss Ablations

Run after the minimum table:

```text
B1  full - L_age
B2  full - L_hist
B3  full - L_pair
B4  full - L_gate
B5  full - L_decor
B6  full - L_note
B7  full - L_horizon
```

Expected evidence:

```text
Removing L_age should weaken counterfactual horizon sensitivity.
Removing L_hist should increase hard-negative false positives.
Removing L_pair should reduce separation between positives and hard negatives.
Removing L_gate may allow gate collapse.
Removing L_note should reduce note-grounding faithfulness.
```

### 18.3 Stream Ablations

```text
C1  chronic only
C2  acute only
C3  historical only
C4  chronic + acute
C5  chronic + historical
C6  acute + historical
C7  all streams, no softmax gate, concat instead
C8  all streams, scalar shared gate across horizons
C9  all streams, horizon-conditioned gate
```

Expected evidence:

```text
Chronic-only should be stronger for long horizons.
Acute-only should be stronger for short horizons but unstable for long horizons.
Historical-only should not be a good predictor by itself; if it is, the dataset
or model may be overusing prior target-like artifacts.
Horizon-conditioned gate should beat scalar shared gate.
```

### 18.4 Head Ablations

```text
D1  HACED-BCE
    Same streams and counterfactual modules, but independent masked BCE logits.

D2  HACED-Surv
    Piecewise exponential interval hazard head.

D3  HACED-Surv without L_horizon
    Pure survival likelihood, no auxiliary masked horizon BCE.
```

Expected evidence:

```text
Survival head should reduce monotonic inconsistencies and improve calibration.
If D1 matches D2 on AUPRC but D2 improves calibration/NLL, the survival head
still contributes clinically meaningful risk structure.
```

### 18.5 Modality Ablations

```text
E1  structured only
E2  notes only if feasible
E3  structured + notes without note contrastive
E4  structured + notes with note contrastive
```

Expected evidence:

```text
Notes should help short-horizon and hard-negative analysis, but may increase
false positives if historical target-like mentions are not controlled.
```

## 19. Recommended Experiment Order

First implementation milestone:

```text
1. TimeAware-Surv
2. HACED-Surv no counterfactual
3. HACED-Surv full with only L_age
4. HACED-Surv full with L_age + L_hist
5. HACED-Surv full with L_age + L_hist + L_pair
```

Then ablations:

```text
6. no historical stream
7. no counterfactual
8. BCE head vs survival head
9. gate variants
10. modality ablations
```

Do not run every ablation before verifying that:

```text
training is stable
risks are monotonic
validation AUPRC is competitive with TimeAware-BCE
hard-negative case exports are meaningful
```

## 20. Paper-Level Success Criteria

Minimum acceptable for a strong healthcare ML paper:

```text
HACED-Surv improves macro AUPRC or Recall@FPR10 over TimeAware-BCE and LTEG-H.
HACED-Surv improves hard-negative FP rate.
Counterfactual temporal aging shows stronger short-horizon than long-horizon sensitivity.
Historical stream is high in hard negatives but does not dominate hazard.
Case studies show clinically plausible TP/FP/FN patterns.
```

For AAAI-level strength:

```text
Strong stroke results on v2.1.
Clear ablation evidence.
Hard-negative benchmark table.
Faithful counterfactual XAI.
Clean leakage-safe cohort protocol.
```

For ICLR/ICML/NeurIPS-level strength:

```text
Add at least 2 additional diseases using the same method and schema.
Show that temporal evidence confounding is a general failure mode.
Show HACED-Surv improves or remains competitive across disease tasks.
Include robust calibration and counterfactual sensitivity analysis.
```

## 21. Implementation Notes For Future Coding

Suggested new files:

```text
src/sequence/carer-pipeline/models/haced_surv.py
src/sequence/survival.py
src/sequence/haced_xai.py
configs/sequence_stroke_v2_1_haced_surv_config.yaml
run_sequence_haced_surv.py
```

Suggested model outputs:

```python
{
    "logits": logit(risk),                  # B x K, compatibility
    "probabilities": risk,                  # B x K
    "risk": risk,                           # B x K
    "interval_hazard": lambda_,             # B x K
    "survival": survival,                   # B x K
    "stream_gate": alpha,                   # B x K x 3
    "stream_gate_logits": gate_logits,       # B x K x 3
    "attention_chronic": attn_c,            # B x T
    "attention_acute": attn_a,              # B x T
    "attention_historical": attn_h,         # B x T
    "z_chronic": z_c,                       # B x Hh
    "z_acute": z_a,                         # B x Hh
    "z_historical": z_h,                    # B x Hh
    "aux_losses": {...},
}
```

Smoke-test assertions:

```text
risk.shape == (B, K)
interval_hazard.shape == (B, K)
stream_gate.shape == (B, K, 3)
attention_chronic.shape == (B, T)
attention_acute.shape == (B, T)
attention_historical.shape == (B, T)

all(interval_hazard > 0)
allclose(stream_gate.sum(dim=-1), 1)
all(risk[:,1:] >= risk[:,:-1] - 1e-6)
all(attention_stream[~visit_mask] == 0)
```

Critical data assertions:

```text
No input visit starts after index_time.
No input visit discharges after index_time.
No note availability_time is after index_time.
No lab aggregate contains future charttime.
If target mask is zero for a horizon, that horizon does not contribute to L_horizon.
Survival likelihood for censored samples stops at censor_time.
```

## 22. Summary

`HACED-Surv` keeps the same external benchmark as the current v2.1 multi-horizon experiments:

```text
predict stroke risk at 7/30/90/180/365 days
```

but changes the modeling assumption:

```text
from independent masked BCE horizon logits
to censored interval survival hazards with counterfactually identified evidence streams
```

The intended top-tier contribution is not simply a new architecture. It is a full problem-method-evaluation package:

```text
Problem:
  temporal evidence confounding in clinical time-series forecasting

Method:
  horizon-aware chronic / acute / historical evidence decomposition
  under a censored survival head

Training:
  temporal aging, historical target masking, hard-negative pairwise ranking

Evaluation:
  horizon metrics, hard-negative false positives, calibration,
  counterfactual sensitivity, and faithful case analysis
```

