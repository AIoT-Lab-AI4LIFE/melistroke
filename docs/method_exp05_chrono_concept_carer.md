# Method Detail: exp05a_chrono_concept_no_rationale

## 1. Goal

`exp05a_chrono_concept_no_rationale` adds two inductive biases on top of exp04:

- Clinical concept bottleneck: force visit representations to expose interpretable clinical risk concepts.
- Dual timescale reasoner: split visit attention into chronic/global and acute/local branches.

The rationale branch is disabled. Notes are still used at visit level.

Main implementation files:

- `src/sequence/carer-pipeline/models/chrono_concept.py`
- `src/sequence/carer-pipeline/models/encoders.py`
- `risk_calculators/feature_extractor.py`

## 2. Config Summary

Important config values:

- model type: `chrono_concept_carer`
- `T = 50`, `C = 257`, `L = 15`, `D = 8`
- structured dim `d = 64`
- hidden dim `H = 256`
- note token length `S = 384`
- Longformer hidden `N = 768`
- number of concepts `K = 8`
- `use_concept_bottleneck = true`
- `use_dual_timescale = true`
- `use_prior_alignment = true`
- `use_chronic_branch = true`
- `use_acute_branch = true`
- loss weights: concept 0.15, prior 0.10, gate 0.01

Concept names:

```text
1. hypertension_burden
2. diabetes_glycemic_burden
3. cardioembolic_risk
4. atherosclerotic_burden
5. renal_dysfunction
6. prior_cerebrovascular_disease
7. acute_neurological_evidence
8. hospitalization_severity
```

## 3. Shared Encoder With exp04

The first stages are identical to exp04:

```text
x_t = concat(ICD_t, lab_t * lab_mask_t, lab_mask_t, demo)  # R^295
h_t = HiTANetStructuredEncoder(x_1..x_T, Delta_1..Delta_T) # B x T x 64
c_t = CrossAttention(h_t, Longformer(note_t))              # B x T x 64
h'_t = h_t + MLP_note(c_t)                                 # B x T x 64
u_t = W_h h'_t                                             # B x T x 256
```

Since rationale is off:

```text
visit_fused_t = u_t                                        # B x T x 256
```

## 4. Clinical Concept Bottleneck

For each visit:

```text
g_t = MLP_pre(u_t)                                         # B x T x 256
ell_t = W_concept g_t + b_concept                          # B x T x K
c_t = sigmoid(ell_t) * M_visit_t                           # B x T x K
```

The concept vector is projected back to hidden dim and added residually:

```text
u^c_t = LayerNorm(u_t + W_cb c_t)                           # B x T x 256
```

Patient-level concept probability uses max-over-visits:

```text
ell_patient,k = max_t ell_t,k                               # B x K
c_patient = sigmoid(ell_patient)                            # B x K
```

Interpretation:

- `c_t` says which clinical concepts are present at visit `t`.
- `c_patient` says whether the patient's history contains each concept anywhere.
- `u^c_t` is the concept-aware visit state used by the temporal reasoner.

## 5. Dual Timescale Reasoner

The model computes two attention distributions over visits.

### 5.1 Chronic / global branch

This branch captures slowly accumulated risk burden:

```text
o = W_overall h_*                                          # B x 256
q_ch = tanh(W_ch_q o)                                      # B x 256
s_ch,t = (u^c_t dot q_ch) / sqrt(256) + w_ch^T u^c_t        # B x T
a_ch = softmax_masked(s_ch)                                # B x T
z_ch = sum_t a_ch,t u^c_t                                  # B x 256
```

### 5.2 Acute / local branch

This branch includes a recency penalty:

```text
q_ac = tanh(W_ac_q o)                                      # B x 256
s_ac,t = (u^c_t dot q_ac) / sqrt(256)
         + w_ac^T u^c_t
         - softplus(lambda_ac) * log(1 + Delta_t)           # B x T
a_ac = softmax_masked(s_ac)                                # B x T
z_ac = sum_t a_ac,t u^c_t                                  # B x 256
```

Recent visits receive less penalty. Older visits are downweighted more strongly in the acute branch.

### 5.3 Branch gate and fused state

The branch gate combines chronic and acute evidence:

```text
pi = softmax(MLP_gate(concat(o, z_ch, z_ac)))               # B x 2
pi = [pi_chronic, pi_acute]
```

Fused attention:

```text
a_fused,t = pi_chronic * a_ch,t + pi_acute * a_ac,t          # B x T
a_fused = normalize_masked(a_fused)
z_fused = sum_t a_fused,t u^c_t                              # B x 256
```

Patient representation:

```text
patient_hidden = MLP(concat(z_fused, z_ch, z_ac))            # B x 256
logit = W_cls patient_hidden + b                             # B x 1
p_stroke = sigmoid(logit)
```

In XAI outputs, acute is exposed as local attention and chronic as global attention:

```text
visit_attention_local  = a_ac
visit_attention_global = a_ch
visit_attention_fused  = a_fused
visit_attention_gate   = [pi_chronic, pi_acute]
```

The XAI summary maps this to local/acute and global/chronic shares.

## 6. Auxiliary Losses

### 6.1 Concept loss

Concept targets are rule-derived from history features:

```text
y_concept in {0,1}^8
L_concept = BCEWithLogits(ell_patient, y_concept)
```

Examples:

- hypertension burden uses hypertension diagnosis, antihypertensive treatment, or high BP.
- diabetes burden uses diabetes diagnosis, HbA1c, or glucose.
- cardioembolic risk uses atrial fibrillation or heart failure.
- renal dysfunction uses CKD/AKI, creatinine, BUN, or eGFR.

### 6.2 Prior alignment loss

The chronic state predicts two clinical prior scores:

```text
prior_pred = sigmoid(W_prior z_ch)                          # B x 2
prior_target = [Framingham_10y_risk, CHA2DS2_VASc / 9]       # B x 2
L_prior = MSE(prior_pred, prior_target) over scorable priors
```

### 6.3 Gate regularization

To avoid a single branch dominating:

```text
L_gate = mean((pi - 0.5)^2)
```

### 6.4 Total loss

```text
L_total = L_BCE
        + 0.15 * L_concept
        + 0.10 * L_prior
        + 0.01 * L_gate
```

The rationale alignment loss is inactive because `gamma=0.0`.

## 7. Pseudocode

```python
def forward(batch):
    # Shared visit encoder
    h = HiTANetStructuredEncoder(batch)["visit_states"]      # B x 50 x 64
    N = ClinicalLongformer_per_visit(batch["note_ids"])      # B x 50 x 384 x 768
    note_ctx = CrossAttention(query=h, key_value=N)          # B x 50 x 64
    h = h + note_mlp(note_ctx)                               # B x 50 x 64
    u = linear_64_to_256(h)                                  # B x 50 x 256

    # Concept bottleneck
    concept_logits = concept_head(MLP(u))                    # B x 50 x 8
    concept_probs = sigmoid(concept_logits) * visit_mask     # B x 50 x 8
    u_concept = LayerNorm(u + concept_to_hidden(concept_probs)) # B x 50 x 256
    patient_concepts = sigmoid(max_over_visits(concept_logits)) # B x 8

    # Dual timescale attention
    chronic_attn = attention(u_concept, overall_state)       # B x 50
    acute_attn = attention(
        u_concept,
        overall_state,
        recency_penalty=log1p(batch["time_intervals"]),
    )                                                        # B x 50

    z_ch = weighted_sum(chronic_attn, u_concept)             # B x 256
    z_ac = weighted_sum(acute_attn, u_concept)               # B x 256

    gate = softmax(MLP(concat(overall_state, z_ch, z_ac)))   # B x 2
    fused_attn = gate[:, 0] * chronic_attn + gate[:, 1] * acute_attn
    z_fused = weighted_sum(fused_attn, u_concept)            # B x 256

    patient_hidden = MLP(concat(z_fused, z_ch, z_ac))        # B x 256
    logit = classifier(patient_hidden)                       # B x 1

    aux_losses = {
        "concept": BCE(concept_logits.max(dim=1), concept_targets),
        "prior": MSE(sigmoid(prior_head(z_ch)), prior_targets),
        "branch_gate": mean((gate - 0.5) ** 2),
    }
    return logit, aux_losses, patient_concepts
```

## 8. XAI Interpretation From Completed Run

At FPR10:

- threshold = 0.005743
- TP = 216, FP = 1945, FN = 361, TN = 17511
- precision = 10.00%, recall = 37.44%
- best AUC among all runs: 0.762

XAI summary:

- TP modality share: structured 68.9%, notes 31.1%
- FP modality share: structured 71.5%, notes 28.5%
- TP structured groups: ICD 38.2%, demo 24.8%, labs 23.9%, time 13.1%
- branch gate: acute/local 0.511, chronic/global 0.489

Interpretation:

ChronoConcept improves ranking because it combines two useful signals:

- chronic vascular burden: hypertension, renal dysfunction, diabetes, AFib, atherosclerosis
- acute neurological evidence: hemorrhage, numbness, weakness, stroke-like notes

Its weakness is specificity. The same concept families also appear in FP cases, so a high concept score means clinically plausible risk but not necessarily target-positive stroke in the evaluation label.

