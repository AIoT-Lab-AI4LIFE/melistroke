# Method Detail: exp04_timeaware_grounded_no_rationale

## 1. Goal

`exp04_timeaware_grounded_no_rationale` extends structured CARER with:

- HiTANet-style visit timeline encoding.
- Visit-level note grounding: each visit representation queries its own discharge/radiology note tokens.
- No rationale branch: `rationale.enabled=false`, `gamma=0.0`.

Main implementation files:

- `src/sequence/carer-pipeline/models/carer.py`
- `src/sequence/carer-pipeline/models/encoders.py`
- `src/sequence/carer_benchmark.py`

## 2. Config Summary

From `configs/sequence_stroke_prediction_standard_carer_full_config.yaml`:

- model type: `timeaware_grounded_carer`
- max visits: `T = 50`
- visit truncation: `tail`
- note sources: discharge + radiology
- note chars per visit: 2000
- max note tokens: `S = 384`
- ICD vocab: top 256 + other bucket, so `C = 257`
- labs: `L = 15`
- demographic dim: age + sex(2) + race(5), so `D = 8`
- structured embedding dim: `d = 64`
- hidden dim: `H = 256`
- transformer heads: 4
- transformer layers: 1
- ClinicalLongformer hidden size: `N = 768`
- batch size: 4
- `use_notes = true`
- `use_rationale = false`

## 3. Input Tensors

For batch size `B`:

| Symbol | Shape | Meaning |
|---|---:|---|
| `X_icd` | `B x T x C` | multi-hot ICD vector per visit |
| `X_lab` | `B x T x L` | normalized lab values |
| `M_lab` | `B x T x L` | observed-lab mask |
| `Delta` | `B x T x 1` | recency days from label/current visit |
| `M_visit` | `B x T` | real visit mask |
| `x_demo` | `B x D` | age, sex, race vector from latest input visit |
| `note_ids` | `B x T x S` | tokenized visit notes |
| `note_mask` | `B x T x S` | note token mask |

## 4. Structured HiTANet Encoder

First build visit-level structured input:

```text
lab_input_t = concat(X_lab_t * M_lab_t, M_lab_t)        # R^(2L)
demo_t      = x_demo                                   # repeated for every visit
x_t         = concat(X_icd_t, lab_input_t, demo_t)      # R^(C + 2L + D)
```

With current config:

```text
dim(x_t) = 257 + 2*15 + 8 = 295
```

Then project to visit embedding:

```text
e_t = W_e x_t + b_e                                    # R^64
```

Time embedding follows the HiTANet-style decay projector:

```text
r_t = W_r [1 - tanh((W_delta * (Delta_t / 180) + b_delta)^2)] + b_r
v_t = e_t + r_t                                        # R^64
```

Append an overall token:

```text
V = [v_1, ..., v_T, v_*]                                # B x (T+1) x 64
[h_1, ..., h_T, h_*] = Transformer(V)                   # B x (T+1) x 64
```

Local attention:

```text
a_t = softmax_t(w_local^T h_t)                          # B x T
```

Global time-aware attention:

```text
q       = ReLU(W_q h_*)                                 # B x 64
k_t     = tanh(time_key(Delta_t))                       # B x T x 64
b_t     = softmax_t(q^T k_t / sqrt(64))                 # B x T
```

Fusion gate:

```text
z = softmax(W_z h_*)                                    # B x 2
gamma_t = z_0 * a_t + z_1 * b_t                         # B x T
gamma_t = gamma_t / sum_j gamma_j
```

The encoder returns:

```text
visit_states = h_1..h_T                                 # B x T x 64
overall_state = h_*                                     # B x 64
local_attention = a                                     # B x T
global_attention = b                                    # B x T
fused_attention = gamma                                 # B x T
fusion_gate = z                                         # B x 2
```

## 5. Visit-Level Note Grounding

Each visit note is encoded independently by frozen ClinicalLongformer:

```text
N_t = Longformer(note_ids_t, note_mask_t).last_hidden    # B x T x S x 768
```

The structured visit state queries its own note tokens:

```text
Q_t = W_Q h_t                                           # B x T x 64
K_ts = W_K N_ts                                         # B x T x S x 64
V_ts = W_V N_ts                                         # B x T x S x 64

eta_ts = softmax_s(Q_t dot K_ts / sqrt(64))             # B x T x S
c_t = sum_s eta_ts V_ts                                 # B x T x 64
h'_t = h_t + MLP_note(c_t)                              # B x T x 64
```

This is the key change from patient-level note fusion. The model does not compress all notes into one text block first. Instead, note evidence is aligned to the visit that generated it.

## 6. Patient Readout

Project grounded visit states to hidden dim:

```text
u_t = W_h h'_t                                          # B x T x 256
```

No rationale branch is active. Therefore:

```text
z_e = sum_t gamma_t u_t                                 # B x 256
patient_hidden = MLP(z_e)                               # B x 256
logit = W_cls patient_hidden + b                        # B x 1
p_stroke = sigmoid(logit)
```

For compatibility with the CARER loss, `z_r` mirrors `z_e` when rationale is disabled, and `gamma=0.0` makes the alignment loss inactive.

## 7. Loss

Training loss is binary cross entropy with automatic positive-class weighting:

```text
L = BCEWithLogits(logit, y; pos_weight = N_negative / N_positive)
```

Because rationale is disabled:

```text
L_total = L_BCE
```

No concept loss, prior loss, or self-supervised evidence loss is used in exp04.

## 8. Pseudocode

```python
def forward(batch):
    # Structured timeline
    struct = HiTANetStructuredEncoder(
        icd_seq=batch["icd_seq"],              # B x 50 x 257
        lab_seq=batch["lab_seq"],              # B x 50 x 15
        lab_mask=batch["lab_mask"],            # B x 50 x 15
        time_intervals=batch["time_intervals"],# B x 50 x 1
        visit_mask=batch["visit_mask"],        # B x 50
        demo=batch["demo"],                    # B x 8
    )
    h = struct["visit_states"]                 # B x 50 x 64
    gamma = struct["fused_attention"]          # B x 50

    # Visit note grounding
    N = ClinicalLongformer_per_visit(
        batch["note_ids"],                     # B x 50 x 384
        batch["note_mask"],                    # B x 50 x 384
    )                                          # B x 50 x 384 x 768
    c = CrossAttention(query=h, key_value=N)   # B x 50 x 64
    h = h + note_mlp(c)                        # B x 50 x 64

    # Patient readout
    u = linear_64_to_256(h)                    # B x 50 x 256
    z_e = sum(gamma[..., None] * u, dim=1)     # B x 256
    patient_hidden = patient_mlp(z_e)          # B x 256
    logit = classifier(patient_hidden)         # B x 1
    return logit
```

## 9. XAI Interpretation From Completed Run

At FPR10:

- threshold = 0.006850
- TP = 186, FP = 1945, FN = 391, TN = 17511
- precision = 8.73%, recall = 32.24%

XAI summary:

- TP modality share: structured 58.3%, notes 41.7%
- FP modality share: structured 61.4%, notes 38.6%
- TP structured groups: labs strongest, then ICD, time, demographics
- visit gate mean: local 0.103, global 0.897

Interpretation:

The method learns a global/time-aware view of the historical sequence, while note tokens provide strong local evidence around neurological events. False positives are often patients with stroke-like notes or severe comorbidities but negative target label. This method is a strong step over structured-only CARER, but it still lacks an explicit mechanism to distinguish chronic risk, acute target event, prior stroke history, and stroke mimics.

