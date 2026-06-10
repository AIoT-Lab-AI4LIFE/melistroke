# Method Detail: exp06_lteg Multi-Horizon CARER

## 1. Goal

`exp06_lteg` is the Latent Temporal Evidence Grounding baseline for the v2.1 stroke multi-horizon task. It keeps the visit-level note grounding idea from `exp04_timeaware_grounded_no_rationale`, but replaces the single HiTANet-style readout with a latent persistent/episodic temporal evidence factorisation.

The latest v2.1 version is no longer a binary scalar-gate classifier. It predicts five cumulative horizons jointly:

```text
K = 5
horizons = [7d, 30d, 90d, 180d, 365d]
labels Y      in {0,1}^{B x K}
label masks M in {0,1}^{B x K}
logits Z      in R^{B x K}
```

The key update versus the old LTEG is a horizon-conditioned persistent/episodic gate. Each horizon receives its own gate value, so the model can learn different chronic-versus-acute evidence mixtures for short-term and long-term risk.

Main implementation files:

- `src/sequence/carer-pipeline/models/latent_temporal_evidence.py`
- `src/sequence/carer_benchmark.py`
- `run_sequence_carer_multihorizon.py`
- `configs/sequence_stroke_v2_1_carer_existing_methods_config.yaml`

## 2. Config Summary

Current v2.1 config for `exp06_lteg`:

```text
model type                    = latent_temporal_evidence_carer
num horizons K                = 5
max visits T                  = 50
ICD input dim C               = 257  # top 256 ICD + OTHER
lab input dim L               = 15
demo input dim D              = 8
structured embed dim d        = 64
hidden dim H                  = 256
note max tokens S             = 384
Clinical-Longformer hidden N  = 768
use_notes                     = true
note_mode                     = visit
use_rationale                 = false
use_persistent_stream         = true
use_episodic_stream           = true
use_horizon_conditioned_gate  = true
batch size                    = 4
epochs                        = 50
early stopping patience       = 5
selection metric              = macro_AUPRC
```

Auxiliary loss weights:

```text
visit_note_contrastive_weight = 0.10
timeline_contrastive_weight   = 0.10
smoothness_weight             = 0.01
sparsity_weight               = 0.01
decorrelation_weight          = 0.01
contrastive_temperature       = 0.10
timeline_margin               = 0.10
monotonic_weight              = 0.01
```

The rationale branch is disabled and `gamma = 0.0`, so rationale alignment is inactive.

## 3. Input and Shared Visit Encoder

For each patient/index-admission sample:

```text
ICD sequence       X_icd  in R^{B x T x C}
Lab sequence       X_lab  in R^{B x T x L}
Lab mask           M_lab  in {0,1}^{B x T x L}
Reverse recency    Delta  in R^{B x T x 1}
Elapsed intervals  E      in R^{B x T x 1}
Visit mask         Vmask  in {0,1}^{B x T}
Demo vector        x_demo in R^{B x D}
Visit note tokens  N_ids  in N^{B x T x S}
Visit note mask    Nmask  in {0,1}^{B x T x S}
```

The structured backbone is a HiTANet-style encoder:

```text
H_struct = HiTANetStructuredEncoder(
    X_icd, X_lab, M_lab, Delta, Vmask, x_demo
)

v_t = H_struct.visit_states_t       # R^{B x T x d}
v_* = H_struct.overall_state        # R^{B x d}
```

Visit-level note grounding uses frozen Clinical-Longformer per visit:

```text
N_t = ClinicalLongformer(note_t)       # R^{B x T x S x N}
c_t = CrossAttention(query=v_t, key_value=N_t, mask=Nmask_t)
                                      # R^{B x T x d}
	ilde{v}_t = v_t + MLP_note(c_t)      # R^{B x T x d}
```

Then visit states are projected to the LTEG hidden space:

```text
u_t = W_visit 	ilde{v}_t              # R^{B x T x H}
o   = W_overall v_*                   # R^{B x H}
```

## 4. Persistent-Episodic Evidence Module

### 4.1 Persistent Stream

The persistent stream is intended to represent slow-changing longitudinal burden.

```text
p_1..p_T = GRU(u_1..u_T)               # R^{B x T x H}
s^p_t = w_p^T p_t                     # R^{B x T}
a^p = masked_softmax(s^p, Vmask)      # R^{B x T}
z_p = sum_t a^p_t p_t                 # R^{B x H}
```

### 4.2 Episodic Stream

The episodic stream is intended to represent acute deviations from the persistent baseline. It is explicitly recency-aware.

```text
r_t = u_t - W_res p_t                                      # R^{B x T x H}
s^e_t = w_e^T r_t - softplus(lambda_e) * log(1 + Delta_t) # R^{B x T}
a^e = masked_softmax(s^e, Vmask)                          # R^{B x T}
z_e = sum_t a^e_t r_t                                     # R^{B x H}
```

Here `a^e` is exposed as local/episodic attention and `a^p` is exposed as global/persistent attention.

### 4.3 Time Summary

The gate receives a compact timeline summary:

```text
tau = [
    log1p(mean_valid(Delta)) / 10,
    log1p(max_valid(Delta)) / 10,
    num_valid_visits / T,
]                                                        # R^{B x 3}
```

## 5. Horizon-Conditioned Evidence Gate

### 5.1 Old LTEG Gate

The old LTEG used one scalar gate for a binary prediction:

```text
g = sigmoid(MLP_gate([o, z_p, z_e, tau]))                # R^{B x 1}
a^f = g * a^p + (1 - g) * a^e                            # R^{B x T}
z_f = sum_t a^f_t u_t                                    # R^{B x H}
patient_hidden = MLP([z_f, z_p, z_e])                    # R^{B x H}
logit = W_cls patient_hidden                             # R^{B x 1}
```

This made the persistent/episodic mixture identical for all prediction horizons and previously showed a strong tendency toward gate collapse in XAI runs.

### 5.2 New Multi-Horizon Gate

The current v2.1 LTEG uses a horizon embedding and computes one gate per horizon:

```text
e_k = Embedding(k)                                       # R^H, k in {1..K}
base = [o, z_p, z_e, tau]                                # R^{B x (3H+3)}

g_k = sigmoid(MLP_horizon_gate([base, e_k]))             # R^{B x K}
```

The persistent share for horizon `k` is `g_k`; the episodic share is `1 - g_k`.

For every horizon:

```text
a^f_{k,t} = g_k * a^p_t + (1 - g_k) * a^e_t              # R^{B x K x T}
a^f_k = normalize_masked(a^f_k)
z^f_k = sum_t a^f_{k,t} u_t                              # R^{B x K x H}
```

The patient representation is horizon-specific:

```text
m_k = MLP_patient([z^f_k, z_p, z_e])                     # R^{B x K x H}
```

The classifier is shared across horizons, while horizon specificity enters through `g_k` and `m_k`:

```text
logit_k = w_cls^T m_k + b                                # R^{B x K}
prob_k = sigmoid(logit_k)                                # R^{B x K}
```

This design keeps the output head compact but allows the model to vary the persistent/episodic evidence mixture by horizon.

## 6. Multi-Horizon Loss

The classification loss is masked BCE with horizon-specific `pos_weight`:

```text
L_bce = sum_{i,k} M_{i,k} * BCEWithLogits(Z_{i,k}, Y_{i,k}; pos_weight_k)
        / sum_{i,k} M_{i,k}
```

The task is cumulative risk, so probabilities should ideally be non-decreasing over horizons. The trainer adds a monotonic penalty:

```text
L_mono = mean_{i,k where M_{i,k}=M_{i,k+1}=1}
         ReLU(prob_{i,k} - prob_{i,k+1})
```

The classification term is:

```text
L_cls = L_bce + 0.01 * L_mono
```

## 7. Auxiliary Self-Supervised Losses

### 7.1 Visit-Note Contrastive Loss

For visits with available notes:

```text
q_i = normalize(W_visit_note h_i_struct)                 # R^H
n_i = normalize(W_note note_ctx_i)                       # R^H
logits_{i,j} = q_i dot n_j / temperature
L_visit_note = CrossEntropy(logits, target=i)
```

This encourages the structured visit state and the note-derived context for the same visit to agree.

### 7.2 Timeline Contrastive Loss

The timeline is corrupted by reversing visit order:

```text
u_corrupt = reverse_time(u)
M_corrupt = reverse_time(Vmask)
Delta_corrupt = reverse_time(Delta)
```

The evidence module is run on both original and corrupted timelines. With the new multi-horizon patient hidden states:

```text
m_original = Evidence(u).patient_hidden                  # R^{B x K x H}
m_corrupt  = Evidence(u_corrupt).patient_hidden          # R^{B x K x H}

score_original = consistency_head(m_original)            # R^{B x K x 1}
score_corrupt  = consistency_head(m_corrupt)             # R^{B x K x 1}

L_timeline = mean softplus(score_corrupt - score_original + margin)
```

### 7.3 Persistent Smoothness

```text
L_smooth = mean(||p_t - p_{t-1}||^2 over valid adjacent visits)
```

### 7.4 Episodic Sparsity

The model uses normalized entropy of episodic attention:

```text
L_sparse = entropy(a^e) / log(num_valid_visits)
```

Minimizing this term encourages episodic attention to focus on fewer acute visits.

### 7.5 Persistent/Episodic Decorrelation

```text
L_decor = mean((normalize(z_p) dot normalize(z_e))^2)
```

### 7.6 Total Loss

```text
L_total = L_cls
        + 0.10 * L_visit_note
        + 0.10 * L_timeline
        + 0.01 * L_smooth
        + 0.01 * L_sparse
        + 0.01 * L_decor
```

Rationale alignment is inactive because `gamma = 0.0` and `use_rationale = false`.

## 8. Pseudocode

```python
def forward(batch):
    # Structured visit encoding
    struct = HiTANetStructuredEncoder(
        icd_seq=batch["icd_seq"],           # B x 50 x 257
        lab_seq=batch["lab_seq"],           # B x 50 x 15
        lab_mask=batch["lab_mask"],         # B x 50 x 15
        time_intervals=batch["time_intervals"],
        visit_mask=batch["visit_mask"],
        demo=batch["demo"],                 # B x 8
    )
    v = struct["visit_states"]              # B x 50 x 64
    overall = struct["overall_state"]       # B x 64

    # Visit-level note grounding
    note_hidden = ClinicalLongformer_per_visit(batch["note_ids"])
                                             # B x 50 x 384 x 768
    note_ctx = CrossAttention(v, note_hidden, batch["note_mask"])
                                             # B x 50 x 64
    v_grounded = v + note_mlp(note_ctx)      # B x 50 x 64

    # Hidden projection
    u = W_visit(v_grounded)                  # B x 50 x 256
    o = W_overall(overall)                   # B x 256

    # Persistent evidence
    p_seq = GRU(u)                           # B x 50 x 256
    a_p = masked_softmax(W_p(p_seq))         # B x 50
    z_p = weighted_sum(a_p, p_seq)           # B x 256

    # Episodic evidence
    residual = u - W_res(p_seq)              # B x 50 x 256
    score_e = W_e(residual) - softplus(decay) * log1p(recency_days)
    a_e = masked_softmax(score_e)            # B x 50
    z_e = weighted_sum(a_e, residual)        # B x 256

    # Horizon-conditioned gate
    tau = time_summary(recency_days, visit_mask)      # B x 3
    for k in horizons:                                # K = 5
        e_k = horizon_embedding(k)                    # 256
        g_k = sigmoid(MLP_gate([o, z_p, z_e, tau, e_k]))
        a_f_k = normalize(g_k * a_p + (1 - g_k) * a_e)
        z_f_k = weighted_sum(a_f_k, u)
        m_k = patient_head([z_f_k, z_p, z_e])
        logit_k = classifier_shared(m_k)

    logits = stack(logit_1, ..., logit_K)              # B x 5
    return {
        "logits": logits,
        "z_e": mean_k(m_k),
        "z_r": mean_k(m_k),       # no-rationale mode
        "visit_attention_local": a_e,
        "visit_attention_global": a_p,
        "visit_attention_fused": stack_k(a_f_k),
        "evidence_gate": stack_k(g_k),
        "aux_loss_terms": aux_losses,
    }
```

## 9. XAI Output Semantics

Current multi-horizon LTEG exposes:

```text
evidence_gate          # R^{B x K}; persistent share per horizon
visit_attention_local  # R^{B x T}; episodic attention shared before horizon gate
visit_attention_global # R^{B x T}; persistent attention shared before horizon gate
visit_attention_fused  # R^{B x K x T}; final horizon-specific visit attention
```

For old XAI code compatibility, `visit_attention_gate` is still exposed in the `[episodic, persistent]` convention, but when the model uses horizon-conditioned gates this display value is the mean persistent share across horizons. For horizon-specific interpretation, use `evidence_gate` and `visit_attention_fused` directly.

The old binary XAI result that reported `episodic/local = 1.000` and persistent collapse should not be treated as the current v2.1 result. The current run has not finished test/XAI yet.

## 10. Current Run Status From Log

Current log:

```text
results/sequence_stroke_v2_1_carer_existing_methods/exp06_lteg/logs/
sequence_carer_multihorizon_exp06_lteg_20260530_013857.log
```

Loaded data:

```text
usable samples after dropping all-zero masks = 252,222
train = 176,706
val   = 25,052
test  = 50,464
observed per horizon = [252222, 226390, 202627, 181762, 152740]
positive per horizon = [5863, 6494, 7521, 8490, 9861]
```

Model size:

```text
total parameters     = 150,051,658
trainable parameters = 1,392,202
```

Validation trajectory available so far:

| Epoch | Val Loss | Val Macro AUPRC | Val Macro AUC |
|---:|---:|---:|---:|
| 0 | 5.3910 | 0.1428 | 0.7084 |
| 1 | 4.7485 | 0.1694 | 0.7397 |
| 2 | 5.1591 | 0.1705 | 0.7368 |
| 3 | 4.2147 | 0.1678 | 0.7350 |
| 4 | 4.1440 | 0.1634 | 0.7229 |
| 5 | 4.4537 | 0.1713 | 0.7372 |
| 6 | 5.9733 | 0.1696 | 0.7470 |
| 7 | 4.8825 | 0.1713 | 0.7295 |
| 8 | 4.7192 | 0.1731 | 0.7327 |
| 9 | 4.8933 | 0.1684 | 0.7361 |
| 10 | 5.4873 | 0.1715 | 0.7296 |

Best validation checkpoint so far:

```text
best val macro AUPRC = 0.1731 at epoch 8
corresponding val macro AUC = 0.7327
```

For context, completed validation bests from the same v2.1 benchmark:

| Method | Best Val Macro AUPRC | Best Val Macro AUC |
|---|---:|---:|
| exp04_timeaware_grounded_no_rationale | 0.1788 | 0.7612 |
| exp06_lteg current | 0.1731 | 0.7327 |
| exp04_hitanet | 0.1362 | 0.7252 |
| exp02_carer_no_rationale | 0.1156 | 0.7272 |
| exp02_ode_gat | 0.1152 | 0.7249 |
| exp03_ethos_corelike_cv | 0.0977 | 0.7066 |

Interpretation so far:

- LTEG is clearly stronger than plain CARER, ODE-GAT, ETHOS, and HiTANet on validation AUPRC.
- LTEG is close to TimeAware on validation AUPRC, but still behind it so far.
- LTEG AUC is not yet better than TimeAware and is only slightly above/around HiTANet depending on epoch.
- Validation loss fluctuates substantially, which is expected partly because the objective includes masked BCE plus several auxiliary losses, but it also suggests that loss scale/auxiliary weighting may need tuning.
- No final test metrics are available yet in `exp06_lteg/results/`, so claims should remain provisional until training ends and the best checkpoint is evaluated on test.

## 11. What Changed Compared With Previous LTEG

Main changes:

1. Binary output became multi-horizon output.

```text
old: logits in R^{B x 1}
new: logits in R^{B x 5}
```

2. Scalar gate became horizon-conditioned gate.

```text
old: g in R^{B x 1}
new: g in R^{B x K}
```

3. Fused attention became horizon-specific.

```text
old: a_fused in R^{B x T}
new: a_fused in R^{B x K x T}
```

4. Patient hidden state became horizon-specific.

```text
old: patient_hidden in R^{B x H}
new: patient_hidden in R^{B x K x H}
```

5. Classifier became shared over horizon-specific hidden states.

```text
old: Linear(H, 1)
new: Linear(H, 1) applied to each m_k when horizon-conditioned gate is enabled
```

6. Training loss became mask-aware and censoring-aware.

```text
old: BCE over one binary label
new: masked BCE over observed horizons only
```

7. Monotonic cumulative-risk penalty was added.

```text
penalize prob_7d > prob_30d > ... violations where adjacent masks are observed
```

## 12. Current Academic Contribution Assessment

As currently implemented, LTEG is a strong and interesting baseline, but not yet enough by itself for AAAI/ICLR-level method contribution.

Reasons it is promising:

- The persistent/episodic decomposition is clinically meaningful.
- Horizon-conditioned gating directly addresses a real multi-horizon medical forecasting issue: short-term risk may rely more on acute evidence, while long-term risk may rely more on chronic burden.
- Visit-level note grounding plus latent temporal factorisation is more interpretable than a plain transformer or LSTM.
- Current validation AUPRC is competitive and close to TimeAware.

Reasons it is not yet sufficient as a top-tier main contribution:

- The method is still an adaptation of existing ingredients: HiTANet-style encoder, note cross-attention, GRU smoothing, residual stream, gate, auxiliary self-supervision.
- The novelty is plausible but incremental unless supported by a sharper problem statement and strong ablations.
- Current validation does not beat the simpler TimeAware baseline yet.
- There is no completed test result for LTEG v2.1 at the time of this document update.
- The horizon-conditioned gate is not yet proven to learn clinically distinct horizon behavior; it needs XAI/gate diagnostics.

To make LTEG paper-worthy as a main contribution, the next required evidence is:

1. Complete test metrics and compare with TimeAware, HiTANet, CARER, ETHOS, ODE-GAT.
2. Add ablations:
   - no horizon-conditioned gate
   - scalar shared gate
   - persistent-only
   - episodic-only
   - no timeline contrastive
   - no visit-note contrastive
   - no monotonic penalty
3. Report horizon-wise gate analysis:
   - mean persistent share by horizon
   - gate distribution for TP/FP/FN/TN
   - whether 7d relies more on episodic evidence and 365d more on persistent evidence
4. Report horizon-wise attention case studies.
5. Tune auxiliary loss weights and possibly separate classifier heads if shared head underfits horizon-specific risk.
6. Calibrate probabilities after training and evaluate clinical operating points.

A likely stronger framing is not simply "LTEG model", but:

```text
Horizon-conditioned evidence decomposition for censored multi-horizon clinical forecasting.
```

That framing could become a serious AAAI/ICLR-style contribution if LTEG or its successor shows that horizon-conditioned persistent/episodic decomposition improves both performance and interpretability over strong note-grounded and time-aware baselines.
