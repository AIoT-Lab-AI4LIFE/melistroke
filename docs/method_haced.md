# HACED Method

HACED predicts one cumulative clinical event label at five horizons, K=5: 7, 30, 90, 180, and 365 days. For each index admission, the input is the leakage-audited history of at most 50 visits before the index time.

## Input representation

At visit t, structured inputs are:

- 257 ICD features (256 selected codes plus an OTHER bucket);
- 15 laboratory values and 15 laboratory-observation masks;
- 8 demographic features: normalized age, two sex indicators, and five race indicators;
- reverse time-to-index and inter-visit time features.

The structured encoder projects the visit features to d_s=64, adds sinusoidal temporal features, applies one Transformer layer with four heads and a 256-dimensional feed-forward block, and projects each visit state to D=256.

Clinical notes from discharge and radiology are tokenized per visit with a maximum of 384 tokens. yikuan8/Clinical-Longformer is frozen; its token states are attention-pooled against each structured visit state and projected to D=256. The fused visit state is h_t = W_s s_t + W_n AttnPool(s_t, ClinicalLongformer(note_t)).

## Evidence decomposition

The chronic stream applies a one-layer GRU to the fused visit sequence and time-aware attention:

```text
c_1:T = GRU(h_1:T)
z_chronic = sum_t alpha_chronic[t] c_t
```

The acute stream models deviations from the chronic prefix and applies recency decay:

```text
r_t = h_t - W_r c_{t-1}
z_acute = sum_t alpha_acute[t] r_t
```

For the final HACED configuration, the historical stream is disabled. A horizon-conditioned gate receives the available evidence states, temporal summaries, note availability, and a learned horizon embedding e_k in R^256:

```text
alpha_k = softmax(G([z_chronic, z_acute, z_historical, z_base, summary, e_k]))
z_k = alpha_k,c z_chronic + alpha_k,a z_acute + alpha_k,h z_historical
```

The disabled historical component is masked before the softmax and cannot receive effective gate mass. The prediction representation concatenates six 256-dimensional vectors:

```text
r_k = [z_k ; z_chronic ; z_acute ; z_historical ; e_k ; q]
r_k in R^(6*256) = R^1536
```

Here q in R^256 is the learned event query. A two-layer MLP maps each r_k to one logit, producing p_k=sigmoid(logit_k) for every horizon.

## Objective

For observed horizon pairs (i,k), HACED minimizes masked, horizon-weighted BCE:

```text
L_bce = sum_i,k m_ik BCE(y_ik, p_ik; w_k) / sum_i,k m_ik
```

The compact final objective has four terms:

```text
L = L_bce + lambda_mono L_mono
        + lambda_rank L_rank
        + lambda_gate L_gate
```

L_mono penalizes adjacent cumulative-risk inversions:

```text
L_mono = mean_i,k m_i,k m_i,k+1 max(0, p_i,k - p_i,k+1)
```

L_rank is a pairwise hinge loss between observed positives and clinically confusable observed negatives marked by the dataset hard-negative rule:

```text
L_rank = mean max(0, gamma - p_positive + p_hard_negative)
```

L_gate is a KL penalty to a weak, horizon-dependent acute/chronic prior. The prior is not a label and does not use future information. Exact values are recorded in the task config and training log.

## Reproducibility

All tasks use the same architecture and training hyperparameters unless a task config explicitly states otherwise. The split is subject-grouped and fixed by the dataset split.json. The test set is evaluated only after selecting the best validation checkpoint by macro-AUPRC. Full commands and output paths are in the root README.
