# HACED-Rank

HACED-Rank is the cleaned final candidate after HACED-Surv diagnostics. It keeps acute/chronic/historical evidence decomposition, uses the same multi-horizon BCE head as fair baselines, and removes auxiliary objectives that were hard to defend.

## Shapes

- Batch B, visits T, horizons K=5 for [7, 30, 90, 180, 365], hidden size D.
- Visit states: H in R^{B x T x D}.
- Target-like history features: H_feat in R^{B x T x 6}.
- Labels and masks: Y, M_y in {0,1}^{B x K}.

## Pipeline

1. Encode structured visits and optional visit-level notes.

S = Enc_struct(ICD, labs, recency, visit_mask, demo)
H = Proj_visit(S + NoteContext)
z_base = sum_t a_t H_t

2. Build evidence streams.

z_chronic = Attn(GRU(H), time_features)
z_acute = Attn(H - Proj(previous_chronic), recency)
z_hist = Attn([H, target_query, H_feat, recency, pos])

3. Horizon-conditioned stream gate.

e_k = Emb_horizon(k)
alpha_k = softmax(MLP([z_chronic, z_acute, z_hist, z_base, gate_summary, e_k]))
z_k = alpha_k,c z_chronic + alpha_k,a z_acute + alpha_k,h z_hist

4. Multi-horizon BCE prediction head.

r_k = [z_k, z_chronic, z_acute, z_hist, e_k, target_query]
logit_k = MLP_bce(r_k)
p_k = sigmoid(logit_k)

## Losses

The final method uses four defensible terms only:

L = L_BCE + lambda_mono L_mono + lambda_rank L_rank + lambda_gate L_gate

- L_BCE: masked weighted multi-horizon BCE over observed horizon labels.
- L_mono: mean ReLU(p_k - p_{k+1}), enforcing non-decreasing risk with longer horizons.
- L_rank: hard-negative pair ranking, ReLU(margin - p_pos + p_hard_neg), over configured horizons.
- L_gate: weak KL prior over [chronic, acute, historical] gates to avoid collapse and encode broad clinical intuition.

Removed from the final method: note contrastive, temporal aging, historical counterfactual, stream decorrelation, and attention smoothness losses.

## Configured Ablations

Defined in configs/sequence_stroke_v2_1_haced_rank_config.yaml:

- exp21_haced_rank_no_historical: validates the historical stream.
- exp22_haced_rank_no_hard_negative_rank: validates hard-negative ranking.
- exp23_haced_rank_no_gate_prior: validates anti-collapse/clinical gate prior.
- exp24_haced_rank_no_monotonic: validates horizon monotonicity.

These are intentionally minimal: enough to defend the method without turning the paper into a kitchen-sink ablation study.

## XAI Signals

Prioritize these XAI outputs:

- stream_gate_by_horizon_summary.csv and stream_gate_by_horizon.png: acute-to-chronic transition across horizons.
- stream_gate_diagnostics.csv: entropy, mean max share, and collapse rate.
- hard_negative_summary.csv: hard-negative clinical tags behind false positives/true negatives.
- visit_summary.csv: whether the model attends to recent or long-history visits.
