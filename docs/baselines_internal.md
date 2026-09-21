# Baselines for Internal Stroke Admission-v3

The single comparison config is
`configs/baselines_stroke_internal_admission_v3.yaml`. It targets the same
admission-indexed cohort as `configs/haced_stroke_internal_admission.yaml`.

The runner uses the shared HACED loader, dataset, masked multi-horizon BCE,
metrics, and `stratified_grouped` splitter. Direct verification gives 2,579
samples from 1,466 patients, test-fold sizes 516/516/516/516/515, and identical
train/validation/test indices for every fold. Only the architecture and its
published architecture-specific optimization settings vary.

## Learned comparators

| Name | Modalities | Special handling |
|---|---|---|
| LSTM | ICD, labs, demographics, time | Packed recurrent sequence |
| HiTANet | ICD, labs, demographics, time | Local/global time attention |
| ODE-GAT | ICD, labs, demographics, time | Feature graph estimated on the training fold only |
| GT-BEHRT | ICD, labs, demographics, time | Quantile/token vocabulary fit on the training fold only |
| KEDGN | ICD, labs, demographics, time | Train-fold normalization; semantic embeddings use all 487 English ICD titles from MIMIC's dictionary and are cached |
| ETHOS | ICD, labs, demographics, time | Train-fold tokenizer and stage-1 prefix-LM pretraining |
| CARER | Above plus English notes | Patient-level note branch, no generated rationale |
| TFT-BCE | Above plus English notes | Visit-level note branch |

HACED-specific pair ranking, gate-prior, and monotonic penalties are disabled
for the baselines. They are method contributions, not shared task settings.
Structured-only and note-reading rows should be identified separately in any
comparison because their information access differs.

## Commands

```bash
python run_baselines.py \
  --config configs/baselines_stroke_internal_admission_v3.yaml \
  --list

python run_baselines.py \
  --config configs/baselines_stroke_internal_admission_v3.yaml \
  --baseline lstm
```

Replace `lstm` with `hitanet`, `ode_gat`, `gt_behrt`, `kedgn`, `ethos`,
`carer`, or `tft_bce`. A safe one-fold smoke command is:

```bash
python run_baselines.py \
  --config configs/baselines_stroke_internal_admission_v3.yaml \
  --baseline ethos --max-samples 120 --pretrain-epochs 1 \
  --epochs 1 --start-fold 1 --end-fold 1
```

Smoke outputs receive a `_smoke` suffix and cannot overwrite full runs. Full
five-fold results are written under
`results/haced/stroke_internal_admission_v3/<run_name>` and include fold
metrics/predictions plus pooled OOF metrics and predictions.
