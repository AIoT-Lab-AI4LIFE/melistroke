# HACED XAI Outputs

XAI is post-hoc analysis of a trained HACED checkpoint. It does not change model weights or test predictions.

The important suite contains top-risk cases, false negatives, false positives, borderline cases, and hard-negative false positives. Use --max-samples 0 for all selected test samples. Use --disable-visit-ablation for a fast run; keep visit ablation enabled when measuring faithful visit-level contribution.

For each task, inspect:

- xai/.../summary.json: sample counts, score summaries, errors, modality shares, and gate diagnostics;
- stream_gate_by_horizon_summary.csv: mean acute/chronic gate mass by horizon;
- modality_summary.csv and structured_group_ablation.csv: modality and structured-group contribution;
- visit_ablation.csv: prediction changes after removing individual visits;
- reports.jsonl: per-case explanations, including false positives, false negatives, hard-negative tags, note tokens, and selected visits.

These outputs support claims about what evidence the model uses and where it fails. They should be reported separately from the predictive metrics in results/test_metrics_by_horizon_fold_<k>.csv.
