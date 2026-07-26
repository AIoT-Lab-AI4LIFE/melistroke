# HACED: Horizon-Aware Acute–Chronic Evidence Decomposition for Multi-Horizon Clinical Risk Prediction

HACED is a leakage-audited multimodal EHR time-series model for predicting clinical event risk at 7, 30, 90, 180, and 365 days from a patient's visit history. It combines structured visit data with frozen Clinical-Longformer note representations and separates acute from chronic evidence before applying a horizon-conditioned gate.

The repository contains the final HACED method, the MIMIC-IV/MIMIC-IV-Note dataset builder used by the study, reproducible training/evaluation code, and prediction/model-level XAI.

## Scope

- Multi-horizon masked BCE supervision with automatic horizon-specific positive weights.
- HiTANet-style time-aware structured visit encoder.
- Frozen `yikuan8/Clinical-Longformer` note encoder with visit-level note fusion.
- Acute/chronic evidence decomposition with horizon-conditioned gating.
- Monotonic horizon penalty and clinically defined hard-negative ranking loss.
- Tasks included in the paper protocol: stroke, AMI, and AKI.

Raw MIMIC data, derived JSONL datasets, checkpoints, and experiment results are intentionally kept outside Git and are never bundled in this repository.

## Environment

```bash
conda activate mimiciv
pip install -r requirements.txt
```

The first run downloads `yikuan8/Clinical-Longformer` through Hugging Face. For an offline run, pre-cache that checkpoint and tokenizer in the local Hugging Face cache.

## Data

The builder expects authorized MIMIC-IV and MIMIC-IV-Note tables under:

```text
data/raw/physionet.org/files/mimiciv/
data/raw/physionet.org/files/mimic-iv-note/
```

Build the leakage-audited stroke dataset with:

```bash
python tools/build_haced_dataset.py \
  --output-dir data/stroke_prediction_standard_v2_1
```

The AMI and AKI configs expect the corresponding audited JSONL datasets at `data/ami_prediction_standard_v2_1/` and `data/aki_prediction_standard_v2_1/`. See [docs/data.md](docs/data.md) for the schema and audit contract.

## Train HACED

Each command runs the single public experiment name `HACED`, saves the best validation checkpoint, evaluates the fixed test split, and writes predictions plus a final summary.

```bash
python run_haced.py --config configs/haced_stroke.yaml
python run_haced.py --config configs/haced_ami.yaml
python run_haced.py --config configs/haced_aki.yaml
```

Useful controls:

```bash
python run_haced.py --config configs/haced_stroke.yaml --epochs 2
python run_haced.py --config configs/haced_stroke.yaml --resume
```

Outputs are written below `results/haced/<task>/HACED/`:

```text
models/haced_fold_<k>_best.pth
predictions/preds_fold_<k>.csv
results/test_metrics_by_horizon_fold_<k>.csv
final_summary.json
```

## XAI

Run the important prediction-level and model-level explanations for a completed task:

```bash
python run_xai.py \
  --config configs/haced_stroke.yaml \
  --experiment HACED \
  --fold all \
  --horizon all \
  --selection-suite important \
  --threshold-strategy fpr \
  --target-fpr 0.10 \
  --max-samples 0 \
  --disable-visit-ablation
```

Use the same command with `haced_ami.yaml` or `haced_aki.yaml`. XAI outputs are stored under `results/haced/<task>/HACED/xai/`; the summary, gate-by-horizon table, modality attribution, structured-group ablations, and selected error cases are the main files to inspect. See [docs/xai.md](docs/xai.md).

## Method

The complete architecture and loss definitions are documented in [docs/method_haced.md](docs/method_haced.md). The implementation is intentionally limited to the final HACED path so that the code, configuration, and reported method remain aligned.

## Citation

If you use this code, please cite the HACED paper:

```bibtex
@inproceedings{haced,
  title     = {HACED: Horizon-Aware Acute--Chronic Evidence Decomposition for Multi-Horizon Clinical Risk Prediction},
  author    = {Minhnion},
  booktitle = {Conference proceedings},
  year      = {2026}
}
```
