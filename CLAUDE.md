# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Environment

Use the conda env `mimiciv` (Python 3.10, torch 2.10+cu128, transformers). **`python` on PATH resolves to `.venv/bin/python` (3.14, no torch) — never use it.**

```bash
conda activate mimiciv          # or call /mnt/disk1/aiotlab/envs/mimiciv/bin/python directly
```

Always run from the repository root: modules import as `src.haced.*` with no packaging/`conftest.py`, so a different cwd breaks imports.

Shared server: three A30s, usually heavily loaded. Pin `CUDA_VISIBLE_DEVICES` before training and check `nvidia-smi` / `free -h` first. Set `PYTHONNOUSERSITE=1` to avoid `~/.local` NCCL breakage.

## Commands

```bash
# Build the leakage-audited stroke dataset (needs raw MIMIC-IV + MIMIC-IV-Note under data/raw/)
python tools/build_haced_dataset.py --output-dir data/stroke_prediction_standard_v2_1

# Train + evaluate the fixed test split (one public experiment name: HACED)
python run_haced.py --config configs/haced_stroke.yaml     # or haced_ami.yaml / haced_aki.yaml
python run_haced.py --config configs/haced_stroke.yaml --resume
python run_haced.py --config configs/haced_stroke.yaml --epochs 1 --max-samples 200   # smoke test

# Inference-only functional ablation of a trained checkpoint
python run_haced_ablation.py --config configs/haced_stroke.yaml --experiment HACED

# Post-hoc XAI over a completed run
python run_xai.py --config configs/haced_stroke.yaml --experiment HACED --fold all \
  --horizon all --selection-suite important --threshold-strategy fpr --target-fpr 0.10 \
  --max-samples 0 --disable-visit-ablation
```

There is **no test suite**. `tests/` and `src/sequence/` are git-ignored leftovers from earlier branches and import modules that no longer exist (`src.text`, `src.strokeformer_core`, `stroke_outcome`); do not try to run or fix them. Only 30 files are tracked — the HACED pipeline, configs, docs, and the figures notebook. Verify changes with a short `--epochs 1 --max-samples N` run instead.

## Architecture

One task = one YAML config; everything else is shared code. Flow for `run_haced.py`:

1. **Config resolution** (`run_haced.py`) — a config supplies top-level `model`/`training` (an optional `experiments:` block is still supported). Horizons come from `data.label_keys`; `model.num_classes`/`num_horizons` are then *forced* to `len(horizons)`, so never set them by hand.
2. **`load_haced_bundle`** (`src/haced/benchmark.py`) reads `patients_multihorizon.jsonl` into records + `meta_df` + `y` + `y_masks` (per-horizon observation masks) + patient `groups`, truncating each history to `data.max_visits` from the tail.
3. **Splits** (`src/haced/cv.py`) — the paper protocol is `strategy: fixed_split`, resolving *patient ids* from `split.json` to row indices (`split.json` holds both `patients` and `samples` blocks; the loader prefers `patients`). `grouped`/`stratified` K-fold also exist.
4. **`HACEDDataset` + `make_collate`** (`benchmark.py`) turn records into padded tensors: multi-hot ICD (top-k + OTHER bucket), lab values with an explicit observation mask, forward/reverse inter-visit day gaps, demographics, per-visit note text tokenized by the Clinical-Longformer tokenizer. Lab z-scoring statistics are computed **per fold from training records only**.
5. **`HACEDModel`** (`src/haced/model.py`) — HiTANet-style structured encoder (`src/haced/encoders.py`) → per-visit fusion with frozen Longformer note states (`_encode_visit_notes` runs under `no_grad` and skips empty notes) → `HACEDEvidenceModule` chronic/acute/historical decomposition → horizon-conditioned gate → shared BCE head over `[z_k; z_chronic; z_acute; z_historical; e_k; q]`.
6. **`HACEDTrainer`** (`benchmark.py`) — AdamW + cosine schedule, early stopping on `macro_AUPRC`, checkpoints, prediction CSVs. Metrics live in `src/haced/multihorizon.py` (per-horizon AUC/AUPRC/Brier/ECE/Recall@FPR, macro over observed horizons).

`docs/method_haced.md` is the authoritative description of the architecture and loss; keep code and that doc in sync.

### Loss composition (non-obvious)

The trainer only owns masked BCE + the monotonic penalty (`MaskedMultiHorizonBCELoss`). **Every other loss term is computed inside `HACEDModel.forward` and returned as `out["aux_loss_terms"]` / `out["aux_loss_weights"]`**; `HACEDTrainer._compute_loss` just multiplies and sums them. To add or reweight a regularizer: implement it in `model.py::_compute_auxiliary_losses`, then wire its weight through `build_haced_model` from a `training:` key. The active terms for the paper config are the hard-negative pair ranking loss and the gate KL prior.

`training.pos_weight: auto` recomputes per-horizon positive weights from the current training fold.

### Label-hygiene invariants

These are load-bearing for the paper's leakage claims — do not relax them:

- `hard_negative_candidate` (and the other `hard_negative_tags`) are **label-derived**. They may be used for the ranking loss, evaluation, and XAI selection only, never as model input. `HACEDEvidenceModule.forward` deliberately excludes the tag from the gate features.
- `target_like_features` are pre-index-only evidence flags and *are* legitimate model input.
- The builder uses only visits and notes strictly before the index time, and masks horizons past the follow-up window (`label_masks`). See `docs/data.md`.

### Multi-task quirks

- Label keys are `<task>_<days>d`. Only the **stroke** builder ships in this repo (`src/haced/data_builder.py`); the AMI/AKI JSONL datasets were produced out of band and are expected at `data/{ami,aki}_prediction_standard_v2_1/`.
- `_build_target_like_features` prefers a per-visit `target_like_features` field in the JSONL and only falls back to hard-coded **stroke** ICD prefixes and regexes when it is absent. The AMI/AKI datasets supply the field; the in-repo stroke dataset relies on the fallback. Any new task's dataset must supply it.
- Prediction CSVs duplicate every horizon column as `stroke_label_*` / `stroke_mask_*` regardless of task — legacy schema compatibility, not a stroke-specific bug. Likewise `horizon_names_from_keys` strips only the `stroke_` prefix.

## Outputs

Everything lands under `paths.root_output_dir` + experiment name, i.e. `results/haced/<task>/HACED/`:

```
models/haced_fold_<k>_best.pth      # {epoch, model, metrics} — what evaluation/XAI/ablation load
models/haced_fold_<k>_last.pth      # + optimizer/scheduler/history/patience — what --resume prefers
predictions/preds_fold_<k>.csv
results/{val,test}_metrics_by_horizon_fold_<k>.csv, history_fold_<k>.csv
final_summary.json, logs/
xai/{fold_<k>,all_folds}/...        # written by run_xai.py
functional_ablation/                # written by run_haced_ablation.py
```

`--resume` resolves `last` then `best`, restarts at `checkpoint epoch + 1`, and restores best-score/patience state.

`run_haced_ablation.py` never trains: it must include the `full` variant and aborts if `full` fails to reproduce `predictions/preds_fold_<k>.csv` within `--reference-tolerance` (1e-6). If that check fails, the ablation numbers are not interpretable — fix the mismatch rather than passing `--skip-reference-check`.

`run_xai.py` forces `TRANSFORMERS_OFFLINE=1`/`HF_HUB_OFFLINE=1` unless `--allow-hf-network`, so the Clinical-Longformer checkpoint must already be in the local HF cache.

**`notebooks/haced_multitask_paper_figures.ipynb` reads legacy result paths** (`results/sequence_<task>_v2_1_haced_rank/exp21_haced_rank_no_historical/...`), not `results/haced/<task>/HACED/`. Those directories are historical run artifacts from the experiment-numbered branches; a fresh `run_haced.py` run will not populate them.

## Data and results are never committed

`data/`, `results/`, `*.csv`, `*.pth`, and `notebooks/figures/` are git-ignored. Raw MIMIC-IV requires PhysioNet credentialing and stays local.
