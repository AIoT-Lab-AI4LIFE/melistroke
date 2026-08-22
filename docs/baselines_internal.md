# Baselines on the Internal Benchmark

`run_baselines.py` runs the paper's comparison methods against the internal cohort using the HACED harness itself: `load_haced_bundle`, `HACEDDataset`, `iter_grouped_cv_splits`, `MaskedMultiHorizonBCELoss` and `compute_multihorizon_metrics` are shared, so cohort, folds, masking, loss and metrics are identical to a HACED run and the architecture is the only thing that varies. Model code under `src/baselines/` is copied verbatim from `src/sequence/` on the `main` branch; only import paths changed. Forward conventions follow `MultiHorizonSequenceTrainer` on that branch: a tuple output means element zero is the logits, and three-dimensional logits are read at the last valid visit.

Every baseline lives in one file, `configs/baselines_internal.yaml`. A `defaults` block holds everything the comparison must keep constant and each entry under `baselines:` overrides only its own model section.

## Ported

| Baseline | Source on `main` | Notes | Modality |
|---|---|---|---|
| LSTM | `src/sequence/model.py` | packed sequence, static concat | structured |
| HiTANet | `src/sequence/hitanet.py` | local/global time attention | structured |
| ODE-GAT | `src/sequence/ode_gat.py` | needs `torchdiffeq`, fixed-step `rk4`, feature-correlation graph estimated on training folds only | structured |
| TFT-BCE | `src/sequence/additional_baselines.py` | reuses this branch's `HiTANetStructuredEncoder` and `ClinicalNoteEncoder` | multimodal |

The structured channels are flattened to one `(B, T, F)` matrix in the order diagnoses, laboratory values, laboratory observation mask. The mask is a feature because an unmeasured lab is not a measured zero. `times` is the reverse time-to-last-visit channel, which is what HiTANet's time projector expects.

## Not yet ported

Four of the eight rows in Table 1 need an input view the shared harness does not produce, so each needs its own adapter before it can be run:

- **GT-BEHRT** (`gt_behrt.py`, `gt_behrt_dataset.py`) expects per-visit node graphs with age, time, type and position identifiers. The visit tokenizer has to be ported and re-fitted on the internal ICD vocabulary.
- **KEDGN** (`kedgn.py`, `kedgn_dataset.py`) expects variable-level irregular series plus 768-dimensional language-model embeddings of each variable name. The MIMIC cache under `data/stroke_prediction_standard_v2_1/kedgn_semantics/` does not cover the internal channel names, so the embeddings must be regenerated.
- **ETHOS** (`ethos_model.py`, `ethos_tokenizer.py`, `ethos_dataset.py`) consumes an event-token stream built by a tokenizer written against MIMIC event tables.
- **CARER** (`carer-pipeline/models/carer.py`) reads LLM-generated clinical rationales. None exist for Vietnamese notes, and generating them is a separate data-collection step, not an adaptation.

## Fairness caveats to carry into any table

Two settings deliberately differ from `configs/haced_internal.yaml` and must be stated wherever these numbers appear.

The monotonic penalty, the hard-negative ranking loss and the gate prior are all set to zero for baselines. They are HACED contributions, not part of the shared task definition.

Only TFT-BCE reads clinical notes, matching the paper. On this cohort that distinction dominates everything else: removing notes drops HACED from 0.646 to 0.552 AUROC at ninety days, close to chance. Structured-only rows are therefore not comparable to HACED with notes. Report a structured-only table (LSTM, HiTANet, ODE-GAT, plus `HACED_nonotes` and the logistic-regression floor) separately from a multimodal table (TFT-BCE against full HACED).

Seed variance on this cohort is large, 0.032 AUROC at seven days. Any baseline compared against the three-seed HACED ensemble must also be run with three seeds and pooled the same way, otherwise the ranking is an artefact.
