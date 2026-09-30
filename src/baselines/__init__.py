"""Paper baselines, ported from the `main` branch and run on the HACED harness.

Model architectures under this package are ported from ``src/sequence`` on
`main`. The registry below is the single place that
knows how to instantiate each one from a config block.

Status of the eight baselines in Table 1 of the paper:

  all eight   LSTM, ODE-GAT, ETHOS, HiTANet, GT-BEHRT, KEDGN, CARER, TFT-BCE

GT-BEHRT and KEDGN carry state that must be fitted on the training fold -- a
token vocabulary with quantile bin edges, and per-variable normalisation
statistics plus PLM variable embeddings. ``fit_view_encoder`` below builds it,
and ``run_baselines.py`` attaches it per fold, the same way the ODE-GAT
adjacency is estimated from training data only.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from src.baselines.carer import CARERModel
from src.baselines.ethos import EthosSequenceTokenizer, EthosTransformerLM
from src.baselines.gt_behrt import GTBEHRTClassifier, GTBEHRTVisitTokenizer
from src.baselines.hitanet import HiTANetClassifier
from src.baselines.kedgn import (
    KEDGNClassifier,
    KEDGNFeatureAdapter,
    ensure_kedgn_variable_reps,
)
from src.baselines.lstm import LSTMClassifier
from src.baselines.ode_gat import ODEGATClassifier
from src.baselines.tft_bce import TFTBCECARERModel, MultimodalVisitEncoder
from src.baselines.wrappers import (
    STATIC_FEATURE_NAMES,
    BatchDictBaseline,
    DenseSequenceBaseline,
    GraphViewBaseline,
    TokenStreamBaseline,
    VariableViewBaseline,
    dense_feature_dim,
    structured_feature_names,
)

BASELINE_TYPES = ("lstm", "hitanet", "ode_gat", "tft_bce", "gt_behrt", "kedgn", "ethos", "carer")

# Baselines that rebuild their own input view from the dense visit matrix and so
# need an encoder fitted on the training fold before the first forward pass.
FITTED_VIEW_BASELINES = ("gt_behrt", "kedgn", "ethos")

# ETHOS alone needs a pre-training stage before the supervised loop.
PRETRAIN_BASELINES = ("ethos",)

# Baselines that read clinical notes. Kept explicit because the internal-cohort
# ablation showed the note channel carries almost all of the signal, so any
# results table must say which rows had access to it.
MULTIMODAL_BASELINES = ("tft_bce", "carer")


# --------------------------------------------------------------------------- #
# KEDGN variable semantics for the eICU cohorts
# --------------------------------------------------------------------------- #
#
# KEDGN turns a *text description* of each variable into the embedding that
# generates its recurrent parameters and its edges in the semantic graph, so a
# meaningless description makes that variable a near-random node.
#
# The descriptions shipped with the model on `main` were written for MIMIC-IV:
# LAB_DESCRIPTIONS covers exactly MIMIC's 15-lab panel, and ICD names are read
# from a "name" field that the MIMIC records carry. Neither holds for eICU --
# 9 of its 15 labs and 41% of its top-256 codes fell through to the generic
# "variable X observed in the patient's longitudinal EHR history", which handicaps
# KEDGN specifically and would make its row unfair.
#
# These tables repair that. They are applied to the fitted adapter's specs rather
# than by editing kedgn.py, so the ported model file stays a verbatim copy and
# MIMIC cohorts keep exactly the descriptions they had.

# The eICU panel labs that MIMIC's LAB_DESCRIPTIONS does not cover.
EICU_LAB_DESCRIPTIONS = {
    "sodium": "Serum sodium, the principal extracellular cation and a marker of "
              "water balance and osmolality.",
    "potassium": "Serum potassium, a marker of renal excretion and acid-base state "
                 "whose derangement is arrhythmogenic.",
    "chloride": "Serum chloride, an anion tracking acid-base and fluid balance.",
    "bicarbonate": "Serum bicarbonate, the metabolic component of acid-base status; "
                   "a low value indicates metabolic acidosis.",
    "anion_gap": "Anion gap, a derived marker of unmeasured anions and of "
                 "high-anion-gap metabolic acidosis such as lactic acidosis.",
    "albumin": "Serum albumin, a marker of nutritional state, hepatic synthesis and "
               "chronic illness burden.",
    "total_bilirubin": "Total bilirubin, a marker of hepatic function and haemolysis; "
                       "a component of organ-failure scores.",
    "lactate": "Blood lactate, a marker of tissue hypoperfusion and shock severity.",
    "ph": "Arterial blood pH, the overall acid-base state of the patient.",
}

# Namespace prefixes the eICU builder puts on codes. See
# tools/build_eicu_haced_dataset.py: the ICD channel mixes coded diagnoses with
# free-text concepts, and all but the numeric codes already read as English.
_EICU_CODE_NAMESPACES = {
    "H": "Pre-admission medical history",
    "A": "ICU admission diagnosis",
    "D": "Charted diagnosis",
}
_EICU_ICD9_PATH = Path(__file__).resolve().parents[2] / "resources" / "eicu_icd9_descriptions.json"


@lru_cache(maxsize=1)
def _eicu_icd9_descriptions() -> dict:
    """Code -> clinical text, derived from eICU's own icd9code/diagnosisstring pairs."""
    try:
        return json.loads(_EICU_ICD9_PATH.read_text())
    except OSError:
        return {}


def _eicu_variable_description(name: str, kind: str):
    """Readable description for one eICU variable, or None to keep the existing one."""
    if kind == "lab":
        return EICU_LAB_DESCRIPTIONS.get(name.removeprefix("lab::"))
    if kind != "icd":
        return None
    code = name.removeprefix("icd::")
    namespace, _, rest = code.partition(":")
    if namespace in _EICU_CODE_NAMESPACES and rest:
        return f"{_EICU_CODE_NAMESPACES[namespace]}: {rest.replace('|', ', ')}."
    if namespace in {"9", "10"}:
        text = _eicu_icd9_descriptions().get(code)
        if text:
            return f"ICD-{namespace} {rest} ({text})."
    return None


def _is_degenerate_description(spec) -> bool:
    """True when the adapter could not find real text for this variable.

    Two shapes count as degenerate, and they arrive by different paths in
    ``KEDGNFeatureAdapter._build_descriptions``:

      * labs with no entry in LAB_DESCRIPTIONS fall through to
        ``_fallback_description``, which says "observed in the patient's ...";
      * ICD codes with no hit in the records' "name" fields get
        ``title = icd_lookup.get(short, short)``, so the description degenerates
        to "ICD diagnosis <code>: <code>." -- the code printed twice.

    The second shape carries no fallback marker at all, which is why checking
    only for the fallback sentence repaired 9 of 272 variables instead of 264.
    """
    text = (spec.description or "").strip()
    if not text:
        return True
    if "observed in the patient" in text:
        return True
    if spec.kind == "icd":
        code = spec.name.removeprefix("icd::")
        return text == f"ICD diagnosis {code}: {code}."
    return False


def apply_eicu_variable_descriptions(adapter, logger=None) -> int:
    """Replace generic fallback descriptions on a fitted KEDGN adapter.

    Only specs still carrying the generic fallback are touched, so a MIMIC cohort
    -- where LAB_DESCRIPTIONS and the records' "name" fields already did the work
    -- is left exactly as it was.
    """
    repaired = 0
    for spec in adapter.specs:
        if not _is_degenerate_description(spec):
            continue
        better = _eicu_variable_description(spec.name, spec.kind)
        if better:
            spec.description = better
            repaired += 1
    if logger is not None and repaired:
        logger.info(
            f"KEDGN semantics: replaced {repaired}/{len(adapter.specs)} generic variable "
            "descriptions with eICU clinical text"
        )
    return repaired


def build_baseline_model(
    model_cfg: dict,
    data_cfg: dict,
    num_icd_features: int,
    num_lab_items: int,
    demo_input_dim: int,
    num_horizons: int,
) -> nn.Module:
    """Instantiate one baseline and wrap it in the HACED forward contract."""
    baseline = str(model_cfg.get("type", "")).strip().lower()
    max_visits = int(data_cfg.get("max_visits", 50))
    dropout = float(model_cfg.get("dropout", 0.3))
    input_dim = dense_feature_dim(num_icd_features, num_lab_items)

    if baseline == "lstm":
        core = LSTMClassifier(
            input_dim=input_dim,
            static_dim=demo_input_dim,
            hidden_dim=int(model_cfg.get("hidden_dim", 256)),
            num_layers=int(model_cfg.get("num_layers", 1)),
            dropout=dropout,
            bidirectional=bool(model_cfg.get("bidirectional", False)),
            num_classes=num_horizons,
        )
        return DenseSequenceBaseline(core)

    if baseline == "hitanet":
        core = HiTANetClassifier(
            input_dim=input_dim,
            static_dim=demo_input_dim,
            num_classes=num_horizons,
            hidden_dim=int(model_cfg.get("hidden_dim", 256)),
            time_hidden_dim=int(model_cfg.get("time_hidden_dim", 64)),
            key_hidden_dim=int(model_cfg.get("key_hidden_dim", 64)),
            time_attn_dim=int(model_cfg.get("time_attn_dim", 64)),
            num_heads=int(model_cfg.get("num_heads", 4)),
            num_layers=int(model_cfg.get("num_layers", 1)),
            ff_dim=int(model_cfg.get("ff_dim", 1024)),
            dropout=dropout,
            max_visits=max_visits,
            time_scale=float(model_cfg.get("time_scale", 365.0)),
            use_static=bool(model_cfg.get("use_static", True)),
        )
        return DenseSequenceBaseline(core)

    if baseline == "ode_gat":
        core = ODEGATClassifier(
            input_dim=input_dim,
            static_dim=demo_input_dim,
            num_classes=num_horizons,
            ode_hidden=int(model_cfg.get("ode_hidden", 128)),
            gat_hidden=int(model_cfg.get("gat_hidden", 64)),
            gat_heads=int(model_cfg.get("gat_heads", 4)),
            gat_dropout=float(model_cfg.get("gat_dropout", dropout)),
            mlp_hidden=model_cfg.get("mlp_hidden", [128]),
            mlp_dropout=float(model_cfg.get("mlp_dropout", dropout)),
            solver=str(model_cfg.get("solver", "rk4")),
            atol=float(model_cfg.get("atol", 1e-3)),
            rtol=float(model_cfg.get("rtol", 1e-3)),
            max_delta_t=model_cfg.get("max_delta_t"),
            time_scale=float(model_cfg.get("time_scale", 1.0)),
            step_size=model_cfg.get("step_size"),
        )
        return DenseSequenceBaseline(
            core,
            ode_lambda_1=float(model_cfg.get("ode_lambda_1", 0.0)),
            ode_lambda_2=float(model_cfg.get("ode_lambda_2", 0.0)),
            chronological=True,
            last_step_only=True,
        )

    if baseline == "tft_bce":
        encoder = MultimodalVisitEncoder(
            num_icd_codes=num_icd_features,
            num_lab_items=num_lab_items,
            demo_input_dim=demo_input_dim,
            embed_dim=int(model_cfg.get("icd_embed_dim", 64)),
            hidden_dim=int(model_cfg.get("hidden_dim", 256)),
            dropout=dropout,
            longformer_name=str(model_cfg["clinical_longformer"]),
            use_notes=bool(model_cfg.get("use_notes", True)),
            max_visits=max_visits,
            time_attn_dim=int(model_cfg.get("time_attn_dim", 64)),
            transformer_heads=int(model_cfg.get("transformer_heads", 4)),
            transformer_layers=int(model_cfg.get("transformer_layers", 1)),
            freeze_reason_layers=int(model_cfg.get("freeze_reason_layers", 9)),
            pretrained_kwargs=dict(model_cfg.get("pretrained_kwargs", {}) or {}),
        )
        core = TFTBCECARERModel(
            encoder=encoder,
            num_horizons=num_horizons,
            model_dim=int(model_cfg.get("tft_model_dim", 64)),
            tft_hidden_dim=int(model_cfg.get("tft_hidden_dim", 128)),
            heads=int(model_cfg.get("tft_heads", 4)),
            dropout=dropout,
            static_dim=int(demo_input_dim),
        )
        return BatchDictBaseline(core)

    if baseline == "gt_behrt":
        core = GTBEHRTClassifier(
            vocab_size=int(model_cfg["vocab_size"]),
            num_horizons=num_horizons,
            max_visits=max_visits,
            graph_embed_dim=int(model_cfg.get("graph_embed_dim", 108)),
            graph_layers=int(model_cfg.get("graph_layers", 3)),
            graph_heads=int(model_cfg.get("graph_heads", 2)),
            graph_dropout=float(model_cfg.get("graph_dropout", dropout)),
            hidden_size=model_cfg.get("hidden_size"),
            temporal_layers=int(model_cfg.get("temporal_layers", 6)),
            temporal_heads=int(model_cfg.get("temporal_heads", 12)),
            intermediate_size=int(model_cfg.get("intermediate_size", 512)),
            dropout=dropout,
            age_vocab_size=int(model_cfg.get("age_vocab_size", 103)),
            time_vocab_size=int(model_cfg.get("time_vocab_size", 367)),
            type_vocab_size=int(model_cfg.get("type_vocab_size", 11)),
            pad_token_id=int(model_cfg.get("pad_token_id", 1)),
        )
        return GraphViewBaseline(core)

    if baseline == "kedgn":
        core = KEDGNClassifier(
            num_variables=int(model_cfg["num_variables"]),
            num_horizons=num_horizons,
            hidden_dim=int(model_cfg.get("kedgn_hidden_dim", 12)),
            static_dim=demo_input_dim,
            classifier_hidden=int(model_cfg.get("classifier_hidden", 200)),
            rarity_alpha=float(model_cfg.get("rarity_alpha", 1.0)),
            query_vector_dim=int(model_cfg.get("query_vector_dim", 5)),
            node_emb_dim=int(model_cfg.get("node_emb_dim", 16)),
            plm_rep_dim=int(model_cfg.get("plm_rep_dim", 768)),
            variable_reps=model_cfg.get("variable_reps"),
            use_static=bool(model_cfg.get("use_static", True)),
        )
        return VariableViewBaseline(core, use_static=bool(model_cfg.get("use_static", True)))

    if baseline == "ethos":
        core = EthosTransformerLM(
            vocab_size=int(model_cfg["vocab_size"]),
            max_seq_len=int(model_cfg.get("max_seq_len", 512)),
            d_model=int(model_cfg.get("d_model", 256)),
            num_heads=int(model_cfg.get("num_heads", 8)),
            num_layers=int(model_cfg.get("num_layers", 4)),
            ff_mult=int(model_cfg.get("ff_mult", 4)),
            dropout=float(model_cfg.get("ethos_dropout", 0.1)),
            num_horizons=num_horizons,
        )
        return TokenStreamBaseline(core, lm_weight=float(model_cfg.get("stage2_lm_weight", 0.1)),
                                   time_unit=str(data_cfg.get("time_unit", "days")))

    if baseline == "carer":
        # exp02_carer_no_rationale on `main`: the rationale branch is off, so the
        # model mirrors z_r onto z_e and the alignment loss must be neutralised
        # with training.gamma = 0.
        core = CARERModel(
            num_icd_codes=num_icd_features,
            num_lab_items=num_lab_items,
            demo_input_dim=demo_input_dim,
            num_classes=num_horizons,
            embed_dim=int(model_cfg.get("icd_embed_dim", 64)),
            hidden_dim=int(model_cfg.get("hidden_dim", 256)),
            dropout=dropout,
            longformer_name=str(model_cfg["clinical_longformer"]),
            use_notes=bool(model_cfg.get("use_notes", False)),
            max_visits=max_visits,
            freeze_reason_layers=int(model_cfg.get("freeze_reason_layers", 9)),
            use_rationale=bool(model_cfg.get("use_rationale", False)),
            pretrained_kwargs=dict(model_cfg.get("pretrained_kwargs", {}) or {}),
        )
        return BatchDictBaseline(core)

    raise ValueError(f"Unknown baseline type '{baseline}'. Choose from {BASELINE_TYPES}.")


def fit_view_encoder(
    baseline: str,
    model_cfg: dict,
    data_cfg: dict,
    train_dense: "np.ndarray",
    train_lengths: "np.ndarray",
    icd_codes: list[str],
    include_icd_other_bucket: bool,
    lab_names: list[str],
    train_static: "np.ndarray | None" = None,
    train_times: "np.ndarray | None" = None,
    logger=None,
):
    """Fit GT-BEHRT's token vocabulary or KEDGN's variable adapter on training data.

    Returns ``(encoder, extra_model_cfg)``. The extra config carries the sizes the
    model constructor cannot know until the encoder exists -- the token vocabulary
    size for GT-BEHRT, the variable count and PLM embedding matrix for KEDGN.

    ``train_dense`` must be the ``dense_visit_features`` matrix of the *training*
    fold only, with ``train_lengths`` its per-sample visit counts.
    """
    feature_names = structured_feature_names(icd_codes, include_icd_other_bucket, lab_names)
    if train_dense.shape[2] != len(feature_names):
        raise ValueError(
            f"dense matrix has {train_dense.shape[2]} columns but {len(feature_names)} feature "
            "names were built; structured_feature_names must mirror dense_visit_features."
        )
    # No eICU/MIMIC cohort built by tools/build_eicu_haced_dataset.py carries an
    # OMR channel, so the OMR groups are enabled only when such columns exist.
    has_omr = any(name.startswith("omr::") for name in feature_names)

    if baseline == "gt_behrt":
        tokenizer = GTBEHRTVisitTokenizer(
            feature_names=feature_names,
            static_feature_names=STATIC_FEATURE_NAMES,
            max_nodes_per_visit=int(model_cfg.get("max_nodes_per_visit", 32)),
            num_value_bins=int(model_cfg.get("num_value_bins", 10)),
            min_values_for_bins=int(model_cfg.get("min_values_for_bins", 8)),
            include_icd=bool(model_cfg.get("include_icd", True)),
            include_lab_bins=bool(model_cfg.get("include_lab_bins", True)),
            include_omr_bins=bool(model_cfg.get("include_omr_bins", has_omr)),
        ).fit(train_dense, train_lengths)
        if logger is not None:
            logger.info(
                f"GT-BEHRT tokenizer fitted on train fold | vocab_size={tokenizer.vocab_size} | "
                f"max_nodes_per_visit={tokenizer.max_nodes_per_visit} | omr_bins={has_omr}"
            )
        return tokenizer, {"vocab_size": tokenizer.vocab_size, "pad_token_id": tokenizer.pad_token_id}

    if baseline == "kedgn":
        eicu_namespaces = {"9", "10", "H", "A", "D"}
        namespaced_eicu = bool(icd_codes) and all(
            ":" in code and code.partition(":")[0] in eicu_namespaces for code in icd_codes
        )
        adapter = KEDGNFeatureAdapter(
            feature_names=feature_names,
            # eICU descriptions are public code names / namespace text repaired
            # below. Do not scan held-out records for variable descriptions.
            patients_jsonl=None if namespaced_eicu else data_cfg.get("patients_jsonl"),
            icd_descriptions_path=data_cfg.get("icd_descriptions_path"),
            include_icd=bool(model_cfg.get("include_icd", True)),
            include_labs=bool(model_cfg.get("include_labs", True)),
            include_omr=bool(model_cfg.get("include_omr", has_omr)),
            normalize_continuous=bool(model_cfg.get("normalize_continuous", True)),
            time_scale=float(model_cfg.get("time_scale", 365.0)),
        ).fit(train_dense, train_lengths)
        apply_eicu_variable_descriptions(adapter, logger=logger)
        # `semantic` is the key the MIMIC configs on `main` use; accept the
        # plural spelling too so a typo does not silently fall back to defaults
        # and regenerate embeddings into the wrong cache directory.
        # Loading the frozen PLM consumes CPU RNG state on a cache miss. Keep
        # the downstream classifier initialization identical on cache hits.
        with torch.random.fork_rng(devices=[]):
            reps = ensure_kedgn_variable_reps(
                adapter.variable_metadata(),
                model_cfg.get("semantic", model_cfg.get("semantics")),
                logger=logger,
            )
        if logger is not None:
            logger.info(
                f"KEDGN adapter fitted on train fold | num_variables={adapter.num_variables} | "
                f"variable_reps={tuple(reps.shape)}"
            )
        return adapter, {
            "num_variables": adapter.num_variables,
            "plm_rep_dim": int(reps.shape[1]),
            "variable_reps": reps,
        }

    if baseline == "ethos":
        tokenizer = EthosSequenceTokenizer(
            n_quantiles=int(model_cfg.get("n_quantiles", 10)),
            max_seq_len=int(model_cfg.get("max_seq_len", 512)),
            dynamic_top_k=int(model_cfg.get("dynamic_top_k", 12)),
            static_top_k=int(model_cfg.get("static_top_k", 8)),
            time_feature_index=model_cfg.get("time_feature_index"),
            include_time_tokens=bool(model_cfg.get("include_time_tokens", True)),
            num_classes=int(model_cfg.get("num_horizons", 5)),
        )
        # X_static must be supplied or static_top_k selects nothing (sta=0) and
        # the demographic tokens silently vanish from the stream.
        tokenizer.fit(
            X_seq=train_dense,
            lengths=train_lengths,
            X_static=train_static,
            times=train_times,
        )
        if logger is not None:
            logger.info(
                f"ETHOS tokenizer fitted on train fold | vocab_size={tokenizer.vocab_size} | "
                f"dyn={len(tokenizer.dynamic_indices)} | sta={len(tokenizer.static_indices)}"
            )
        return tokenizer, {"vocab_size": tokenizer.vocab_size}

    raise ValueError(f"Baseline '{baseline}' has no fitted view encoder.")
