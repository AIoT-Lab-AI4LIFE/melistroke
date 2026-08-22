"""Paper baselines, ported from the `main` branch and run on the HACED harness.

Model code under this package is copied verbatim from ``src/sequence`` on
`main`; only import paths changed. The registry below is the single place that
knows how to instantiate each one from a config block.

Status of the eight baselines in Table 1 of the paper:

  ported here   LSTM, HiTANet, ODE-GAT, TFT-BCE
  not yet       GT-BEHRT, KEDGN, ETHOS, CARER  (each needs its own input view:
                a visit graph, variable-level series with PLM variable
                embeddings, an event-token stream, and LLM rationales
                respectively -- see docs/baselines_internal.md)
"""

from __future__ import annotations

import torch.nn as nn

from src.baselines.hitanet import HiTANetClassifier
from src.baselines.lstm import LSTMClassifier
from src.baselines.ode_gat import ODEGATClassifier
from src.baselines.tft_bce import TFTBCECARERModel, MultimodalVisitEncoder
from src.baselines.wrappers import (
    BatchDictBaseline,
    DenseSequenceBaseline,
    dense_feature_dim,
)

BASELINE_TYPES = ("lstm", "hitanet", "ode_gat", "tft_bce")

# Baselines that read clinical notes. Kept explicit because the internal-cohort
# ablation showed the note channel carries almost all of the signal, so any
# results table must say which rows had access to it.
MULTIMODAL_BASELINES = ("tft_bce",)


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
        )
        return DenseSequenceBaseline(
            core,
            ode_lambda_1=float(model_cfg.get("ode_lambda_1", 0.0)),
            ode_lambda_2=float(model_cfg.get("ode_lambda_2", 0.0)),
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

    raise ValueError(f"Unknown baseline type '{baseline}'. Choose from {BASELINE_TYPES}.")
