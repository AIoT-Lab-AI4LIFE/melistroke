"""Additional multi-horizon baselines.

This module contains three deliberately isolated baselines for the v2.1 CARER
benchmark:

* ``MatchedDiscreteHazardCARERModel``: a censor-aware discrete logistic-hazard
  head on the shared structured/note representation;
* ``TFTBCECARERModel``: the core Temporal Fusion Transformer blocks (variable
  selection, gated residual networks, recurrent encoder and interpretable
  attention) with a direct five-horizon BCE head;
* ``DeepHitSingleCARERModel``: the single-event PMF parameterisation and
  likelihood/ranking loss used by PyCox's DeepHitSingle implementation.

The multimodal visit encoder intentionally follows the existing CARER/HACED
input contract: HiTANet-style structured visit states plus frozen
Clinical-Longformer visit-note features. No HACED evidence streams, gate prior,
monotonic loss, hard-negative loss, or rationale branch is used here.
"""

from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

# Ported from the `main` branch (src/sequence/additional_baselines.py). Only the
# three imports changed: this branch already ships the identical building blocks
# under src/haced, so the sys.path hack into carer-pipeline is unnecessary.
from src.haced.attention import AttentionPooling as _AttentionPooling
from src.haced.encoders import ClinicalNoteEncoder, HiTANetStructuredEncoder


ADDITIONAL_BASELINE_TYPES = {
    "matched_discrete_hazard_carer",
    "tft_bce_carer",
    "deephit_single_carer",
}


def _logit_from_probability(probability: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return torch.logit(probability.clamp(min=eps, max=1.0 - eps))


def _horizon_tensor(horizon_days: Sequence[int], device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    horizons = torch.as_tensor([int(day) for day in horizon_days], device=device, dtype=dtype)
    if horizons.numel() == 0 or bool(torch.any(horizons <= 0)):
        raise ValueError(f"horizon_days must contain positive values, got {list(horizon_days)}")
    if not bool(torch.all(horizons[1:] > horizons[:-1])):
        raise ValueError(f"horizon_days must be strictly increasing, got {list(horizon_days)}")
    return horizons


def duration_indices(
    times: torch.Tensor,
    horizon_days: Sequence[int],
) -> torch.Tensor:
    """Map event/censor times to the interval containing the time.

    The convention matches the benchmark intervals ``(0, h_1]``,
    ``(h_1, h_2]``, ...: an event exactly at a boundary belongs to the earlier
    interval. This is the same left-sided bucket convention used by the
    existing survival utilities.
    """

    horizons = _horizon_tensor(horizon_days, times.device, times.dtype)
    clipped = times.reshape(-1).clamp(min=0.0, max=float(horizons[-1].item()))
    return torch.bucketize(clipped, horizons, right=False).clamp(max=horizons.numel() - 1)


class MultimodalVisitEncoder(nn.Module):
    """Shared v2.1 visit representation used by the three new baselines."""

    def __init__(
        self,
        num_icd_codes: int,
        num_lab_items: int,
        demo_input_dim: int,
        embed_dim: int = 64,
        hidden_dim: int = 256,
        dropout: float = 0.3,
        longformer_name: str = "yikuan8/Clinical-Longformer",
        use_notes: bool = True,
        max_visits: int = 50,
        time_attn_dim: int = 64,
        transformer_heads: int = 4,
        transformer_layers: int = 1,
        freeze_reason_layers: int = 9,
        pretrained_kwargs: dict | None = None,
    ):
        super().__init__()
        self.use_notes = bool(use_notes)
        self.hidden_dim = int(hidden_dim)
        self.embed_dim = int(embed_dim)
        self.struct_enc = HiTANetStructuredEncoder(
            num_icd_codes=num_icd_codes,
            num_lab_items=num_lab_items,
            demo_input_dim=demo_input_dim,
            embed_dim=embed_dim,
            time_attn_dim=time_attn_dim,
            num_heads=transformer_heads,
            num_layers=transformer_layers,
            dropout=dropout,
            max_visits=max_visits,
        )
        self.visit_struct_proj = nn.Linear(embed_dim, hidden_dim)

        if self.use_notes:
            self.note_enc = ClinicalNoteEncoder(
                longformer_name,
                embed_dim,
                freeze=True,
                pretrained_kwargs=pretrained_kwargs or {},
            )
            note_hidden = int(self.note_enc.model.config.hidden_size)
            self.note_attn_pool = _AttentionPooling(embed_dim, note_hidden, embed_dim)
            self.note_proj = nn.Sequential(
                nn.Linear(embed_dim, embed_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
            )
        else:
            self.note_enc = None
            self.note_attn_pool = None
            self.note_proj = None

    def _encode_visit_notes(self, note_ids: torch.Tensor, note_mask: torch.Tensor) -> torch.Tensor:
        if self.note_enc is None:
            raise RuntimeError("_encode_visit_notes called while notes are disabled")
        batch_size, num_visits, seq_len = note_ids.shape
        flat_ids = note_ids.reshape(batch_size * num_visits, seq_len)
        flat_mask = note_mask.reshape(batch_size * num_visits, seq_len)
        valid = flat_mask.sum(dim=-1) > 0
        hidden_size = int(self.note_enc.model.config.hidden_size)
        dtype = self.note_enc.model.embeddings.word_embeddings.weight.dtype
        note_hidden = torch.zeros(
            batch_size * num_visits,
            seq_len,
            hidden_size,
            device=note_ids.device,
            dtype=dtype,
        )
        if bool(valid.any()):
            with torch.no_grad():
                encoded = self.note_enc.model(
                    input_ids=flat_ids[valid],
                    attention_mask=flat_mask[valid],
                )
            note_hidden[valid] = encoded.last_hidden_state
        return note_hidden.reshape(batch_size, num_visits, seq_len, hidden_size)

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        struct_out = self.struct_enc(
            icd_seq=batch["icd_seq"],
            lab_seq=batch["lab_seq"],
            lab_mask=batch["lab_mask"],
            time_intervals=batch["time_intervals"],
            visit_mask=batch["visit_mask"],
            demo=batch["demo"],
        )
        structured_visits = struct_out["visit_states"]
        visit_states = structured_visits
        note_ctx = None
        note_attention = None
        if self.use_notes and "note_ids" in batch:
            note_hidden = self._encode_visit_notes(batch["note_ids"], batch["note_mask"])
            note_ctx, note_attention = self.note_attn_pool(
                structured_visits,
                note_hidden,
                batch["note_mask"],
                return_weights=True,
            )
            visit_states = visit_states + self.note_proj(note_ctx)

        visit_states = self.visit_struct_proj(visit_states)
        visit_mask = batch["visit_mask"].bool()
        weights = struct_out["fused_attention"].unsqueeze(-1) * visit_mask.unsqueeze(-1).float()
        base_state = torch.sum(visit_states * weights, dim=1)
        return {
            "visit_states": visit_states,
            "base_state": base_state,
            "visit_mask": visit_mask,
            "note_attention": note_attention,
            "structured_visit_states": structured_visits,
        }


class MatchedDiscreteHazardCARERModel(nn.Module):
    """Censor-aware discrete logistic-hazard baseline."""

    def __init__(self, encoder: MultimodalVisitEncoder, num_horizons: int, hidden_dim: int, dropout: float):
        super().__init__()
        self.encoder = encoder
        self.hazard_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, int(num_horizons)),
        )

    def forward(self, batch: dict[str, torch.Tensor], return_explanations: bool = False) -> dict[str, torch.Tensor]:
        del return_explanations
        encoded = self.encoder(batch)
        hazard_logits = self.hazard_head(encoded["base_state"])
        interval_hazard = torch.sigmoid(hazard_logits)
        survival = torch.cumprod(1.0 - interval_hazard, dim=-1)
        risk = 1.0 - survival
        return {
            "logits": _logit_from_probability(risk),
            "probabilities": risk,
            "interval_hazard": interval_hazard,
            "survival": survival,
            "visit_states": encoded["visit_states"],
        }


class GatedResidualNetwork(nn.Module):
    """TFT gated residual network, including optional context injection."""

    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, context_dim: int | None = None, dropout: float = 0.1):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.context_proj = nn.Linear(context_dim, hidden_dim, bias=False) if context_dim else None
        self.hidden = nn.Linear(hidden_dim, hidden_dim)
        self.output = nn.Linear(hidden_dim, output_dim * 2)
        self.skip = nn.Linear(input_dim, output_dim) if input_dim != output_dim else nn.Identity()
        self.norm = nn.LayerNorm(output_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, context: torch.Tensor | None = None) -> torch.Tensor:
        residual = self.skip(x)
        hidden = self.input_proj(x)
        if context is not None:
            hidden = hidden + self.context_proj(context)
        hidden = F.elu(hidden)
        hidden = self.dropout(F.elu(self.hidden(hidden)))
        gated = F.glu(self.output(hidden), dim=-1)
        return self.norm(residual + gated)


class VariableSelectionNetwork(nn.Module):
    """TFT variable selection over the latent visit features."""

    def __init__(self, num_variables: int, model_dim: int, hidden_dim: int, dropout: float):
        super().__init__()
        self.num_variables = int(num_variables)
        self.model_dim = int(model_dim)
        self.variable_grns = nn.ModuleList(
            [GatedResidualNetwork(1, hidden_dim, model_dim, dropout=dropout) for _ in range(num_variables)]
        )
        self.weight_grn = GatedResidualNetwork(
            num_variables * model_dim,
            hidden_dim,
            num_variables,
            dropout=dropout,
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if x.dim() != 3 or x.size(-1) != self.num_variables:
            raise ValueError(
                f"Expected latent visits (B,T,{self.num_variables}), got {tuple(x.shape)}"
            )
        variable_embeddings = torch.stack(
            [grn(x[..., idx : idx + 1]) for idx, grn in enumerate(self.variable_grns)],
            dim=-2,
        )
        weights = torch.softmax(self.weight_grn(variable_embeddings.flatten(-2)), dim=-1)
        selected = torch.sum(weights.unsqueeze(-1) * variable_embeddings, dim=-2)
        return selected, weights


class TemporalFusionCore(nn.Module):
    """Compact TFT core for past-visit encoding and horizon queries."""

    def __init__(self, input_dim: int, static_dim: int, num_horizons: int, model_dim: int, hidden_dim: int, heads: int, dropout: float):
        super().__init__()
        if model_dim % heads != 0:
            raise ValueError(f"TFT model_dim={model_dim} must be divisible by heads={heads}")
        self.num_horizons = int(num_horizons)
        self.model_dim = int(model_dim)
        self.variable_selection = VariableSelectionNetwork(input_dim, model_dim, hidden_dim, dropout)
        self.static_context = GatedResidualNetwork(static_dim, hidden_dim, model_dim, dropout=dropout)
        self.encoder_lstm = nn.LSTM(model_dim, model_dim, num_layers=1, batch_first=True)
        self.static_enrichment = GatedResidualNetwork(
            model_dim,
            hidden_dim,
            model_dim,
            context_dim=model_dim,
            dropout=dropout,
        )
        self.horizon_embedding = nn.Embedding(num_horizons, model_dim)
        self.horizon_enrichment = GatedResidualNetwork(
            model_dim,
            hidden_dim,
            model_dim,
            context_dim=model_dim,
            dropout=dropout,
        )
        self.attention = nn.MultiheadAttention(model_dim, heads, dropout=dropout, batch_first=True)
        self.attn_gate = GatedResidualNetwork(model_dim, hidden_dim, model_dim, dropout=dropout)
        self.output = nn.Sequential(
            GatedResidualNetwork(model_dim, hidden_dim, model_dim, dropout=dropout),
            nn.Linear(model_dim, 1),
        )

    def forward(self, visits: torch.Tensor, static: torch.Tensor, visit_mask: torch.Tensor) -> dict[str, torch.Tensor]:
        selected, variable_weights = self.variable_selection(visits)
        static_context = self.static_context(static)
        encoded, _ = self.encoder_lstm(selected)
        enriched = self.static_enrichment(encoded, static_context.unsqueeze(1))

        horizon_ids = torch.arange(self.num_horizons, device=visits.device)
        queries = self.horizon_embedding(horizon_ids).unsqueeze(0).expand(visits.size(0), -1, -1)
        queries = self.horizon_enrichment(queries, static_context.unsqueeze(1).expand(-1, self.num_horizons, -1))
        attended, attention_weights = self.attention(
            queries,
            enriched,
            enriched,
            key_padding_mask=~visit_mask.bool(),
            need_weights=True,
            average_attn_weights=False,
        )
        attended = self.attn_gate(attended + queries)
        logits = self.output(attended).squeeze(-1)
        return {
            "logits": logits,
            "variable_weights": variable_weights,
            "temporal_attention": attention_weights,
        }


class TFTBCECARERModel(nn.Module):
    """TFT core with the benchmark's direct masked multi-horizon BCE head."""

    def __init__(self, encoder: MultimodalVisitEncoder, num_horizons: int, model_dim: int, tft_hidden_dim: int, heads: int, dropout: float, static_dim: int):
        super().__init__()
        self.encoder = encoder
        self.tft = TemporalFusionCore(
            input_dim=encoder.hidden_dim,
            static_dim=static_dim,
            num_horizons=num_horizons,
            model_dim=model_dim,
            hidden_dim=tft_hidden_dim,
            heads=heads,
            dropout=dropout,
        )

    def forward(self, batch: dict[str, torch.Tensor], return_explanations: bool = False) -> dict[str, torch.Tensor]:
        del return_explanations
        encoded = self.encoder(batch)
        tft_out = self.tft(encoded["visit_states"], batch["demo"], encoded["visit_mask"])
        probabilities = torch.sigmoid(tft_out["logits"])
        return {
            **tft_out,
            "probabilities": probabilities,
            "visit_states": encoded["visit_states"],
        }


def _deep_hit_rank_matrix(idx_durations: torch.Tensor, events: torch.Tensor) -> torch.Tensor:
    """PyCox/DeepHit pair matrix: observed earlier events rank above later cases."""

    idx = idx_durations.reshape(-1, 1)
    event = events.reshape(-1, 1) > 0.5
    return event & ((idx < idx.transpose(0, 1)) | ((idx == idx.transpose(0, 1)) & ~event.transpose(0, 1)))


def deephit_single_loss(
    pmf_logits: torch.Tensor,
    times: torch.Tensor,
    events: torch.Tensor,
    target_masks: torch.Tensor,
    horizon_days: Sequence[int],
    alpha: float = 0.2,
    sigma: float = 0.1,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """DeepHitSingle NLL plus the published pairwise ranking loss.

    The output has one PMF logit per event interval. PyCox's implementation
    appends a zero logit representing survival beyond the final interval; the
    same implicit terminal mass is used here.
    """

    if pmf_logits.dim() != 2:
        raise ValueError(f"pmf_logits must be (B,K), got {tuple(pmf_logits.shape)}")
    valid = target_masks.float().sum(dim=-1) > 0
    if not bool(valid.any()):
        zero = pmf_logits.sum() * 0.0
        return zero, zero, zero
    phi = pmf_logits[valid]
    t = times.reshape(-1)[valid]
    e = events.reshape(-1)[valid].float()
    idx = duration_indices(t, horizon_days)
    phi_full = torch.cat([phi, torch.zeros_like(phi[:, :1])], dim=1)
    log_norm = torch.logsumexp(phi_full, dim=1)
    log_pmf = phi_full - log_norm.unsqueeze(1)
    event_log_prob = log_pmf.gather(1, idx.unsqueeze(1)).squeeze(1)
    # Censoring contribution is log P(T > t), including the implicit terminal mass.
    cdf = torch.softmax(phi_full, dim=1).cumsum(dim=1)
    survival_after = (1.0 - cdf.gather(1, idx.unsqueeze(1)).squeeze(1)).clamp_min(1e-7)
    nll = -(e * event_log_prob + (1.0 - e) * torch.log(survival_after)).mean()

    rank_mat = _deep_hit_rank_matrix(idx, e).to(dtype=phi.dtype)
    pmf = torch.softmax(phi_full, dim=1)
    one_hot = F.one_hot(idx, num_classes=pmf.size(1)).to(dtype=pmf.dtype)
    cdf_at_j = pmf.cumsum(dim=1) @ one_hot.transpose(0, 1)
    diagonal = torch.diagonal(cdf_at_j)
    difference = diagonal.unsqueeze(1) - cdf_at_j.transpose(0, 1)
    rank_loss = (rank_mat * torch.exp(-difference / max(float(sigma), 1e-8))).mean()
    total = float(alpha) * nll + (1.0 - float(alpha)) * rank_loss
    return total, nll, rank_loss


class DeepHitSingleCARERModel(nn.Module):
    """DeepHitSingle PMF head on the common multimodal sequence encoder."""

    def __init__(self, encoder: MultimodalVisitEncoder, num_horizons: int, hidden_dim: int, dropout: float):
        super().__init__()
        self.encoder = encoder
        self.pmf_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, int(num_horizons)),
        )

    def forward(self, batch: dict[str, torch.Tensor], return_explanations: bool = False) -> dict[str, torch.Tensor]:
        del return_explanations
        encoded = self.encoder(batch)
        pmf_logits = self.pmf_head(encoded["base_state"])
        pmf_full = torch.softmax(torch.cat([pmf_logits, torch.zeros_like(pmf_logits[:, :1])], dim=1), dim=1)
        pmf = pmf_full[:, :-1]
        risk = pmf.cumsum(dim=1)
        survival = 1.0 - risk
        return {
            "logits": _logit_from_probability(risk),
            "probabilities": risk,
            "survival": survival,
            "pmf": pmf,
            "pmf_logits": pmf_logits,
            "visit_states": encoded["visit_states"],
        }


def build_additional_baseline_model(
    config: dict,
    num_icd_codes: int,
    num_lab_items: int,
    demo_input_dim: int,
    output_dim: int,
) -> nn.Module:
    """Build one of the three explicitly configured additional baselines."""

    model_cfg = dict(config["model"])
    model_type = str(model_cfg.get("type", "")).strip().lower()
    if model_type not in ADDITIONAL_BASELINE_TYPES:
        raise ValueError(f"Unsupported additional baseline type: {model_type}")
    encoder = MultimodalVisitEncoder(
        num_icd_codes=num_icd_codes,
        num_lab_items=num_lab_items,
        demo_input_dim=demo_input_dim,
        embed_dim=int(model_cfg.get("icd_embed_dim", 64)),
        hidden_dim=int(model_cfg.get("hidden_dim", 256)),
        dropout=float(model_cfg.get("dropout", 0.3)),
        longformer_name=str(model_cfg["clinical_longformer"]),
        use_notes=bool(model_cfg.get("use_notes", True)),
        max_visits=int(config["data"].get("max_visits", 50)),
        time_attn_dim=int(model_cfg.get("time_attn_dim", 64)),
        transformer_heads=int(model_cfg.get("transformer_heads", 4)),
        transformer_layers=int(model_cfg.get("transformer_layers", 1)),
        freeze_reason_layers=int(model_cfg.get("freeze_reason_layers", 9)),
        pretrained_kwargs=dict(model_cfg.get("pretrained_kwargs", {}) or {}),
    )
    num_horizons = int(output_dim)
    hidden_dim = int(model_cfg.get("hidden_dim", 256))
    dropout = float(model_cfg.get("dropout", 0.3))
    if model_type == "matched_discrete_hazard_carer":
        return MatchedDiscreteHazardCARERModel(encoder, num_horizons, hidden_dim, dropout)
    if model_type == "deephit_single_carer":
        return DeepHitSingleCARERModel(encoder, num_horizons, hidden_dim, dropout)
    return TFTBCECARERModel(
        encoder=encoder,
        num_horizons=num_horizons,
        model_dim=int(model_cfg.get("tft_model_dim", 64)),
        tft_hidden_dim=int(model_cfg.get("tft_hidden_dim", 128)),
        heads=int(model_cfg.get("tft_heads", 4)),
        dropout=dropout,
        static_dim=int(demo_input_dim),
    )


def discrete_hazard_nll(
    interval_hazard: torch.Tensor,
    times: torch.Tensor,
    events: torch.Tensor,
    target_masks: torch.Tensor,
    horizon_days: Sequence[int],
) -> torch.Tensor:
    """Masked Bernoulli likelihood for discrete conditional hazards."""

    if interval_hazard.dim() != 2:
        raise ValueError(f"interval_hazard must be (B,K), got {tuple(interval_hazard.shape)}")
    valid_rows = target_masks.float().sum(dim=-1) > 0
    if not bool(valid_rows.any()):
        return interval_hazard.sum() * 0.0
    hazards = interval_hazard.clamp(min=1e-6, max=1.0 - 1e-6)
    idx = duration_indices(times, horizon_days)
    interval_ids = torch.arange(hazards.size(1), device=hazards.device).view(1, -1)
    before_or_at = interval_ids <= idx.view(-1, 1)
    observed = target_masks.bool()
    observed = torch.where(events.view(-1, 1) > 0.5, before_or_at & observed, observed)
    observed = observed & valid_rows.view(-1, 1)
    event_target = F.one_hot(idx, num_classes=hazards.size(1)).to(dtype=hazards.dtype)
    event_target = event_target * (events.view(-1, 1) > 0.5).to(dtype=hazards.dtype)
    log_likelihood = event_target * torch.log(hazards) + (1.0 - event_target) * torch.log1p(-hazards)
    return -(log_likelihood * observed.float()).sum() / observed.float().sum().clamp_min(1.0)


def compute_additional_baseline_loss(
    out: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    objective: str,
    bce_criterion: nn.Module,
    horizon_days: Sequence[int],
    deephit_alpha: float = 0.2,
    deephit_sigma: float = 0.1,
) -> dict[str, torch.Tensor]:
    """Return the loss dictionary expected by ``CARERMultiHorizonTrainer``."""

    objective = str(objective).strip().lower()
    zero = out["logits"].sum() * 0.0
    horizon_loss = zero
    survival_loss = zero
    rank_loss = zero
    if objective == "bce":
        horizon_loss = bce_criterion(out["logits"], batch["targets"].float(), batch["target_masks"].float())
        total = horizon_loss
    elif objective == "discrete_hazard":
        survival_loss = discrete_hazard_nll(
            out["interval_hazard"],
            batch["survival_time"].float(),
            batch["survival_event"].float(),
            batch["target_masks"].float(),
            horizon_days,
        )
        total = survival_loss
    elif objective == "deephit_single":
        total, nll, rank_loss = deephit_single_loss(
            out["pmf_logits"],
            batch["survival_time"].float(),
            batch["survival_event"].float(),
            batch["target_masks"].float(),
            horizon_days,
            alpha=deephit_alpha,
            sigma=deephit_sigma,
        )
        survival_loss = nll
    else:
        raise ValueError(f"Unsupported additional-baseline objective: {objective}")
    return {
        "cls": total,
        "survival": survival_loss,
        "horizon": horizon_loss,
        "rank": rank_loss,
        "align": zero,
        "aux": zero,
        "total": total,
    }
