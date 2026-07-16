from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.carer import _AttentionPooling
from models.encoders import ClinicalNoteEncoder, HiTANetStructuredEncoder
from src.sequence.survival import cumulative_risk_from_hazards, logits_from_probabilities



def _parse_pair_ranking_horizons(value: object, num_horizons: int) -> list[int]:
    if num_horizons <= 0:
        return []
    if value is None:
        candidates = [min(1, num_horizons - 1), min(2, num_horizons - 1)]
    elif isinstance(value, str):
        raw = value.strip().lower()
        if raw == "all":
            candidates = list(range(num_horizons))
        elif raw in {"short", "early"}:
            candidates = [0, min(1, num_horizons - 1), min(2, num_horizons - 1)]
        else:
            candidates = [int(part.strip()) for part in raw.split(",") if part.strip()]
    else:
        candidates = [int(item) for item in value]  # type: ignore[arg-type]

    out: list[int] = []
    for idx in candidates:
        if 0 <= int(idx) < num_horizons and int(idx) not in out:
            out.append(int(idx))
    return out


def _masked_softmax(scores: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mask = mask.bool()
    scores = scores.masked_fill(~mask, -1e9)
    weights = torch.softmax(scores, dim=-1) * mask.float()
    return weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-6)


def _masked_mean(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    weights = mask.float().unsqueeze(-1)
    return (x * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1e-6)


class HACEDSurvEvidenceModule(nn.Module):
    """Chronic / acute / historical evidence decomposition."""

    def __init__(
        self,
        hidden_dim: int,
        num_horizons: int,
        hist_feature_dim: int,
        dropout: float = 0.3,
        use_evidence_decomposition: bool = True,
        use_chronic_stream: bool = True,
        use_acute_stream: bool = True,
        use_historical_stream: bool = True,
    ):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.num_horizons = int(num_horizons)
        self.hist_feature_dim = int(hist_feature_dim)
        self.use_evidence_decomposition = bool(use_evidence_decomposition)
        self.use_chronic_stream = bool(use_chronic_stream)
        self.use_acute_stream = bool(use_acute_stream)
        self.use_historical_stream = bool(use_historical_stream)

        self.chronic_gru = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
        )
        self.chronic_attn = nn.Sequential(
            nn.Linear(hidden_dim + 3, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )

        self.residual_proj = nn.Linear(hidden_dim, hidden_dim)
        self.acute_attn = nn.Linear(hidden_dim, 1)
        self.acute_decay = nn.Parameter(torch.tensor(1.0))

        hist_in = hidden_dim * 2 + hist_feature_dim + 2
        self.historical_attn = nn.Sequential(
            nn.Linear(hist_in, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

        self.horizon_embed = nn.Embedding(num_horizons, hidden_dim)
        gate_in = hidden_dim * 5 + 5
        self.gate = nn.Sequential(
            nn.Linear(gate_in, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 3),
        )

        stream_mask = torch.tensor(
            [
                1.0 if self.use_chronic_stream else 0.0,
                1.0 if self.use_acute_stream else 0.0,
                1.0 if self.use_historical_stream else 0.0,
            ],
            dtype=torch.float32,
        )
        if float(stream_mask.sum().item()) <= 0:
            stream_mask[0] = 1.0
            self.use_chronic_stream = True
        self.register_buffer("stream_mask", stream_mask)

    def _time_features(self, recency_days: torch.Tensor, visit_mask: torch.Tensor) -> torch.Tensor:
        bsz, num_visits = recency_days.shape
        positions = torch.arange(num_visits, device=recency_days.device, dtype=recency_days.dtype)
        positions = positions.view(1, num_visits).expand(bsz, -1) / float(max(num_visits - 1, 1))
        valid = visit_mask.float()
        lengths = valid.sum(dim=-1, keepdim=True).clamp_min(1.0)
        mean_recency = (recency_days * valid).sum(dim=-1, keepdim=True) / lengths
        max_recency = recency_days.masked_fill(~visit_mask.bool(), 0.0).max(dim=-1, keepdim=True).values
        visit_fraction = lengths / float(max(num_visits, 1))
        visit_time = torch.stack(
            [
                torch.log1p(recency_days) / 10.0,
                positions,
                valid,
            ],
            dim=-1,
        )
        summary = torch.cat(
            [
                torch.log1p(mean_recency) / 10.0,
                torch.log1p(max_recency) / 10.0,
                visit_fraction,
            ],
            dim=-1,
        )
        return visit_time, summary

    def forward(
        self,
        visit_states: torch.Tensor,
        base_state: torch.Tensor,
        visit_mask: torch.Tensor,
        recency_days: torch.Tensor,
        hist_features: torch.Tensor | None,
        target_embedding: torch.Tensor,
        hard_negative: torch.Tensor | None = None,
        has_any_note: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        visit_mask = visit_mask.bool()
        bsz, num_visits, hidden_dim = visit_states.shape
        if hist_features is None:
            hist_features = visit_states.new_zeros((bsz, num_visits, self.hist_feature_dim))
        hist_features = hist_features.to(device=visit_states.device, dtype=visit_states.dtype)
        if hist_features.size(-1) != self.hist_feature_dim:
            raise ValueError(
                f"Expected hist_feature_dim={self.hist_feature_dim}, got {hist_features.size(-1)}"
            )

        masked_visits = visit_states * visit_mask.unsqueeze(-1).float()
        visit_time, time_summary = self._time_features(recency_days, visit_mask)

        if not self.use_evidence_decomposition:
            zero_state = torch.zeros_like(base_state)
            uniform = visit_mask.float() / visit_mask.float().sum(dim=-1, keepdim=True).clamp_min(1.0)
            horizon_ids = torch.arange(self.num_horizons, device=visit_states.device)
            horizon_emb = self.horizon_embed(horizon_ids).unsqueeze(0).expand(bsz, -1, -1)
            alpha = visit_states.new_zeros((bsz, self.num_horizons, 3))
            alpha[..., 0] = 1.0
            gate_logits = visit_states.new_zeros((bsz, self.num_horizons, 3))
            z_interval = base_state.unsqueeze(1).expand(-1, self.num_horizons, -1)
            return {
                "z_chronic": base_state,
                "z_acute": zero_state,
                "z_historical": zero_state,
                "z_interval": z_interval,
                "stream_gate": alpha,
                "stream_gate_logits": gate_logits,
                "horizon_embedding": horizon_emb,
                "attention_chronic": uniform,
                "attention_acute": uniform,
                "attention_historical": uniform,
                "chronic_seq": masked_visits,
            }

        chronic_seq, _ = self.chronic_gru(masked_visits)
        chronic_seq = chronic_seq * visit_mask.unsqueeze(-1).float()
        chronic_input = torch.cat([chronic_seq, visit_time], dim=-1)
        chronic_scores = self.chronic_attn(chronic_input).squeeze(-1)
        attn_chronic = _masked_softmax(chronic_scores, visit_mask)
        z_chronic = torch.sum(attn_chronic.unsqueeze(-1) * chronic_seq, dim=1)

        chronic_prior = torch.cat([torch.zeros_like(chronic_seq[:, :1, :]), chronic_seq[:, :-1, :]], dim=1)
        residual = visit_states - self.residual_proj(chronic_prior)
        residual = residual * visit_mask.unsqueeze(-1).float()
        acute_scores = self.acute_attn(residual).squeeze(-1)
        acute_scores = acute_scores - F.softplus(self.acute_decay) * torch.log1p(recency_days)
        attn_acute = _masked_softmax(acute_scores, visit_mask)
        z_acute = torch.sum(attn_acute.unsqueeze(-1) * residual, dim=1)

        q = target_embedding.unsqueeze(1).expand(-1, num_visits, -1)
        hist_input = torch.cat(
            [
                visit_states,
                q,
                hist_features,
                torch.log1p(recency_days).unsqueeze(-1) / 10.0,
                visit_time[..., 1:2],
            ],
            dim=-1,
        )
        hist_scores = self.historical_attn(hist_input).squeeze(-1)
        target_like_present = hist_features.abs().sum(dim=-1) > 0
        hist_mask = visit_mask & target_like_present
        has_hist = hist_mask.any(dim=-1, keepdim=True)
        hist_attention_mask = torch.where(has_hist, hist_mask, visit_mask)
        attn_historical = _masked_softmax(hist_scores, hist_attention_mask)
        z_historical = torch.sum(attn_historical.unsqueeze(-1) * visit_states, dim=1)

        if not self.use_chronic_stream:
            z_chronic = torch.zeros_like(z_chronic)
            attn_chronic = torch.zeros_like(attn_chronic)
        if not self.use_acute_stream:
            z_acute = torch.zeros_like(z_acute)
            attn_acute = torch.zeros_like(attn_acute)
        if not self.use_historical_stream:
            z_historical = torch.zeros_like(z_historical)
            attn_historical = torch.zeros_like(attn_historical)

        has_any_note = (
            torch.zeros((bsz, 1), device=visit_states.device, dtype=visit_states.dtype)
            if has_any_note is None
            else has_any_note.to(device=visit_states.device, dtype=visit_states.dtype).view(bsz, 1)
        )
        target_like_density = (
            ((hist_features.abs().sum(dim=-1) > 0).float() * visit_mask.float()).sum(dim=-1, keepdim=True)
            / visit_mask.float().sum(dim=-1, keepdim=True).clamp_min(1.0)
        )
        # Do not feed hard_negative_candidate into the predictor. That tag is
        # label-derived and is only valid as training/evaluation supervision.
        gate_summary = torch.cat([time_summary, has_any_note, target_like_density], dim=-1)
        horizon_ids = torch.arange(self.num_horizons, device=visit_states.device)
        horizon_emb = self.horizon_embed(horizon_ids).unsqueeze(0).expand(bsz, -1, -1)

        base = torch.cat([z_chronic, z_acute, z_historical, base_state, gate_summary], dim=-1)
        base = base.unsqueeze(1).expand(-1, self.num_horizons, -1)
        gate_logits = self.gate(torch.cat([base, horizon_emb], dim=-1))
        stream_mask = self.stream_mask.to(device=gate_logits.device, dtype=gate_logits.dtype)
        gate_logits = gate_logits.masked_fill(stream_mask.view(1, 1, 3) <= 0, -1e9)
        alpha = torch.softmax(gate_logits, dim=-1)

        z_interval = (
            alpha[..., 0:1] * z_chronic.unsqueeze(1)
            + alpha[..., 1:2] * z_acute.unsqueeze(1)
            + alpha[..., 2:3] * z_historical.unsqueeze(1)
        )

        return {
            "z_chronic": z_chronic,
            "z_acute": z_acute,
            "z_historical": z_historical,
            "z_interval": z_interval,
            "stream_gate": alpha,
            "stream_gate_logits": gate_logits,
            "horizon_embedding": horizon_emb,
            "attention_chronic": attn_chronic,
            "attention_acute": attn_acute,
            "attention_historical": attn_historical,
            "chronic_seq": chronic_seq,
        }


class HACEDTemporallySeparatedEvidenceModule(nn.Module):
    """Two temporally disjoint evidence experts for HACED-TS.

    ``z_chronic`` is computed only from visits older than ``chronic_window_days``;
    ``z_acute`` is computed only from visits within ``acute_window_days``.  The
    default equal windows make the inputs disjoint.  This is deliberately unlike
    the legacy HACED chronic stream, which can attend to every visit.
    """

    def __init__(
        self,
        hidden_dim: int,
        num_horizons: int,
        dropout: float = 0.3,
        acute_window_days: float = 90.0,
        chronic_window_days: float = 90.0,
        expert_dropout_prob: float = 0.0,
        gate_hidden_dim: int | None = None,
    ):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.num_horizons = int(num_horizons)
        self.use_evidence_decomposition = True
        self.use_chronic_stream = True
        self.use_acute_stream = True
        self.use_historical_stream = False
        self.acute_window_days = float(acute_window_days)
        self.chronic_window_days = float(chronic_window_days)
        self.expert_dropout_prob = float(expert_dropout_prob)
        if self.acute_window_days <= 0:
            raise ValueError("acute_window_days must be positive for HACED-TS.")
        if self.chronic_window_days != self.acute_window_days:
            raise ValueError(
                "chronic_window_days must equal acute_window_days so HACED-TS assigns every valid visit to exactly one expert."
            )
        if not 0.0 <= self.expert_dropout_prob < 1.0:
            raise ValueError("expert_dropout_prob must be in [0, 1).")

        # The chronic expert only consumes the temporally remote sequence.  The
        # acute expert consumes recent residuals relative to a detached chronic
        # baseline, so acute losses cannot rewrite the remote baseline to leak
        # information into its representation.
        self.chronic_gru = nn.GRU(
            input_size=self.hidden_dim,
            hidden_size=self.hidden_dim,
            num_layers=1,
            batch_first=True,
        )
        self.chronic_attn = nn.Sequential(
            nn.Linear(self.hidden_dim + 1, self.hidden_dim),
            nn.Tanh(),
            nn.Linear(self.hidden_dim, 1),
        )
        self.baseline_proj = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.acute_gru = nn.GRU(
            input_size=self.hidden_dim,
            hidden_size=self.hidden_dim,
            num_layers=1,
            batch_first=True,
        )
        self.acute_attn = nn.Sequential(
            nn.Linear(self.hidden_dim + 1, self.hidden_dim),
            nn.Tanh(),
            nn.Linear(self.hidden_dim, 1),
        )
        self.horizon_embed = nn.Embedding(self.num_horizons, self.hidden_dim)
        gate_hidden = int(gate_hidden_dim or self.hidden_dim)
        self.gate = nn.Sequential(
            nn.Linear(self.hidden_dim * 3 + 2, gate_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(gate_hidden, 2),
        )
        self.register_buffer("stream_mask", torch.tensor([1.0, 1.0, 0.0], dtype=torch.float32))

    @staticmethod
    def _availability(mask: torch.Tensor) -> torch.Tensor:
        return mask.any(dim=-1, keepdim=True)

    def _apply_training_expert_dropout(
        self,
        alpha: torch.Tensor,
        chronic_available: torch.Tensor,
        acute_available: torch.Tensor,
    ) -> torch.Tensor:
        """Occasionally mask one available expert without imposing a gate prior."""
        if not self.training or self.expert_dropout_prob <= 0:
            return alpha
        batch_size = alpha.size(0)
        draw = torch.rand(batch_size, device=alpha.device)
        can_drop_chronic = chronic_available.squeeze(-1) & acute_available.squeeze(-1)
        can_drop_acute = chronic_available.squeeze(-1) & acute_available.squeeze(-1)
        drop_chronic = (draw < self.expert_dropout_prob / 2.0) & can_drop_chronic
        drop_acute = (
            (draw >= self.expert_dropout_prob / 2.0)
            & (draw < self.expert_dropout_prob)
            & can_drop_acute
        )
        keep = torch.stack([~drop_chronic, ~drop_acute], dim=-1).to(dtype=alpha.dtype)
        alpha = alpha * keep.unsqueeze(1)
        return alpha / alpha.sum(dim=-1, keepdim=True).clamp_min(1e-6)

    def forward(
        self,
        visit_states: torch.Tensor,
        base_state: torch.Tensor,
        visit_mask: torch.Tensor,
        recency_days: torch.Tensor,
        hist_features: torch.Tensor | None,
        target_embedding: torch.Tensor,
        hard_negative: torch.Tensor | None = None,
        has_any_note: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        del base_state, hist_features, target_embedding, hard_negative, has_any_note
        visit_mask = visit_mask.bool()
        batch_size, num_visits, _ = visit_states.shape
        recency_days = recency_days.to(device=visit_states.device, dtype=visit_states.dtype)

        acute_mask = visit_mask & (recency_days <= self.acute_window_days)
        chronic_mask = visit_mask & (recency_days > self.chronic_window_days)
        chronic_available = self._availability(chronic_mask)
        acute_available = self._availability(acute_mask)

        chronic_input = visit_states * chronic_mask.unsqueeze(-1).float()
        chronic_seq, _ = self.chronic_gru(chronic_input)
        chronic_seq = chronic_seq * chronic_mask.unsqueeze(-1).float()
        chronic_scores = self.chronic_attn(
            torch.cat([chronic_seq, torch.log1p(recency_days).unsqueeze(-1) / 10.0], dim=-1)
        ).squeeze(-1)
        attention_chronic = _masked_softmax(chronic_scores, chronic_mask)
        z_chronic = torch.sum(attention_chronic.unsqueeze(-1) * chronic_seq, dim=1)

        baseline = self.baseline_proj(z_chronic.detach()).unsqueeze(1)
        acute_residual = (visit_states - baseline) * acute_mask.unsqueeze(-1).float()
        acute_seq, _ = self.acute_gru(acute_residual)
        acute_seq = acute_seq * acute_mask.unsqueeze(-1).float()
        acute_scores = self.acute_attn(
            torch.cat([acute_seq, torch.log1p(recency_days).unsqueeze(-1) / 10.0], dim=-1)
        ).squeeze(-1)
        attention_acute = _masked_softmax(acute_scores, acute_mask)
        z_acute = torch.sum(attention_acute.unsqueeze(-1) * acute_seq, dim=1)

        horizon_ids = torch.arange(self.num_horizons, device=visit_states.device)
        horizon_embedding = self.horizon_embed(horizon_ids).unsqueeze(0).expand(batch_size, -1, -1)
        gate_context = torch.cat(
            [
                z_chronic.unsqueeze(1).expand(-1, self.num_horizons, -1),
                z_acute.unsqueeze(1).expand(-1, self.num_horizons, -1),
                horizon_embedding,
                chronic_available.float().unsqueeze(1).expand(-1, self.num_horizons, -1),
                acute_available.float().unsqueeze(1).expand(-1, self.num_horizons, -1),
            ],
            dim=-1,
        )
        gate_logits_two = self.gate(gate_context)
        available_two = torch.cat([chronic_available, acute_available], dim=-1)
        gate_logits_two = gate_logits_two.masked_fill(
            ~available_two.unsqueeze(1),
            -1e9,
        )
        alpha_two = torch.softmax(gate_logits_two, dim=-1)
        alpha_two = self._apply_training_expert_dropout(alpha_two, chronic_available, acute_available)

        stream_gate = visit_states.new_zeros((batch_size, self.num_horizons, 3))
        stream_gate[..., :2] = alpha_two
        stream_gate_logits = visit_states.new_full((batch_size, self.num_horizons, 3), -1e9)
        stream_gate_logits[..., :2] = gate_logits_two
        z_interval = (
            alpha_two[..., 0:1] * z_chronic.unsqueeze(1)
            + alpha_two[..., 1:2] * z_acute.unsqueeze(1)
        )
        return {
            "z_chronic": z_chronic,
            "z_acute": z_acute,
            "z_historical": torch.zeros_like(z_chronic),
            "z_interval": z_interval,
            "stream_gate": stream_gate,
            "stream_gate_logits": stream_gate_logits,
            "horizon_embedding": horizon_embedding,
            "attention_chronic": attention_chronic,
            "attention_acute": attention_acute,
            "attention_historical": torch.zeros_like(attention_chronic),
            "chronic_seq": chronic_seq,
            "acute_seq": acute_seq,
            "chronic_available": chronic_available.float(),
            "acute_available": acute_available.float(),
            "acute_mask": acute_mask,
            "chronic_mask": chronic_mask,
        }


class HACEDSurvCARERModel(nn.Module):
    def __init__(
        self,
        num_icd_codes: int,
        num_lab_items: int,
        demo_input_dim: int,
        num_classes: int,
        embed_dim: int = 64,
        hidden_dim: int = 256,
        dropout: float = 0.3,
        longformer_name: str = "yikuan8/Clinical-Longformer",
        use_notes: bool = True,
        max_visits: int = 50,
        freeze_reason_layers: int = 9,
        time_attn_dim: int = 64,
        transformer_heads: int = 4,
        transformer_layers: int = 1,
        use_rationale: bool = False,
        horizon_days: list[int] | None = None,
        prediction_head: str = "survival",
        hist_feature_dim: int = 6,
        use_evidence_decomposition: bool = True,
        use_chronic_stream: bool = True,
        use_acute_stream: bool = True,
        use_historical_stream: bool = True,
        note_contrastive_weight: float = 0.05,
        temporal_age_weight: float = 0.05,
        historical_cf_weight: float = 0.05,
        pair_ranking_weight: float = 0.05,
        gate_prior_weight: float = 0.01,
        decorrelation_weight: float = 0.01,
        smoothness_weight: float = 0.001,
        contrastive_temperature: float = 0.10,
        recent_window_days: float = 90.0,
        age_shift_days: float = 180.0,
        age_margin: float = 0.01,
        short_margin: float = 0.01,
        hist_neg_tau: float = 0.05,
        hist_inv_weight: float = 0.25,
        hist_pos_weight: float = 0.25,
        pair_margin: float = 0.02,
        pair_ranking_horizons: object = None,
        initial_hazard_bias: float = -8.0,
        pretrained_kwargs: dict | None = None,
        **_: object,
    ):
        super().__init__()
        pretrained_kwargs = pretrained_kwargs or {}
        self.use_notes = bool(use_notes)
        self.use_rationale = bool(use_rationale)
        if self.use_rationale:
            raise ValueError("HACED-Surv currently expects rationale.enabled=false.")
        self.num_classes = int(num_classes)
        self.hidden_dim = int(hidden_dim)
        self.prediction_head = str(prediction_head).strip().lower()
        if self.prediction_head not in {"survival", "bce"}:
            raise ValueError("prediction_head must be 'survival' or 'bce'.")
        self.horizon_days = list(horizon_days or [7, 30, 90, 180, 365])
        if len(self.horizon_days) != self.num_classes:
            raise ValueError(
                f"num_classes={self.num_classes} does not match horizon_days={self.horizon_days}"
            )
        self.hist_feature_dim = int(hist_feature_dim)
        self.use_evidence_decomposition = bool(use_evidence_decomposition)
        self.use_historical_stream = bool(use_historical_stream)
        self.note_contrastive_weight = float(note_contrastive_weight)
        self.temporal_age_weight = float(temporal_age_weight)
        self.historical_cf_weight = float(historical_cf_weight)
        self.pair_ranking_weight = float(pair_ranking_weight)
        self.gate_prior_weight = float(gate_prior_weight)
        self.decorrelation_weight = float(decorrelation_weight)
        self.smoothness_weight = float(smoothness_weight)
        self.contrastive_temperature = float(contrastive_temperature)
        self.recent_window_days = float(recent_window_days)
        self.age_shift_days = float(age_shift_days)
        self.age_margin = float(age_margin)
        self.short_margin = float(short_margin)
        self.hist_neg_tau = float(hist_neg_tau)
        self.hist_inv_weight = float(hist_inv_weight)
        self.hist_pos_weight = float(hist_pos_weight)
        self.pair_margin = float(pair_margin)
        self.pair_ranking_horizons = _parse_pair_ranking_horizons(
            pair_ranking_horizons,
            self.num_classes,
        )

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

        if self.use_notes:
            self.note_enc = ClinicalNoteEncoder(
                longformer_name,
                embed_dim,
                freeze=True,
                pretrained_kwargs=pretrained_kwargs,
            )
            note_hidden = self.note_enc.model.config.hidden_size
            self.note_attn_pool = _AttentionPooling(embed_dim, note_hidden, embed_dim)
            self.note_proj = nn.Sequential(
                nn.Linear(embed_dim, embed_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
            )
            self.note_contrast_proj = nn.Linear(embed_dim, hidden_dim)
        else:
            self.note_enc = None
            self.note_attn_pool = None
            self.note_proj = None
            self.note_contrast_proj = None

        self.visit_struct_proj = nn.Linear(embed_dim, hidden_dim)
        self.target_embedding = nn.Embedding(1, hidden_dim)
        self.evidence = HACEDSurvEvidenceModule(
            hidden_dim=hidden_dim,
            num_horizons=self.num_classes,
            hist_feature_dim=self.hist_feature_dim,
            dropout=dropout,
            use_evidence_decomposition=self.use_evidence_decomposition,
            use_chronic_stream=use_chronic_stream,
            use_acute_stream=use_acute_stream,
            use_historical_stream=use_historical_stream,
        )

        head_input_dim = hidden_dim * 6
        self.hazard_head = nn.Sequential(
            nn.Linear(head_input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )
        self.bce_head = nn.Sequential(
            nn.Linear(head_input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )
        # Inference-only intervention used by run_haced_functional_ablation.py.
        # It deliberately is not a parameter/buffer, so checkpoints trained before
        # this diagnostic remain fully compatible and ordinary training is unchanged.
        self.functional_ablation = "full"
        if isinstance(self.hazard_head[-1], nn.Linear):
            nn.init.constant_(self.hazard_head[-1].bias, float(initial_hazard_bias))

    def set_functional_ablation(self, variant: str = "full") -> None:
        """Select an inference-only evidence-stream intervention.

        ``zero_<stream>`` removes a stream twice: from its gated contribution to
        ``z_interval`` and from its direct skip connection to the prediction head.
        The learned gate is held fixed, rather than re-normalized, so this measures
        the contribution made by the original exp21 computation.
        """
        normalized = str(variant).strip().lower()
        aliases = {
            "none": "full",
            "baseline": "full",
            "ablate_acute": "zero_acute",
            "ablate_chronic": "zero_chronic",
            "ablate_historical": "zero_historical",
        }
        normalized = aliases.get(normalized, normalized)
        allowed = {"full", "zero_chronic", "zero_acute", "zero_historical"}
        if normalized not in allowed:
            raise ValueError(
                f"Unknown functional ablation '{variant}'. Expected one of {sorted(allowed)}."
            )
        self.functional_ablation = normalized

    def _apply_functional_ablation(self, evidence_out: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Apply the selected stream intervention after evidence extraction.

        This is intentionally applied after the evidence module has run. It is a
        test-time functional ablation of the trained checkpoint, not the existing
        retrained architectural ablation (exp29/exp30).
        """
        variant = self.functional_ablation
        if variant == "full":
            return evidence_out

        stream = variant.removeprefix("zero_")
        state_key = f"z_{stream}"
        attention_key = f"attention_{stream}"
        if state_key not in evidence_out:
            raise KeyError(f"Functional ablation expected '{state_key}' in evidence output.")

        ablated = dict(evidence_out)
        ablated[state_key] = torch.zeros_like(evidence_out[state_key])
        if attention_key in evidence_out:
            ablated[attention_key] = torch.zeros_like(evidence_out[attention_key])

        # Keep alpha fixed. Re-normalizing after zeroing a stream would answer a
        # different, counterfactual question in which the model is allowed to
        # redistribute the removed stream's gate mass.
        alpha = evidence_out["stream_gate"]
        ablated["z_interval"] = (
            alpha[..., 0:1] * ablated["z_chronic"].unsqueeze(1)
            + alpha[..., 1:2] * ablated["z_acute"].unsqueeze(1)
            + alpha[..., 2:3] * ablated["z_historical"].unsqueeze(1)
        )
        return ablated

    def _encode_visit_notes(self, note_ids: torch.Tensor, note_mask: torch.Tensor) -> torch.Tensor:
        bsz, num_visits, seq_len = note_ids.shape
        flat_ids = note_ids.reshape(bsz * num_visits, seq_len)
        flat_mask = note_mask.reshape(bsz * num_visits, seq_len)
        valid = flat_mask.sum(dim=-1) > 0
        note_hidden = torch.zeros(
            bsz * num_visits,
            seq_len,
            self.note_enc.model.config.hidden_size,
            device=note_ids.device,
            dtype=self.note_enc.model.embeddings.word_embeddings.weight.dtype,
        )
        if valid.any():
            with torch.no_grad():
                out = self.note_enc.model(input_ids=flat_ids[valid], attention_mask=flat_mask[valid])
            note_hidden[valid] = out.last_hidden_state
        return note_hidden.reshape(bsz, num_visits, seq_len, -1)

    def _head_inputs(self, evidence_out: dict[str, torch.Tensor], target_embedding: torch.Tensor) -> torch.Tensor:
        z_interval = evidence_out["z_interval"]
        bsz, num_horizons, _ = z_interval.shape
        z_c = evidence_out["z_chronic"].unsqueeze(1).expand(-1, num_horizons, -1)
        z_a = evidence_out["z_acute"].unsqueeze(1).expand(-1, num_horizons, -1)
        z_h = evidence_out["z_historical"].unsqueeze(1).expand(-1, num_horizons, -1)
        q = target_embedding.unsqueeze(1).expand(-1, num_horizons, -1)
        return torch.cat([z_interval, z_c, z_a, z_h, evidence_out["horizon_embedding"], q], dim=-1)

    def _predict_from_states(
        self,
        visit_states: torch.Tensor,
        base_state: torch.Tensor,
        visit_mask: torch.Tensor,
        recency_days: torch.Tensor,
        hist_features: torch.Tensor | None,
        target_embedding: torch.Tensor,
        hard_negative: torch.Tensor | None,
        has_any_note: torch.Tensor | None,
    ) -> dict[str, torch.Tensor]:
        evidence_out = self.evidence(
            visit_states=visit_states,
            base_state=base_state,
            visit_mask=visit_mask,
            recency_days=recency_days,
            hist_features=hist_features,
            target_embedding=target_embedding,
            hard_negative=hard_negative,
            has_any_note=has_any_note,
        )
        evidence_out = self._apply_functional_ablation(evidence_out)
        head_input = self._head_inputs(evidence_out, target_embedding)
        if self.prediction_head == "survival":
            eta = self.hazard_head(head_input).squeeze(-1)
            interval_hazard = F.softplus(eta).clamp_min(1e-8)
            cumulative_hazard, survival, risk = cumulative_risk_from_hazards(
                interval_hazard,
                self.horizon_days,
            )
            logits = logits_from_probabilities(risk)
        else:
            logits = self.bce_head(head_input).squeeze(-1)
            risk = torch.sigmoid(logits)
            interval_hazard = risk.new_zeros(risk.shape)
            cumulative_hazard = risk.new_zeros(risk.shape)
            survival = 1.0 - risk
        return {
            **evidence_out,
            "logits": logits,
            "probabilities": risk,
            "risk": risk,
            "interval_hazard": interval_hazard,
            "cumulative_hazard": cumulative_hazard,
            "survival": survival,
        }

    def _visit_note_contrastive_loss(
        self,
        structured_visit_states: torch.Tensor,
        note_ctx: torch.Tensor | None,
        note_mask: torch.Tensor | None,
        visit_mask: torch.Tensor,
    ) -> torch.Tensor:
        if note_ctx is None or note_mask is None or self.note_contrast_proj is None:
            return structured_visit_states.new_zeros(())
        note_present = (note_mask.sum(dim=-1) > 0) & visit_mask.bool()
        if int(note_present.sum().item()) < 2:
            return structured_visit_states.new_zeros(())
        visit_repr = self.visit_struct_proj(structured_visit_states)[note_present]
        note_repr = self.note_contrast_proj(note_ctx)[note_present]
        visit_repr = F.normalize(visit_repr, dim=-1)
        note_repr = F.normalize(note_repr, dim=-1)
        logits = visit_repr @ note_repr.t() / max(self.contrastive_temperature, 1e-6)
        targets = torch.arange(logits.size(0), device=logits.device)
        return F.cross_entropy(logits, targets)

    def _gate_prior_loss(self, gate_logits: torch.Tensor) -> torch.Tensor:
        if not self.use_evidence_decomposition:
            return gate_logits.new_zeros(())
        prior = gate_logits.new_tensor(
            [
                [0.20, 0.70, 0.10],
                [0.25, 0.65, 0.10],
                [0.40, 0.45, 0.15],
                [0.55, 0.30, 0.15],
                [0.65, 0.20, 0.15],
            ]
        )
        if prior.size(0) != gate_logits.size(1):
            prior = torch.ones((gate_logits.size(1), 3), device=gate_logits.device, dtype=gate_logits.dtype) / 3.0
        stream_mask = self.evidence.stream_mask.to(device=gate_logits.device, dtype=gate_logits.dtype)
        prior = prior[: gate_logits.size(1)].to(device=gate_logits.device, dtype=gate_logits.dtype) * stream_mask.view(1, 3)
        prior = prior / prior.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        log_probs = F.log_softmax(gate_logits, dim=-1)
        return F.kl_div(
            log_probs,
            prior.unsqueeze(0).expand_as(log_probs),
            reduction="none",
        ).sum(dim=-1).mean()

    def _decorrelation_loss(self, pred: dict[str, torch.Tensor]) -> torch.Tensor:
        if not self.use_evidence_decomposition:
            return pred["risk"].new_zeros(())
        states = []
        if self.evidence.use_chronic_stream:
            states.append(pred["z_chronic"])
        if self.evidence.use_acute_stream:
            states.append(pred["z_acute"])
        if self.evidence.use_historical_stream:
            states.append(pred["z_historical"])
        if len(states) < 2:
            return pred["risk"].new_zeros(())
        loss = pred["risk"].new_zeros(())
        count = 0
        for i in range(len(states)):
            for j in range(i + 1, len(states)):
                lhs = F.normalize(states[i], dim=-1)
                rhs = F.normalize(states[j], dim=-1)
                loss = loss + torch.square(torch.sum(lhs * rhs, dim=-1)).mean()
                count += 1
        return loss / max(count, 1)

    def _smoothness_loss(self, pred: dict[str, torch.Tensor], visit_mask: torch.Tensor) -> torch.Tensor:
        if not self.use_evidence_decomposition:
            return pred["risk"].new_zeros(())
        pair_mask = (visit_mask[:, 1:].bool() & visit_mask[:, :-1].bool()).float()
        streams = []
        if self.evidence.use_chronic_stream:
            streams.append(pred["attention_chronic"])
        if self.evidence.use_acute_stream:
            streams.append(pred["attention_acute"])
        if self.evidence.use_historical_stream:
            streams.append(pred["attention_historical"])
        if not streams:
            return pred["risk"].new_zeros(())
        denom = pair_mask.sum().clamp_min(1.0)
        loss = pred["risk"].new_zeros(())
        for attn in streams:
            loss = loss + (torch.abs(attn[:, 1:] - attn[:, :-1]) * pair_mask).sum() / denom
        return loss / float(len(streams))

    def _temporal_age_loss(
        self,
        base_pred: dict[str, torch.Tensor],
        aged_pred: dict[str, torch.Tensor],
        batch: dict,
    ) -> torch.Tensor:
        risk = base_pred["risk"]
        aged = aged_pred["risk"]
        delta = risk - aged
        if risk.size(1) < 2:
            return risk.new_zeros(())
        order = F.relu(self.age_margin - delta[:, 0] + delta[:, -1]).mean()
        targets = batch.get("targets")
        masks = batch.get("target_masks")
        recent = batch.get("recent_acute_indicator")
        if targets is None or masks is None or recent is None:
            return order
        h = min(1, risk.size(1) - 1)
        weight = recent.float().view(-1) * targets[:, h].float() * masks[:, h].float()
        if float(weight.sum().item()) <= 0:
            return order
        pos = (weight * F.relu(self.short_margin - delta[:, h])).sum() / weight.sum().clamp_min(1.0)
        return order + pos

    def _historical_counterfactual_loss(
        self,
        base_pred: dict[str, torch.Tensor],
        hist_mask_pred: dict[str, torch.Tensor],
        batch: dict,
    ) -> torch.Tensor:
        if not self.evidence.use_historical_stream:
            return base_pred["risk"].new_zeros(())
        risk = base_pred["risk"]
        masked_risk = hist_mask_pred["risk"]
        targets = batch.get("targets")
        masks = batch.get("target_masks")
        hard_negative = batch.get("hard_negative")
        if targets is None or masks is None or hard_negative is None:
            return risk.new_zeros(())
        hn = hard_negative.float().view(-1, 1)
        short_k = min(2, risk.size(1))
        observed_neg = masks[:, :short_k].float() * (1.0 - targets[:, :short_k].float()) * hn
        if float(observed_neg.sum().item()) > 0:
            neg = (observed_neg * torch.square(F.relu(risk[:, :short_k] - self.hist_neg_tau))).sum()
            neg = neg / observed_neg.sum().clamp_min(1.0)
        else:
            neg = risk.new_zeros(())
        inv = (hn * torch.abs(risk - masked_risk)).sum() / hn.sum().clamp_min(1.0)

        recent = batch.get("recent_acute_indicator")
        if recent is not None and risk.size(1) > 1:
            h = min(1, risk.size(1) - 1)
            pos_weight = recent.float().view(-1) * targets[:, h].float() * masks[:, h].float()
            if float(pos_weight.sum().item()) > 0:
                pos = (pos_weight * F.relu(self.short_margin - masked_risk[:, h])).sum()
                pos = pos / pos_weight.sum().clamp_min(1.0)
            else:
                pos = risk.new_zeros(())
        else:
            pos = risk.new_zeros(())
        return neg + self.hist_inv_weight * inv + self.hist_pos_weight * pos

    def _pair_ranking_loss(self, pred: dict[str, torch.Tensor], batch: dict) -> torch.Tensor:
        risk = pred["risk"]
        targets = batch.get("targets")
        masks = batch.get("target_masks")
        hard_negative = batch.get("hard_negative")
        if targets is None or masks is None or hard_negative is None:
            return risk.new_zeros(())
        losses = []
        for h in self.pair_ranking_horizons:
            if h >= risk.size(1):
                continue
            pos = (targets[:, h] > 0.5) & (masks[:, h] > 0.5)
            neg = (hard_negative.view(-1) > 0.5) & (targets[:, h] < 0.5) & (masks[:, h] > 0.5)
            if int(pos.sum().item()) == 0 or int(neg.sum().item()) == 0:
                continue
            pos_r = risk[pos, h].unsqueeze(1)
            neg_r = risk[neg, h].unsqueeze(0)
            losses.append(F.relu(self.pair_margin - pos_r + neg_r).mean())
        if not losses:
            return risk.new_zeros(())
        return torch.stack(losses).mean()

    def _compute_auxiliary_losses(
        self,
        base_pred: dict[str, torch.Tensor],
        structured_visit_states: torch.Tensor,
        note_ctx: torch.Tensor | None,
        note_mask: torch.Tensor | None,
        visit_fused: torch.Tensor,
        base_state: torch.Tensor,
        visit_mask: torch.Tensor,
        recency_days: torch.Tensor,
        aged_visit_fused: torch.Tensor | None,
        aged_base_state: torch.Tensor | None,
        aged_recency_days: torch.Tensor | None,
        hist_features: torch.Tensor | None,
        target_embedding: torch.Tensor,
        batch: dict,
    ) -> tuple[dict[str, torch.Tensor], dict[str, float]]:
        raw: dict[str, torch.Tensor] = {}
        weights: dict[str, float] = {}
        if self.note_contrastive_weight > 0:
            raw["note_contrastive"] = self._visit_note_contrastive_loss(
                structured_visit_states,
                note_ctx,
                note_mask,
                visit_mask,
            )
            weights["note_contrastive"] = self.note_contrastive_weight
        if self.gate_prior_weight > 0:
            raw["gate_prior"] = self._gate_prior_loss(base_pred["stream_gate_logits"])
            weights["gate_prior"] = self.gate_prior_weight
        if self.decorrelation_weight > 0:
            raw["stream_decorrelation"] = self._decorrelation_loss(base_pred)
            weights["stream_decorrelation"] = self.decorrelation_weight
        if self.smoothness_weight > 0:
            raw["attention_smoothness"] = self._smoothness_loss(base_pred, visit_mask)
            weights["attention_smoothness"] = self.smoothness_weight

        hard_negative = batch.get("hard_negative")
        has_any_note = batch.get("has_any_note")
        if self.temporal_age_weight > 0 and aged_visit_fused is not None and aged_base_state is not None and aged_recency_days is not None:
            aged_pred = self._predict_from_states(
                visit_states=aged_visit_fused,
                base_state=aged_base_state,
                visit_mask=visit_mask,
                recency_days=aged_recency_days,
                hist_features=hist_features,
                target_embedding=target_embedding,
                hard_negative=hard_negative,
                has_any_note=has_any_note,
            )
            raw["temporal_age"] = self._temporal_age_loss(base_pred, aged_pred, batch)
            weights["temporal_age"] = self.temporal_age_weight
        if self.historical_cf_weight > 0 and self.evidence.use_historical_stream:
            zero_hist = None if hist_features is None else torch.zeros_like(hist_features)
            hist_mask_pred = self._predict_from_states(
                visit_states=visit_fused,
                base_state=base_state,
                visit_mask=visit_mask,
                recency_days=recency_days,
                hist_features=zero_hist,
                target_embedding=target_embedding,
                hard_negative=hard_negative,
                has_any_note=has_any_note,
            )
            raw["historical_counterfactual"] = self._historical_counterfactual_loss(
                base_pred,
                hist_mask_pred,
                batch,
            )
            weights["historical_counterfactual"] = self.historical_cf_weight
        if self.pair_ranking_weight > 0:
            raw["hard_negative_pair"] = self._pair_ranking_loss(base_pred, batch)
            weights["hard_negative_pair"] = self.pair_ranking_weight
        return raw, weights

    def _encode_patient_state(
        self,
        batch: dict,
        time_intervals: torch.Tensor,
        note_hidden: torch.Tensor | None = None,
        return_explanations: bool = False,
    ) -> dict:
        struct_out = self.struct_enc(
            icd_seq=batch["icd_seq"],
            lab_seq=batch["lab_seq"],
            lab_mask=batch["lab_mask"],
            time_intervals=time_intervals,
            visit_mask=batch["visit_mask"],
            demo=batch["demo"],
        )
        visit_mask = batch["visit_mask"].bool()
        visit_states = struct_out["visit_states"]
        structured_visit_states = visit_states

        note_ctx = None
        note_attn = None
        if self.use_notes and "note_ids" in batch:
            if note_hidden is None:
                note_hidden = self._encode_visit_notes(batch["note_ids"], batch["note_mask"])
            if return_explanations:
                note_ctx, note_attn = self.note_attn_pool(
                    visit_states,
                    note_hidden,
                    batch["note_mask"],
                    return_weights=True,
                )
            else:
                note_ctx = self.note_attn_pool(visit_states, note_hidden, batch["note_mask"])
            visit_states = visit_states + self.note_proj(note_ctx)

        visit_fused = self.visit_struct_proj(visit_states)
        base_weights = struct_out["fused_attention"].unsqueeze(-1) * visit_mask.unsqueeze(-1).float()
        base_state = torch.sum(visit_fused * base_weights, dim=1)
        return {
            "struct_out": struct_out,
            "visit_states": visit_states,
            "structured_visit_states": structured_visit_states,
            "visit_fused": visit_fused,
            "base_state": base_state,
            "note_ctx": note_ctx,
            "note_attn": note_attn,
            "note_hidden": note_hidden,
        }

    def forward(self, batch: dict, return_explanations: bool = False) -> dict:
        visit_mask = batch["visit_mask"].bool()
        encoded = self._encode_patient_state(
            batch=batch,
            time_intervals=batch["time_intervals"],
            note_hidden=None,
            return_explanations=return_explanations,
        )
        visit_states = encoded["visit_states"]
        structured_visit_states = encoded["structured_visit_states"]
        visit_fused = encoded["visit_fused"]
        base_state = encoded["base_state"]
        note_ctx = encoded["note_ctx"]
        note_attn = encoded["note_attn"]
        note_hidden = encoded["note_hidden"]

        bsz = visit_fused.size(0)
        target_ids = torch.zeros((bsz,), dtype=torch.long, device=visit_fused.device)
        target_embedding = self.target_embedding(target_ids)
        recency_days = batch["time_intervals"].squeeze(-1)
        hist_features = batch.get("target_like_features")
        hard_negative = batch.get("hard_negative")
        has_any_note = batch.get("has_any_note")

        pred = self._predict_from_states(
            visit_states=visit_fused,
            base_state=base_state,
            visit_mask=visit_mask,
            recency_days=recency_days,
            hist_features=hist_features,
            target_embedding=target_embedding,
            hard_negative=hard_negative,
            has_any_note=has_any_note,
        )

        aged_visit_fused = None
        aged_base_state = None
        aged_recency_days = None
        if self.temporal_age_weight > 0:
            recent = (recency_days <= self.recent_window_days) & visit_mask
            aged_time_intervals = batch["time_intervals"] + recent.float().unsqueeze(-1) * self.age_shift_days
            aged_encoded = self._encode_patient_state(
                batch=batch,
                time_intervals=aged_time_intervals,
                note_hidden=note_hidden,
                return_explanations=False,
            )
            aged_visit_fused = aged_encoded["visit_fused"]
            aged_base_state = aged_encoded["base_state"]
            aged_recency_days = aged_time_intervals.squeeze(-1)

        raw_aux, aux_weights = self._compute_auxiliary_losses(
            base_pred=pred,
            structured_visit_states=structured_visit_states,
            note_ctx=note_ctx,
            note_mask=batch.get("note_mask"),
            visit_fused=visit_fused,
            base_state=base_state,
            visit_mask=visit_mask,
            recency_days=recency_days,
            aged_visit_fused=aged_visit_fused,
            aged_base_state=aged_base_state,
            aged_recency_days=aged_recency_days,
            hist_features=hist_features,
            target_embedding=target_embedding,
            batch=batch,
        )

        out = {
            "logits": pred["logits"],
            "probabilities": pred["probabilities"],
            "risk": pred["risk"],
            "interval_hazard": pred["interval_hazard"],
            "cumulative_hazard": pred["cumulative_hazard"],
            "survival": pred["survival"],
            "stream_gate": pred["stream_gate"],
            "stream_gate_logits": pred["stream_gate_logits"],
            "z_e": pred["z_interval"].mean(dim=1),
            "z_r": pred["z_interval"].mean(dim=1),
            "z_chronic": pred["z_chronic"],
            "z_acute": pred["z_acute"],
            "z_historical": pred["z_historical"],
            "z_interval": pred["z_interval"],
            "attention_chronic": pred["attention_chronic"],
            "attention_acute": pred["attention_acute"],
            "attention_historical": pred["attention_historical"],
            "visit_attention_global": pred["attention_chronic"],
            "visit_attention_local": pred["attention_acute"],
            "visit_attention_fused": (
                pred["stream_gate"][:, :, 0:1] * pred["attention_chronic"].unsqueeze(1)
                + pred["stream_gate"][:, :, 1:2] * pred["attention_acute"].unsqueeze(1)
                + pred["stream_gate"][:, :, 2:3] * pred["attention_historical"].unsqueeze(1)
            ),
            "visit_attention_gate": pred["stream_gate"].mean(dim=1),
            "aux_loss_terms": raw_aux,
            "aux_loss_weights": aux_weights,
        }
        if return_explanations:
            out["visit_states"] = visit_states
            out["visit_fused"] = visit_fused
            if note_attn is not None:
                out["note_attention"] = note_attn
        return out


class HACEDTemporallySeparatedCARERModel(HACEDSurvCARERModel):
    """HACED-TS: temporally separated experts with a faithful output mixture.

    The legacy HACED head concatenates interval, chronic, and acute states, which
    lets a stream bypass the gate.  HACED-TS predicts solely from the convex
    mixture of its chronic and acute expert outputs; the gate is therefore an
    actual contribution weight rather than an explanatory side channel.
    """

    def __init__(
        self,
        *args,
        acute_window_days: float = 90.0,
        chronic_window_days: float = 90.0,
        expert_dropout_prob: float = 0.0,
        gate_hidden_dim: int | None = None,
        **kwargs,
    ):
        # HACED-TS always has exactly two active experts.  Explicitly override
        # legacy flags so a config cannot silently re-enable historical evidence
        # or a gate-prior loss.
        kwargs["use_evidence_decomposition"] = True
        kwargs["use_chronic_stream"] = True
        kwargs["use_acute_stream"] = True
        kwargs["use_historical_stream"] = False
        kwargs["gate_prior_weight"] = 0.0
        super().__init__(*args, **kwargs)
        self.evidence = HACEDTemporallySeparatedEvidenceModule(
            hidden_dim=self.hidden_dim,
            num_horizons=self.num_classes,
            dropout=float(kwargs.get("dropout", 0.3)),
            acute_window_days=acute_window_days,
            chronic_window_days=chronic_window_days,
            expert_dropout_prob=expert_dropout_prob,
            gate_hidden_dim=gate_hidden_dim,
        )
        self.acute_window_days = float(acute_window_days)
        self.chronic_window_days = float(chronic_window_days)
        self.expert_dropout_prob = float(expert_dropout_prob)

        # No z_chronic/z_acute skip connection is retained.  Each expert gets
        # only its own temporally separated state plus the horizon query.
        expert_input_dim = self.hidden_dim * 2
        self.chronic_expert_head = nn.Sequential(
            nn.Linear(expert_input_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Dropout(float(kwargs.get("dropout", 0.3))),
            nn.Linear(self.hidden_dim, 1),
        )
        self.acute_expert_head = nn.Sequential(
            nn.Linear(expert_input_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Dropout(float(kwargs.get("dropout", 0.3))),
            nn.Linear(self.hidden_dim, 1),
        )
        # These legacy heads are intentionally removed from the module/state
        # dict; HACED-TS has no direct representation-to-output bypass.
        del self.hazard_head
        del self.bce_head

    def _gate_prior_loss(self, gate_logits: torch.Tensor) -> torch.Tensor:
        """HACED-TS never uses a hand-specified horizon-to-gate target."""
        return gate_logits.new_zeros(())

    def _expert_inputs(self, state: torch.Tensor, horizon_embedding: torch.Tensor) -> torch.Tensor:
        batch_size, num_horizons, _ = horizon_embedding.shape
        expanded_state = state.unsqueeze(1).expand(-1, num_horizons, -1)
        return torch.cat([expanded_state, horizon_embedding], dim=-1)

    def _predict_from_states(
        self,
        visit_states: torch.Tensor,
        base_state: torch.Tensor,
        visit_mask: torch.Tensor,
        recency_days: torch.Tensor,
        hist_features: torch.Tensor | None,
        target_embedding: torch.Tensor,
        hard_negative: torch.Tensor | None,
        has_any_note: torch.Tensor | None,
    ) -> dict[str, torch.Tensor]:
        evidence_out = self.evidence(
            visit_states=visit_states,
            base_state=base_state,
            visit_mask=visit_mask,
            recency_days=recency_days,
            hist_features=hist_features,
            target_embedding=target_embedding,
            hard_negative=hard_negative,
            has_any_note=has_any_note,
        )
        chronic_score = self.chronic_expert_head(
            self._expert_inputs(evidence_out["z_chronic"], evidence_out["horizon_embedding"])
        ).squeeze(-1)
        acute_score = self.acute_expert_head(
            self._expert_inputs(evidence_out["z_acute"], evidence_out["horizon_embedding"])
        ).squeeze(-1)
        chronic_weight = evidence_out["stream_gate"][..., 0]
        acute_weight = evidence_out["stream_gate"][..., 1]

        if self.prediction_head == "survival":
            chronic_hazard = F.softplus(chronic_score).clamp_min(1e-8)
            acute_hazard = F.softplus(acute_score).clamp_min(1e-8)
            interval_hazard = chronic_weight * chronic_hazard + acute_weight * acute_hazard
            cumulative_hazard, survival, risk = cumulative_risk_from_hazards(
                interval_hazard,
                self.horizon_days,
            )
            logits = logits_from_probabilities(risk)
            chronic_probability = 1.0 - torch.exp(
                -(chronic_hazard * self._interval_durations(chronic_hazard))
            )
            acute_probability = 1.0 - torch.exp(
                -(acute_hazard * self._interval_durations(acute_hazard))
            )
        else:
            # Convex mixing happens at the logit level.  No branch state enters
            # a downstream head, so removing an expert has its literal effect on
            # the final prediction.
            logits = chronic_weight * chronic_score + acute_weight * acute_score
            risk = torch.sigmoid(logits)
            interval_hazard = risk.new_zeros(risk.shape)
            cumulative_hazard = risk.new_zeros(risk.shape)
            survival = 1.0 - risk
            chronic_probability = torch.sigmoid(chronic_score)
            acute_probability = torch.sigmoid(acute_score)
            chronic_hazard = interval_hazard
            acute_hazard = interval_hazard
        return {
            **evidence_out,
            "logits": logits,
            "probabilities": risk,
            "risk": risk,
            "interval_hazard": interval_hazard,
            "cumulative_hazard": cumulative_hazard,
            "survival": survival,
            "chronic_expert_score": chronic_score,
            "acute_expert_score": acute_score,
            "chronic_expert_probability": chronic_probability,
            "acute_expert_probability": acute_probability,
            "chronic_expert_hazard": chronic_hazard,
            "acute_expert_hazard": acute_hazard,
        }

    def _interval_durations(self, reference: torch.Tensor) -> torch.Tensor:
        bounds = reference.new_tensor([0.0, *[float(day) for day in self.horizon_days]])
        return (bounds[1:] - bounds[:-1]).unsqueeze(0)
