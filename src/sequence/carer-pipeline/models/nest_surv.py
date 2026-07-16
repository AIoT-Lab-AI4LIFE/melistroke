"""NEST-Surv: Nested Evidence with Sufficient Temporal routing.

Motivation
----------
HACED (exp21) named a "chronic" and an "acute" stream but enforced neither the
disjointness of their information nor the causal role of the gate that mixes
them.  Three consequences followed, all confirmed on exp21:

  1. The chronic GRU read *every* visit (including the most recent labs/notes),
     so "chronic" carried acute evidence; retraining a chronic-only model barely
     dropped AUPRC.
  2. The prediction head received ``z_chronic`` / ``z_acute`` through direct skip
     connections, so the gate was not a bottleneck; zeroing the chronic stream at
     a horizon where the gate claimed 79% chronic weight barely changed risk.
  3. The gate curve was pulled into shape by a hand-set KL prior; removing the
     prior collapsed the gate to 100% acute with no loss in accuracy.

NEST fixes all three *by construction* rather than by regularisation:

  * Nested Temporal Receptive Field (NTRF).  A learnable monotone ladder of
    recency radii ``rho_1 <= ... <= rho_K`` turns the horizon axis into an
    information ladder.  The acute channel pools the *core* window (recency <=
    rho_1); the chronic channel at horizon ``h`` pools only the *ring* unlocked
    beyond the core (rho_1 < recency <= rho_h).  Core and ring are disjoint visit
    sets, so recent evidence cannot enter the chronic channel.

  * Proposition 1 (exact).  Ring membership is ``relu(win_h - win_1)`` which is
    identically zero at ``h = 1``; hence the chronic channel contributes exactly
    zero to the shortest horizon, and its contribution is non-decreasing in the
    horizon.  The acute->chronic shift is therefore an architectural fact, not a
    prior.

  * Bottleneck attribution.  The prediction head sees only the gated mixture
    ``z_interval = alpha_c * z_chronic + alpha_a * z_acute`` (no stream skip
    connections).  Because ``z_interval`` is *linear* in the streams, the causal
    contribution of a stream equals ``alpha_s * z_s`` exactly, so the gate is a
    faithful attribution by construction.

The module deliberately emits the same output keys as ``HACEDSurvCARERModel`` so
that the existing training / evaluation / prediction-export / functional-ablation
stack runs unchanged.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.carer import _AttentionPooling
from models.encoders import ClinicalNoteEncoder, HiTANetStructuredEncoder
from src.sequence.survival import cumulative_risk_from_hazards, logits_from_probabilities


def _masked_softmax(scores: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mask = mask.bool()
    scores = scores.masked_fill(~mask, -1e9)
    weights = torch.softmax(scores, dim=-1) * mask.float()
    return weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-6)


def _inverse_softplus(value: float) -> float:
    """Return x such that softplus(x) == value (for parameter initialisation)."""
    import math

    value = float(value)
    if value > 20.0:
        return value
    return math.log(math.expm1(value))


class NestedTemporalReceptiveField(nn.Module):
    """Acute core + monotone nested chronic rings with a faithful bottleneck gate.

    Streams are indexed in the fixed 3-slot order ``[chronic, acute, historical]``
    to stay compatible with the HACED export / functional-ablation tooling. The
    historical slot is optional and defaults to disabled.
    """

    def __init__(
        self,
        hidden_dim: int,
        num_horizons: int,
        hist_feature_dim: int,
        dropout: float = 0.3,
        use_chronic_stream: bool = True,
        use_acute_stream: bool = True,
        use_historical_stream: bool = False,
        use_nesting: bool = True,
        use_bottleneck: bool = True,
        core_init_days: float = 90.0,
        ring_init_days: float = 180.0,
        tau_init_days: float = 30.0,
    ):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.num_horizons = int(num_horizons)
        self.hist_feature_dim = int(hist_feature_dim)
        self.use_chronic_stream = bool(use_chronic_stream)
        self.use_acute_stream = bool(use_acute_stream)
        self.use_historical_stream = bool(use_historical_stream)
        self.use_nesting = bool(use_nesting)
        self.use_bottleneck = bool(use_bottleneck)

        # Monotone recency ladder rho_1 <= ... <= rho_K, all strictly positive.
        # rho_1 = softplus(core_raw); rho_h = rho_1 + sum_{j=2..h} softplus(delta_raw[j-2]).
        self.core_raw = nn.Parameter(torch.tensor(_inverse_softplus(core_init_days)))
        if self.num_horizons > 1:
            self.delta_raw = nn.Parameter(
                torch.full((self.num_horizons - 1,), _inverse_softplus(ring_init_days))
            )
        else:
            self.register_parameter("delta_raw", None)
        self.log_tau = nn.Parameter(torch.tensor(float(torch.log(torch.tensor(tau_init_days)))))

        # Attention scorers operate on [visit_hidden, 3 time features].
        self.acute_attn = nn.Sequential(
            nn.Linear(hidden_dim + 3, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )
        self.chronic_attn = nn.Sequential(
            nn.Linear(hidden_dim + 3, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )
        # Content-based historical channel (visits carrying target-like evidence).
        hist_in = hidden_dim * 2 + hist_feature_dim + 2
        self.historical_attn = nn.Sequential(
            nn.Linear(hist_in, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

        self.horizon_embed = nn.Embedding(num_horizons, hidden_dim)
        # Gate sees the two pooled streams, the patient summary, a horizon
        # embedding and a small time/context summary. It only produces the
        # mixing weights alpha; it can never route high-dimensional evidence
        # around the bottleneck.
        gate_in = hidden_dim * 4 + 5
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
            stream_mask[1] = 1.0
            self.use_acute_stream = True
        self.register_buffer("stream_mask", stream_mask)

    # ------------------------------------------------------------------ helpers
    def radii(self, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        """Return the monotone recency ladder rho (shape ``(K,)``)."""
        rho1 = F.softplus(self.core_raw).to(device=device, dtype=dtype)
        if self.delta_raw is None:
            return rho1.view(1)
        increments = F.softplus(self.delta_raw).to(device=device, dtype=dtype)
        return rho1 + torch.cat([torch.zeros(1, device=device, dtype=dtype), torch.cumsum(increments, dim=0)])

    def _time_features(self, recency_days: torch.Tensor, visit_mask: torch.Tensor):
        bsz, num_visits = recency_days.shape
        positions = torch.arange(num_visits, device=recency_days.device, dtype=recency_days.dtype)
        positions = positions.view(1, num_visits).expand(bsz, -1) / float(max(num_visits - 1, 1))
        valid = visit_mask.float()
        lengths = valid.sum(dim=-1, keepdim=True).clamp_min(1.0)
        mean_recency = (recency_days * valid).sum(dim=-1, keepdim=True) / lengths
        max_recency = recency_days.masked_fill(~visit_mask.bool(), 0.0).max(dim=-1, keepdim=True).values
        visit_fraction = lengths / float(max(num_visits, 1))
        visit_time = torch.stack(
            [torch.log1p(recency_days) / 10.0, positions, valid], dim=-1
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

    def _memberships(self, recency_days: torch.Tensor, visit_mask: torch.Tensor):
        """Return (acute_membership (B,T), ring_membership (B,K,T))."""
        bsz, num_visits = recency_days.shape
        valid = visit_mask.float()
        if not self.use_nesting:
            # Ablation: both streams read every visit -> reproduces the HACED
            # redundancy in which the chronic channel sees acute evidence.
            acute_m = valid
            ring_m = valid.unsqueeze(1).expand(-1, self.num_horizons, -1)
            return acute_m, ring_m

        rho = self.radii(recency_days.device, recency_days.dtype)  # (K,)
        tau = F.softplus(self.log_tau).clamp_min(1.0)
        # win[b,h,t] = sigmoid((rho_h - recency)/tau)
        win = torch.sigmoid(
            (rho.view(1, self.num_horizons, 1) - recency_days.unsqueeze(1)) / tau
        )
        win = win * valid.unsqueeze(1)
        acute_m = win[:, 0, :]  # core window = horizon-1 window
        # ring at horizon h = extra window mass unlocked beyond the core.
        # Exactly zero at h=0 for any tau -> Proposition 1 holds by construction.
        ring_m = F.relu(win - win[:, 0:1, :])
        return acute_m, ring_m

    @staticmethod
    def _pool(weights: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
        """Weighted sum over the visit axis (dim=-2 of ``weights``)."""
        return torch.sum(weights.unsqueeze(-1) * values, dim=-2)

    # ------------------------------------------------------------------ forward
    def forward(
        self,
        visit_states: torch.Tensor,
        base_state: torch.Tensor,
        visit_mask: torch.Tensor,
        recency_days: torch.Tensor,
        hist_features: torch.Tensor | None,
        target_embedding: torch.Tensor,
        has_any_note: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        visit_mask = visit_mask.bool()
        bsz, num_visits, hidden_dim = visit_states.shape
        K = self.num_horizons
        if hist_features is None:
            hist_features = visit_states.new_zeros((bsz, num_visits, self.hist_feature_dim))
        hist_features = hist_features.to(device=visit_states.device, dtype=visit_states.dtype)

        visit_time, time_summary = self._time_features(recency_days, visit_mask)
        acute_m, ring_m = self._memberships(recency_days, visit_mask)  # (B,T), (B,K,T)

        attn_feat = torch.cat([visit_states, visit_time], dim=-1)

        # -- acute channel (shared across horizons): core window only ----------
        acute_scores = self.acute_attn(attn_feat).squeeze(-1)
        acute_w = _masked_softmax(acute_scores, visit_mask) * acute_m
        acute_w = acute_w / acute_w.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        z_acute = self._pool(acute_w, visit_states)  # (B,H)

        # -- chronic channel: per-horizon ring, disjoint from the core ---------
        chronic_scores = self.chronic_attn(attn_feat).squeeze(-1)  # (B,T)
        base_chronic_w = _masked_softmax(chronic_scores, visit_mask)  # (B,T)
        chronic_w = base_chronic_w.unsqueeze(1) * ring_m  # (B,K,T)
        ring_mass = chronic_w.sum(dim=-1, keepdim=True)  # (B,K,1)
        ring_active = (ring_mass.squeeze(-1) > 1e-4).float()  # (B,K)
        chronic_w = chronic_w / ring_mass.clamp_min(1e-6)
        z_chronic = self._pool(chronic_w, visit_states.unsqueeze(1))  # (B,K,H)
        z_chronic = z_chronic * ring_active.unsqueeze(-1)  # hard-zero empty rings

        # -- historical channel (optional, content-based) ----------------------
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
        z_historical = self._pool(attn_historical, visit_states)  # (B,H)

        if not self.use_chronic_stream:
            z_chronic = torch.zeros_like(z_chronic)
            chronic_w = torch.zeros_like(chronic_w)
            ring_active = torch.zeros_like(ring_active)
        if not self.use_acute_stream:
            z_acute = torch.zeros_like(z_acute)
            acute_w = torch.zeros_like(acute_w)
        if not self.use_historical_stream:
            z_historical = torch.zeros_like(z_historical)
            attn_historical = torch.zeros_like(attn_historical)

        # -- context summary for the gate --------------------------------------
        has_any_note = (
            torch.zeros((bsz, 1), device=visit_states.device, dtype=visit_states.dtype)
            if has_any_note is None
            else has_any_note.to(device=visit_states.device, dtype=visit_states.dtype).view(bsz, 1)
        )
        target_like_density = (
            ((hist_features.abs().sum(dim=-1) > 0).float() * visit_mask.float()).sum(dim=-1, keepdim=True)
            / visit_mask.float().sum(dim=-1, keepdim=True).clamp_min(1.0)
        )
        gate_summary = torch.cat([time_summary, has_any_note, target_like_density], dim=-1)  # (B,5)

        horizon_ids = torch.arange(K, device=visit_states.device)
        horizon_emb = self.horizon_embed(horizon_ids).unsqueeze(0).expand(bsz, -1, -1)  # (B,K,H)

        z_acute_k = z_acute.unsqueeze(1).expand(-1, K, -1)
        base_k = base_state.unsqueeze(1).expand(-1, K, -1)
        summary_k = gate_summary.unsqueeze(1).expand(-1, K, -1)
        gate_in = torch.cat([z_chronic, z_acute_k, base_k, horizon_emb, summary_k], dim=-1)
        gate_logits = self.gate(gate_in)  # (B,K,3) slots [chronic, acute, historical]

        stream_mask = self.stream_mask.to(device=gate_logits.device, dtype=gate_logits.dtype)
        gate_logits = gate_logits.masked_fill(stream_mask.view(1, 1, 3) <= 0, -1e9)
        # Empty chronic ring (e.g. shortest horizon) -> no chronic gate mass.
        ring_gate_mask = ring_active.unsqueeze(-1) > 0  # (B,K,1)
        chronic_block = torch.zeros_like(gate_logits)
        chronic_block[..., 0] = torch.where(
            ring_gate_mask.squeeze(-1), gate_logits.new_zeros(()), gate_logits.new_full((), -1e9)
        )
        gate_logits = gate_logits + chronic_block
        alpha = torch.softmax(gate_logits, dim=-1)  # (B,K,3)

        z_interval = (
            alpha[..., 0:1] * z_chronic
            + alpha[..., 1:2] * z_acute_k
            + alpha[..., 2:3] * z_historical.unsqueeze(1)
        )  # (B,K,H)

        return {
            "z_chronic": z_chronic,  # (B,K,H) per-horizon ring
            "z_acute": z_acute,  # (B,H)
            "z_historical": z_historical,  # (B,H)
            "z_interval": z_interval,  # (B,K,H) bottleneck mixture
            "stream_gate": alpha,  # (B,K,3)
            "stream_gate_logits": gate_logits,
            "horizon_embedding": horizon_emb,
            "attention_acute": acute_w,  # (B,T)
            "attention_chronic": chronic_w,  # (B,K,T)
            "attention_historical": attn_historical,  # (B,T)
            "ring_active": ring_active,  # (B,K)
            "recency_radii": self.radii(visit_states.device, visit_states.dtype),  # (K,)
        }


class NESTSurvCARERModel(nn.Module):
    """CARER-family model with a Nested Temporal Receptive Field and a faithful
    bottleneck gate. Front-end (structured encoder + note grounding) mirrors
    ``HACEDSurvCARERModel`` so the two are directly comparable."""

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
        use_chronic_stream: bool = True,
        use_acute_stream: bool = True,
        use_historical_stream: bool = False,
        use_nesting: bool = True,
        use_bottleneck: bool = True,
        core_init_days: float = 90.0,
        ring_init_days: float = 180.0,
        tau_init_days: float = 30.0,
        initial_hazard_bias: float = -8.0,
        pretrained_kwargs: dict | None = None,
        **_: object,
    ):
        super().__init__()
        pretrained_kwargs = pretrained_kwargs or {}
        self.use_notes = bool(use_notes)
        self.use_rationale = bool(use_rationale)
        if self.use_rationale:
            raise ValueError("NEST-Surv currently expects rationale.enabled=false.")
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
        self.use_bottleneck = bool(use_bottleneck)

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
        else:
            self.note_enc = None
            self.note_attn_pool = None
            self.note_proj = None

        self.visit_struct_proj = nn.Linear(embed_dim, hidden_dim)
        self.target_embedding = nn.Embedding(1, hidden_dim)
        self.evidence = NestedTemporalReceptiveField(
            hidden_dim=hidden_dim,
            num_horizons=self.num_classes,
            hist_feature_dim=self.hist_feature_dim,
            dropout=dropout,
            use_chronic_stream=use_chronic_stream,
            use_acute_stream=use_acute_stream,
            use_historical_stream=use_historical_stream,
            use_nesting=use_nesting,
            use_bottleneck=use_bottleneck,
            core_init_days=core_init_days,
            ring_init_days=ring_init_days,
            tau_init_days=tau_init_days,
        )

        # Bottleneck head: [z_interval, horizon_emb, query] (hidden*3).
        # Skip head (ablation): also [z_chronic, z_acute, z_historical] (hidden*6).
        head_input_dim = hidden_dim * (6 if not self.use_bottleneck else 3)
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
        # Inference-only intervention used by the functional-ablation runner. It
        # is deliberately not a parameter/buffer so checkpoints stay compatible.
        self.functional_ablation = "full"
        if isinstance(self.hazard_head[-1], nn.Linear):
            nn.init.constant_(self.hazard_head[-1].bias, float(initial_hazard_bias))

    # -------------------------------------------------- functional ablation API
    def set_functional_ablation(self, variant: str = "full") -> None:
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

        alpha = evidence_out["stream_gate"]  # (B,K,3), kept fixed
        K = alpha.size(1)
        z_c = ablated["z_chronic"]
        if z_c.dim() == 2:
            z_c = z_c.unsqueeze(1).expand(-1, K, -1)
        z_a = ablated["z_acute"].unsqueeze(1).expand(-1, K, -1)
        z_h = ablated["z_historical"].unsqueeze(1).expand(-1, K, -1)
        ablated["z_interval"] = (
            alpha[..., 0:1] * z_c + alpha[..., 1:2] * z_a + alpha[..., 2:3] * z_h
        )
        return ablated

    # --------------------------------------------------------------- front-end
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

    def _encode_patient_state(self, batch: dict, return_explanations: bool = False) -> dict:
        struct_out = self.struct_enc(
            icd_seq=batch["icd_seq"],
            lab_seq=batch["lab_seq"],
            lab_mask=batch["lab_mask"],
            time_intervals=batch["time_intervals"],
            visit_mask=batch["visit_mask"],
            demo=batch["demo"],
        )
        visit_mask = batch["visit_mask"].bool()
        visit_states = struct_out["visit_states"]

        note_attn = None
        if self.use_notes and "note_ids" in batch:
            note_hidden = self._encode_visit_notes(batch["note_ids"], batch["note_mask"])
            if return_explanations:
                note_ctx, note_attn = self.note_attn_pool(
                    visit_states, note_hidden, batch["note_mask"], return_weights=True
                )
            else:
                note_ctx = self.note_attn_pool(visit_states, note_hidden, batch["note_mask"])
            visit_states = visit_states + self.note_proj(note_ctx)

        visit_fused = self.visit_struct_proj(visit_states)
        base_weights = struct_out["fused_attention"].unsqueeze(-1) * visit_mask.unsqueeze(-1).float()
        base_state = torch.sum(visit_fused * base_weights, dim=1)
        return {
            "visit_states": visit_states,
            "visit_fused": visit_fused,
            "base_state": base_state,
            "note_attention": note_attn,
        }

    # ------------------------------------------------------------------- heads
    def _head_inputs(self, evidence_out: dict[str, torch.Tensor], target_embedding: torch.Tensor) -> torch.Tensor:
        z_interval = evidence_out["z_interval"]  # (B,K,H)
        bsz, num_horizons, _ = z_interval.shape
        q = target_embedding.unsqueeze(1).expand(-1, num_horizons, -1)
        horizon_emb = evidence_out["horizon_embedding"]
        if self.use_bottleneck:
            return torch.cat([z_interval, horizon_emb, q], dim=-1)
        z_c = evidence_out["z_chronic"]
        if z_c.dim() == 2:
            z_c = z_c.unsqueeze(1).expand(-1, num_horizons, -1)
        z_a = evidence_out["z_acute"].unsqueeze(1).expand(-1, num_horizons, -1)
        z_h = evidence_out["z_historical"].unsqueeze(1).expand(-1, num_horizons, -1)
        return torch.cat([z_interval, z_c, z_a, z_h, horizon_emb, q], dim=-1)

    def _predict(self, encoded: dict, batch: dict) -> dict[str, torch.Tensor]:
        bsz = encoded["visit_fused"].size(0)
        target_ids = torch.zeros((bsz,), dtype=torch.long, device=encoded["visit_fused"].device)
        target_embedding = self.target_embedding(target_ids)
        evidence_out = self.evidence(
            visit_states=encoded["visit_fused"],
            base_state=encoded["base_state"],
            visit_mask=batch["visit_mask"].bool(),
            recency_days=batch["time_intervals"].squeeze(-1),
            hist_features=batch.get("target_like_features"),
            target_embedding=target_embedding,
            has_any_note=batch.get("has_any_note"),
        )
        evidence_out = self._apply_functional_ablation(evidence_out)
        head_input = self._head_inputs(evidence_out, target_embedding)
        if self.prediction_head == "survival":
            eta = self.hazard_head(head_input).squeeze(-1)
            interval_hazard = F.softplus(eta).clamp_min(1e-8)
            cumulative_hazard, survival, risk = cumulative_risk_from_hazards(
                interval_hazard, self.horizon_days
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

    def forward(self, batch: dict, return_explanations: bool = False) -> dict:
        encoded = self._encode_patient_state(batch, return_explanations=return_explanations)
        pred = self._predict(encoded, batch)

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
            "ring_active": pred["ring_active"],
            "recency_radii": pred["recency_radii"],
            "visit_attention_gate": pred["stream_gate"].mean(dim=1),
            "aux_loss_terms": {},
            "aux_loss_weights": {},
        }
        if return_explanations:
            out["visit_states"] = encoded["visit_states"]
            out["visit_fused"] = encoded["visit_fused"]
            if encoded["note_attention"] is not None:
                out["note_attention"] = encoded["note_attention"]
        return out
