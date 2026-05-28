"""Latent Temporal Evidence Grounding (LTEG) backbone.

Implements the proposal in `docs/latent_temporal_evidence_grounding_proposal.md`:

  1. HiTANet-style structured visit encoder (kế thừa từ exp04/exp05).
  2. Visit-level note grounding via cross-attention pooling on Clinical-Longformer
     hidden states (kế thừa từ exp04/exp05, thay thế patient-level note fusion).
  3. PersistentEpisodicEvidenceModule decomposes the visit timeline into
     persistent (slow, GRU-smoothed) and episodic (residual, recency-aware)
     evidence streams, replacing the hand-crafted clinical concept bottleneck.
  4. Adaptive scalar gate fuses persistent/episodic into a patient-level state.
  5. Self-supervised auxiliary losses replace the Framingham/CHA prior loss:
       - visit-note contrastive (InfoNCE)        -> grounding fidelity
       - timeline corruption discrimination       -> temporal coherence
       - persistent smoothness                    -> slow-changing baseline
       - episodic entropy sparsity                -> sparse acute attention
       - persistent/episodic decorrelation        -> factorisation
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.carer import _AttentionPooling
from models.encoders import ClinicalNoteEncoder, HiTANetStructuredEncoder


class PersistentEpisodicEvidenceModule(nn.Module):
    """Latent persistent/episodic evidence factorisation.

    Inputs are visit-level states already grounded with note/rationale evidence.
    The module derives:
      - persistent_seq:  GRU-smoothed visit states (slow signal)
      - residual_states: episodic deviations from the persistent baseline
      - persistent / episodic / fused attention weights
      - persistent / episodic pooled states
      - scalar evidence gate g in [0, 1] (g = persistent share)
      - patient_hidden:  MLP([fused, persistent, episodic])
    """

    def __init__(
        self,
        hidden_dim: int,
        dropout: float = 0.3,
        use_persistent_stream: bool = True,
        use_episodic_stream: bool = True,
        num_horizons: int = 1,
        use_horizon_conditioned_gate: bool = False,
    ):
        super().__init__()
        if not (use_persistent_stream or use_episodic_stream):
            raise ValueError("At least one of persistent/episodic streams must be enabled.")
        self.hidden_dim = hidden_dim
        self.use_persistent_stream = use_persistent_stream
        self.use_episodic_stream = use_episodic_stream
        self.num_horizons = max(1, int(num_horizons))
        self.use_horizon_conditioned_gate = bool(use_horizon_conditioned_gate and self.num_horizons > 1)

        self.persistent_gru = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
        )
        self.persistent_attn = nn.Linear(hidden_dim, 1)
        self.residual_proj = nn.Linear(hidden_dim, hidden_dim)

        self.episodic_attn = nn.Linear(hidden_dim, 1)
        self.episodic_decay = nn.Parameter(torch.tensor(1.0))

        # Gate input: [overall_state, persistent_state, episodic_state, time_summary(3)]
        self.gate = nn.Sequential(
            nn.Linear(hidden_dim * 3 + 3, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )
        if self.use_horizon_conditioned_gate:
            self.horizon_embed = nn.Embedding(self.num_horizons, hidden_dim)
            self.horizon_gate = nn.Sequential(
                nn.Linear(hidden_dim * 4 + 3, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, 1),
            )
        else:
            self.horizon_embed = None
            self.horizon_gate = None

        # Patient head consumes [fused_state, persistent_state, episodic_state]
        self.patient_head = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

    @staticmethod
    def _masked_softmax(scores: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        scores = scores.masked_fill(~mask, -1e9)
        weights = torch.softmax(scores, dim=-1) * mask.float()
        return weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-6)

    @staticmethod
    def _masked_entropy(weights: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        valid = mask.float()
        entropy = -(weights.clamp_min(1e-8).log() * weights * valid).sum(dim=-1)
        denom = valid.sum(dim=-1).clamp_min(2.0).log()
        return (entropy / denom).mean()

    def _time_summary(self, recency_days: torch.Tensor, visit_mask: torch.Tensor) -> torch.Tensor:
        valid = visit_mask.float()
        lengths = valid.sum(dim=-1, keepdim=True).clamp_min(1.0)
        mean_recency = (recency_days * valid).sum(dim=-1, keepdim=True) / lengths
        max_recency = recency_days.masked_fill(~visit_mask, 0.0).max(dim=-1, keepdim=True).values
        visit_fraction = lengths / float(max(visit_mask.size(1), 1))
        return torch.cat(
            [
                torch.log1p(mean_recency) / 10.0,
                torch.log1p(max_recency) / 10.0,
                visit_fraction,
            ],
            dim=-1,
        )

    def forward(
        self,
        visit_states: torch.Tensor,
        overall_state: torch.Tensor,
        visit_mask: torch.Tensor,
        recency_days: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        visit_mask = visit_mask.bool()
        masked_visits = visit_states * visit_mask.unsqueeze(-1).float()

        # ---- Persistent stream ---------------------------------------------------
        persistent_seq, _ = self.persistent_gru(masked_visits)
        persistent_seq = persistent_seq * visit_mask.unsqueeze(-1).float()
        persistent_scores = self.persistent_attn(persistent_seq).squeeze(-1)
        persistent_attention = self._masked_softmax(persistent_scores, visit_mask)
        persistent_state = torch.sum(persistent_attention.unsqueeze(-1) * persistent_seq, dim=1)

        # ---- Episodic stream -----------------------------------------------------
        residual_states = visit_states - self.residual_proj(persistent_seq)
        residual_states = residual_states * visit_mask.unsqueeze(-1).float()
        episodic_scores = self.episodic_attn(residual_states).squeeze(-1)
        episodic_scores = episodic_scores - F.softplus(self.episodic_decay) * torch.log1p(recency_days)
        episodic_attention = self._masked_softmax(episodic_scores, visit_mask)
        episodic_state = torch.sum(episodic_attention.unsqueeze(-1) * residual_states, dim=1)

        # ---- Adaptive evidence gate ---------------------------------------------
        time_summary = self._time_summary(recency_days, visit_mask)
        base_gate_input = torch.cat(
            [overall_state, persistent_state, episodic_state, time_summary], dim=-1
        )
        if self.use_horizon_conditioned_gate and self.horizon_gate is not None:
            bsz = visit_states.size(0)
            horizon_ids = torch.arange(self.num_horizons, device=visit_states.device)
            horizon_emb = self.horizon_embed(horizon_ids).unsqueeze(0).expand(bsz, -1, -1)
            base = base_gate_input.unsqueeze(1).expand(-1, self.num_horizons, -1)
            gate_logit = self.horizon_gate(torch.cat([base, horizon_emb], dim=-1)).squeeze(-1)
            if not self.use_episodic_stream:
                gate_value = torch.ones_like(gate_logit)
            elif not self.use_persistent_stream:
                gate_value = torch.zeros_like(gate_logit)
            else:
                gate_value = torch.sigmoid(gate_logit)

            gate_exp = gate_value.unsqueeze(-1)
            fused_attention = (
                gate_exp * persistent_attention.unsqueeze(1)
                + (1.0 - gate_exp) * episodic_attention.unsqueeze(1)
            )
            fused_attention = fused_attention * visit_mask.unsqueeze(1).float()
            fused_attention = fused_attention / fused_attention.sum(dim=-1, keepdim=True).clamp_min(1e-6)
            fused_state = torch.einsum("bht,btd->bhd", fused_attention, visit_states)

            persistent_for_head = persistent_state
            episodic_for_head = episodic_state
            if not self.use_persistent_stream:
                persistent_for_head = torch.zeros_like(persistent_for_head)
            if not self.use_episodic_stream:
                episodic_for_head = torch.zeros_like(episodic_for_head)
            persistent_h = persistent_for_head.unsqueeze(1).expand(-1, self.num_horizons, -1)
            episodic_h = episodic_for_head.unsqueeze(1).expand(-1, self.num_horizons, -1)
            patient_hidden = self.patient_head(
                torch.cat([fused_state, persistent_h, episodic_h], dim=-1)
            )
        else:
            gate_logit = self.gate(base_gate_input)
            if not self.use_episodic_stream:
                gate_value = torch.ones_like(gate_logit)
            elif not self.use_persistent_stream:
                gate_value = torch.zeros_like(gate_logit)
            else:
                gate_value = torch.sigmoid(gate_logit)

            fused_attention = gate_value * persistent_attention + (1.0 - gate_value) * episodic_attention
            fused_attention = fused_attention * visit_mask.float()
            fused_attention = fused_attention / fused_attention.sum(dim=-1, keepdim=True).clamp_min(1e-6)
            fused_state = torch.sum(fused_attention.unsqueeze(-1) * visit_states, dim=1)

            # When a stream is ablated, zero the corresponding pooled state so it
            # contributes neither through the gate nor through the patient head.
            if not self.use_persistent_stream:
                persistent_state = torch.zeros_like(persistent_state)
            if not self.use_episodic_stream:
                episodic_state = torch.zeros_like(episodic_state)

            patient_hidden = self.patient_head(
                torch.cat([fused_state, persistent_state, episodic_state], dim=-1)
            )
        return {
            "persistent_seq": persistent_seq,
            "residual_states": residual_states,
            "persistent_attention": persistent_attention,
            "episodic_attention": episodic_attention,
            "fused_attention": fused_attention,
            "persistent_state": persistent_state,
            "episodic_state": episodic_state,
            "patient_state": fused_state,
            "patient_hidden": patient_hidden,
            "evidence_gate": gate_value,
            "episodic_entropy": self._masked_entropy(episodic_attention, visit_mask),
        }


class LatentTemporalEvidenceCARERModel(nn.Module):
    """LTEG backbone with binary stroke task head."""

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
        use_persistent_stream: bool = True,
        use_episodic_stream: bool = True,
        visit_note_contrastive_weight: float = 0.10,
        timeline_contrastive_weight: float = 0.10,
        smoothness_weight: float = 0.01,
        sparsity_weight: float = 0.01,
        decorrelation_weight: float = 0.01,
        contrastive_temperature: float = 0.10,
        timeline_margin: float = 0.10,
        use_horizon_conditioned_gate: bool = False,
        horizon_days: list[int] | None = None,
        pretrained_kwargs: dict | None = None,
    ):
        super().__init__()
        from transformers import AutoModel

        pretrained_kwargs = pretrained_kwargs or {}
        self.use_notes = bool(use_notes)
        self.use_rationale = bool(use_rationale)
        self.use_persistent_stream = bool(use_persistent_stream)
        self.use_episodic_stream = bool(use_episodic_stream)
        self.visit_note_contrastive_weight = float(visit_note_contrastive_weight)
        self.timeline_contrastive_weight = float(timeline_contrastive_weight)
        self.smoothness_weight = float(smoothness_weight)
        self.sparsity_weight = float(sparsity_weight)
        self.decorrelation_weight = float(decorrelation_weight)
        self.contrastive_temperature = float(contrastive_temperature)
        self.timeline_margin = float(timeline_margin)
        self.num_classes = int(num_classes)
        self.use_horizon_conditioned_gate = bool(use_horizon_conditioned_gate and self.num_classes > 1)
        self.horizon_days = list(horizon_days or [])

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

        if self.use_rationale:
            self.reason_model = AutoModel.from_pretrained(longformer_name, **pretrained_kwargs)
            self.reason_hidden = self.reason_model.config.hidden_size
            if freeze_reason_layers > 0:
                for p in self.reason_model.embeddings.parameters():
                    p.requires_grad = False
                for i in range(min(freeze_reason_layers, len(self.reason_model.encoder.layer))):
                    for p in self.reason_model.encoder.layer[i].parameters():
                        p.requires_grad = False
            self.reason_cls_proj = nn.Linear(self.reason_hidden, hidden_dim)
            self.visit_reason_attn = _AttentionPooling(hidden_dim, self.reason_hidden, hidden_dim)
            self.visit_reason_fusion = nn.Sequential(
                nn.Linear(hidden_dim * 2, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
            )
        else:
            self.reason_model = None
            self.reason_cls_proj = None
            self.visit_reason_attn = None
            self.visit_reason_fusion = None

        self.evidence = PersistentEpisodicEvidenceModule(
            hidden_dim=hidden_dim,
            dropout=dropout,
            use_persistent_stream=self.use_persistent_stream,
            use_episodic_stream=self.use_episodic_stream,
            num_horizons=self.num_classes,
            use_horizon_conditioned_gate=self.use_horizon_conditioned_gate,
        )
        self.consistency_head = nn.Linear(hidden_dim, 1)
        self.classifier = nn.Linear(hidden_dim, 1 if self.use_horizon_conditioned_gate else num_classes)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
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
            # Note encoder is frozen — skip autograd to save memory and compute.
            with torch.no_grad():
                out = self.note_enc.model(
                    input_ids=flat_ids[valid], attention_mask=flat_mask[valid]
                )
            note_hidden[valid] = out.last_hidden_state
        return note_hidden.reshape(bsz, num_visits, seq_len, -1)

    @staticmethod
    def _masked_mean(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        weights = mask.float().unsqueeze(-1)
        return (x * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1e-6)

    # ------------------------------------------------------------------
    # Auxiliary self-supervised losses
    # ------------------------------------------------------------------
    def _visit_note_contrastive_loss(
        self,
        visit_states: torch.Tensor,
        note_ctx: torch.Tensor | None,
        note_mask: torch.Tensor | None,
        visit_mask: torch.Tensor,
    ) -> torch.Tensor:
        if note_ctx is None or note_mask is None or self.note_contrast_proj is None:
            return visit_states.new_zeros(())
        note_present = (note_mask.sum(dim=-1) > 0) & visit_mask.bool()
        if int(note_present.sum().item()) < 2:
            return visit_states.new_zeros(())
        visit_repr = self.visit_struct_proj(visit_states)[note_present]
        note_repr = self.note_contrast_proj(note_ctx)[note_present]
        visit_repr = F.normalize(visit_repr, dim=-1)
        note_repr = F.normalize(note_repr, dim=-1)
        logits = visit_repr @ note_repr.t() / max(self.contrastive_temperature, 1e-6)
        targets = torch.arange(logits.size(0), device=logits.device)
        return F.cross_entropy(logits, targets)

    def _smoothness_loss(self, persistent_seq: torch.Tensor, visit_mask: torch.Tensor) -> torch.Tensor:
        if not self.use_persistent_stream:
            return persistent_seq.new_zeros(())
        pair_mask = visit_mask[:, 1:].bool() & visit_mask[:, :-1].bool()
        if int(pair_mask.sum().item()) == 0:
            return persistent_seq.new_zeros(())
        diffs = persistent_seq[:, 1:, :] - persistent_seq[:, :-1, :]
        return torch.square(diffs[pair_mask]).mean()

    def _decorrelation_loss(
        self,
        persistent_state: torch.Tensor,
        episodic_state: torch.Tensor,
    ) -> torch.Tensor:
        if not (self.use_persistent_stream and self.use_episodic_stream):
            return persistent_state.new_zeros(())
        persistent = F.normalize(persistent_state, dim=-1)
        episodic = F.normalize(episodic_state, dim=-1)
        return torch.square(torch.sum(persistent * episodic, dim=-1)).mean()

    def _timeline_contrastive_loss(
        self,
        visit_states: torch.Tensor,
        overall_state: torch.Tensor,
        visit_mask: torch.Tensor,
        recency_days: torch.Tensor,
        original_patient_hidden: torch.Tensor,
    ) -> torch.Tensor:
        if visit_states.size(1) < 2 or int((visit_mask.sum(dim=1) > 1).sum().item()) == 0:
            return visit_states.new_zeros(())
        # Reverse the visit timeline as a cheap, deterministic corruption.
        # Combined with the flipped visit_mask the GRU sees the valid visits in
        # reverse temporal order, which breaks both ordering and recency cues
        # without altering the multimodal content per visit.
        corrupt_states = torch.flip(visit_states, dims=[1])
        corrupt_mask = torch.flip(visit_mask, dims=[1])
        corrupt_recency = torch.flip(recency_days, dims=[1])
        corrupt_out = self.evidence(
            visit_states=corrupt_states,
            overall_state=overall_state,
            visit_mask=corrupt_mask,
            recency_days=corrupt_recency,
        )
        original_score = self.consistency_head(original_patient_hidden)
        corrupt_score = self.consistency_head(corrupt_out["patient_hidden"])
        # Hinge loss: encourage original_score > corrupt_score + margin.
        return F.softplus(corrupt_score - original_score + self.timeline_margin).mean()

    def _compute_auxiliary_losses(
        self,
        contrastive_visit_states: torch.Tensor,
        evidence_visit_states: torch.Tensor,
        note_ctx: torch.Tensor | None,
        note_mask: torch.Tensor | None,
        visit_mask: torch.Tensor,
        recency_days: torch.Tensor,
        evidence_out: dict[str, torch.Tensor],
        overall_state: torch.Tensor,
    ) -> tuple[dict[str, torch.Tensor], dict[str, float]]:
        raw_losses = {
            "visit_note_contrastive": self._visit_note_contrastive_loss(
                visit_states=contrastive_visit_states,
                note_ctx=note_ctx,
                note_mask=note_mask,
                visit_mask=visit_mask,
            ),
            "timeline_contrastive": self._timeline_contrastive_loss(
                visit_states=evidence_visit_states,
                overall_state=overall_state,
                visit_mask=visit_mask,
                recency_days=recency_days,
                original_patient_hidden=evidence_out["patient_hidden"],
            ),
            "persistent_smoothness": self._smoothness_loss(
                evidence_out["persistent_seq"],
                visit_mask,
            ),
            "episodic_sparsity": (
                evidence_out["episodic_entropy"]
                if self.use_episodic_stream
                else evidence_out["episodic_entropy"].new_zeros(())
            ),
            "evidence_decorrelation": self._decorrelation_loss(
                evidence_out["persistent_state"],
                evidence_out["episodic_state"],
            ),
        }
        weights = {
            "visit_note_contrastive": self.visit_note_contrastive_weight,
            "timeline_contrastive": self.timeline_contrastive_weight,
            "persistent_smoothness": self.smoothness_weight,
            "episodic_sparsity": self.sparsity_weight,
            "evidence_decorrelation": self.decorrelation_weight,
        }
        return raw_losses, weights

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------
    def forward(self, batch: dict, return_explanations: bool = False) -> dict:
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
        structured_visit_states = visit_states  # keep raw struct states for contrastive

        note_ctx = None
        note_attn = None
        if self.use_notes and "note_ids" in batch:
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

        reason_attn = None
        if self.use_rationale and self.reason_model is not None:
            r_out = self.reason_model(
                input_ids=batch["reason_ids"],
                attention_mask=batch["reason_mask"],
            )
            r_hidden = r_out.last_hidden_state
            z_r_cls = self.reason_cls_proj(r_hidden[:, 0])
            if return_explanations:
                reason_ctx, reason_attn = self.visit_reason_attn(
                    visit_fused,
                    r_hidden,
                    batch["reason_mask"],
                    return_weights=True,
                )
            else:
                reason_ctx = self.visit_reason_attn(visit_fused, r_hidden, batch["reason_mask"])
            visit_fused = self.visit_reason_fusion(torch.cat([visit_fused, reason_ctx], dim=-1))
        else:
            z_r_cls = self._masked_mean(visit_fused, visit_mask)

        overall_state = self.visit_struct_proj(struct_out["overall_state"])
        recency_days = batch["time_intervals"].squeeze(-1)
        evidence_out = self.evidence(
            visit_states=visit_fused,
            overall_state=overall_state,
            visit_mask=visit_mask,
            recency_days=recency_days,
        )
        patient_hidden = evidence_out["patient_hidden"]
        if self.use_horizon_conditioned_gate:
            logits = self.classifier(patient_hidden).squeeze(-1)
            z_e_for_alignment = patient_hidden.mean(dim=1)
        else:
            logits = self.classifier(patient_hidden)
            z_e_for_alignment = patient_hidden
        if not self.use_rationale:
            # Without a rationale branch the alignment loss collapses by design.
            z_r_cls = z_e_for_alignment

        raw_aux_losses, aux_loss_weights = self._compute_auxiliary_losses(
            contrastive_visit_states=structured_visit_states,
            evidence_visit_states=visit_fused,
            note_ctx=note_ctx,
            note_mask=batch.get("note_mask"),
            visit_mask=visit_mask,
            recency_days=recency_days,
            evidence_out=evidence_out,
            overall_state=overall_state,
        )

        # Gate is exposed in the same [local, global] convention as the other
        # CARER variants: index 0 = episodic (acute/local), index 1 = persistent
        # (chronic/global).  evidence_gate is the persistent share g.
        evidence_gate = evidence_out["evidence_gate"]
        if evidence_gate.dim() == 2:
            gate_for_display = evidence_gate.mean(dim=1, keepdim=True)
        else:
            gate_for_display = evidence_gate
        visit_attention_gate = torch.cat([1.0 - gate_for_display, gate_for_display], dim=-1)

        out = {
            "logits": logits,
            "z_e": z_e_for_alignment,
            "z_r": z_r_cls,
            "visit_attention_local": evidence_out["episodic_attention"],
            "visit_attention_global": evidence_out["persistent_attention"],
            "visit_attention_fused": evidence_out["fused_attention"],
            "visit_attention_gate": visit_attention_gate,
            "aux_loss_terms": raw_aux_losses,
            "aux_loss_weights": aux_loss_weights,
        }
        if return_explanations:
            out["visit_states"] = visit_states
            out["visit_struct"] = self.visit_struct_proj(visit_states)
            out["visit_fused"] = visit_fused
            out["persistent_state"] = evidence_out["persistent_state"]
            out["episodic_state"] = evidence_out["episodic_state"]
            out["persistent_attention"] = evidence_out["persistent_attention"]
            out["episodic_attention"] = evidence_out["episodic_attention"]
            out["evidence_gate"] = evidence_gate
            if self.use_notes and note_attn is not None:
                out["note_attention"] = note_attn
            if self.use_rationale and reason_attn is not None:
                out["reason_attention"] = reason_attn
        return out
