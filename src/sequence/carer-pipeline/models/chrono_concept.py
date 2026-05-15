import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.carer import _AttentionPooling
from models.encoders import ClinicalNoteEncoder, HiTANetStructuredEncoder


class ClinicalConceptBottleneck(nn.Module):
    def __init__(self, hidden_dim: int, num_concepts: int, dropout: float = 0.3):
        super().__init__()
        self.pre = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.logits = nn.Linear(hidden_dim, num_concepts)
        self.concept_to_hidden = nn.Linear(num_concepts, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, visit_states: torch.Tensor, visit_mask: torch.Tensor) -> dict[str, torch.Tensor]:
        hidden = self.pre(visit_states)
        visit_logits = self.logits(hidden)
        visit_probs = torch.sigmoid(visit_logits) * visit_mask.unsqueeze(-1).float()
        concept_states = self.norm(visit_states + self.concept_to_hidden(visit_probs))

        masked_logits = visit_logits.masked_fill(~visit_mask.unsqueeze(-1), -1e9)
        patient_logits = masked_logits.max(dim=1).values
        patient_probs = torch.sigmoid(patient_logits)
        return {
            "visit_logits": visit_logits,
            "visit_probs": visit_probs,
            "patient_logits": patient_logits,
            "patient_probs": patient_probs,
            "concept_states": concept_states,
        }


class DualTimescaleReasoner(nn.Module):
    def __init__(self, hidden_dim: int, dropout: float = 0.3):
        super().__init__()
        self.hidden_dim = hidden_dim

        self.chronic_query = nn.Linear(hidden_dim, hidden_dim)
        self.chronic_context = nn.Linear(hidden_dim, 1)

        self.acute_query = nn.Linear(hidden_dim, hidden_dim)
        self.acute_context = nn.Linear(hidden_dim, 1)
        self.acute_decay = nn.Parameter(torch.tensor(1.0))

        self.branch_gate = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 2),
        )

    @staticmethod
    def _masked_softmax(scores: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        scores = scores.masked_fill(~mask, -1e9)
        weights = torch.softmax(scores, dim=-1) * mask.float()
        return weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-6)

    def _context_attention(
        self,
        visit_states: torch.Tensor,
        overall_state: torch.Tensor,
        visit_mask: torch.Tensor,
        query_proj: nn.Linear,
        context_proj: nn.Linear,
        recency_days: torch.Tensor | None = None,
        decay: torch.Tensor | None = None,
    ) -> torch.Tensor:
        query = torch.tanh(query_proj(overall_state))
        scores = torch.sum(visit_states * query.unsqueeze(1), dim=-1) / math.sqrt(float(self.hidden_dim))
        scores = scores + context_proj(visit_states).squeeze(-1)
        if recency_days is not None and decay is not None:
            scores = scores - F.softplus(decay) * torch.log1p(recency_days)
        return self._masked_softmax(scores, visit_mask)

    def forward(
        self,
        visit_states: torch.Tensor,
        overall_state: torch.Tensor,
        visit_mask: torch.Tensor,
        recency_days: torch.Tensor,
        use_dual_timescale: bool = True,
        use_chronic_branch: bool = True,
        use_acute_branch: bool = True,
    ) -> dict[str, torch.Tensor]:
        if use_dual_timescale:
            chronic_attention = self._context_attention(
                visit_states,
                overall_state,
                visit_mask,
                self.chronic_query,
                self.chronic_context,
            )
            acute_attention = self._context_attention(
                visit_states,
                overall_state,
                visit_mask,
                self.acute_query,
                self.acute_context,
                recency_days=recency_days,
                decay=self.acute_decay,
            )
        else:
            fused = self._context_attention(
                visit_states,
                overall_state,
                visit_mask,
                self.chronic_query,
                self.chronic_context,
            )
            chronic_attention = fused
            acute_attention = fused

        chronic_state = torch.sum(chronic_attention.unsqueeze(-1) * visit_states, dim=1)
        acute_state = torch.sum(acute_attention.unsqueeze(-1) * visit_states, dim=1)

        if not use_chronic_branch and not use_acute_branch:
            use_chronic_branch = True

        if use_chronic_branch and use_acute_branch:
            gate_logits = self.branch_gate(torch.cat([overall_state, chronic_state, acute_state], dim=-1))
            branch_gate = torch.softmax(gate_logits, dim=-1)
        elif use_chronic_branch:
            branch_gate = visit_states.new_tensor([[1.0, 0.0]]).repeat(visit_states.size(0), 1)
        else:
            branch_gate = visit_states.new_tensor([[0.0, 1.0]]).repeat(visit_states.size(0), 1)

        fused_attention = chronic_attention * branch_gate[:, 0:1] + acute_attention * branch_gate[:, 1:2]
        fused_attention = fused_attention * visit_mask.float()
        fused_attention = fused_attention / fused_attention.sum(dim=-1, keepdim=True).clamp_min(1e-6)

        fused_state = torch.sum(fused_attention.unsqueeze(-1) * visit_states, dim=1)
        return {
            "chronic_attention": chronic_attention,
            "acute_attention": acute_attention,
            "fused_attention": fused_attention,
            "chronic_state": chronic_state,
            "acute_state": acute_state,
            "patient_state": fused_state,
            "branch_gate": branch_gate,
        }


class ChronoConceptCARERModel(nn.Module):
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
        use_rationale: bool = True,
        concept_names: list[str] | None = None,
        use_concept_bottleneck: bool = True,
        use_dual_timescale: bool = True,
        use_prior_alignment: bool = True,
        use_chronic_branch: bool = True,
        use_acute_branch: bool = True,
        concept_loss_weight: float = 0.15,
        prior_loss_weight: float = 0.10,
        gate_loss_weight: float = 0.01,
        pretrained_kwargs: dict | None = None,
    ):
        super().__init__()
        from transformers import AutoModel

        pretrained_kwargs = pretrained_kwargs or {}
        self.use_notes = use_notes
        self.use_rationale = use_rationale
        self.use_concept_bottleneck = use_concept_bottleneck
        self.use_dual_timescale = use_dual_timescale
        self.use_prior_alignment = use_prior_alignment
        self.use_chronic_branch = use_chronic_branch
        self.use_acute_branch = use_acute_branch
        self.concept_loss_weight = float(concept_loss_weight)
        self.prior_loss_weight = float(prior_loss_weight)
        self.gate_loss_weight = float(gate_loss_weight)
        self.concept_names = list(concept_names or [])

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

        if use_notes:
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

        self.visit_struct_proj = nn.Linear(embed_dim, hidden_dim)

        if use_rationale:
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
            self.reason_hidden = hidden_dim
            self.reason_cls_proj = None
            self.visit_reason_attn = None
            self.visit_reason_fusion = None

        if use_concept_bottleneck:
            self.concept_bottleneck = ClinicalConceptBottleneck(
                hidden_dim=hidden_dim,
                num_concepts=len(self.concept_names),
                dropout=dropout,
            )
        else:
            self.concept_bottleneck = None

        self.dual_reasoner = DualTimescaleReasoner(hidden_dim=hidden_dim, dropout=dropout)
        self.patient_head = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.classifier = nn.Linear(hidden_dim, num_classes)

        if use_prior_alignment:
            self.prior_head = nn.Linear(hidden_dim, 2)
        else:
            self.prior_head = None

    def _encode_visit_notes(self, note_ids, note_mask):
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
                out = self.note_enc.model(
                    input_ids=flat_ids[valid], attention_mask=flat_mask[valid]
                )
            note_hidden[valid] = out.last_hidden_state
        return note_hidden.reshape(bsz, num_visits, seq_len, -1)

    def _masked_mean(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        weights = mask.float().unsqueeze(-1)
        return (x * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1e-6)

    def _compute_auxiliary_losses(
        self,
        batch: dict,
        patient_concept_logits: torch.Tensor | None,
        chronic_state: torch.Tensor,
        branch_gate: torch.Tensor,
    ) -> tuple[dict[str, torch.Tensor], dict[str, float]]:
        raw_losses: dict[str, torch.Tensor] = {}
        weights: dict[str, float] = {}

        if self.use_concept_bottleneck and patient_concept_logits is not None and "concept_targets" in batch:
            targets = batch["concept_targets"].float()
            mask = batch.get("concept_mask")
            mask = mask.float() if mask is not None else torch.ones_like(targets)
            concept_loss = F.binary_cross_entropy_with_logits(
                patient_concept_logits,
                targets,
                reduction="none",
            )
            concept_loss = (concept_loss * mask).sum() / mask.sum().clamp_min(1.0)
            raw_losses["concept"] = concept_loss
            weights["concept"] = self.concept_loss_weight

        if self.use_prior_alignment and self.prior_head is not None and "prior_targets" in batch:
            prior_targets = batch["prior_targets"].float()
            prior_mask = batch.get("prior_mask")
            prior_mask = prior_mask.float() if prior_mask is not None else torch.ones_like(prior_targets)
            prior_pred = torch.sigmoid(self.prior_head(chronic_state))
            prior_loss = F.mse_loss(prior_pred, prior_targets, reduction="none")
            prior_loss = (prior_loss * prior_mask).sum() / prior_mask.sum().clamp_min(1.0)
            raw_losses["prior"] = prior_loss
            weights["prior"] = self.prior_loss_weight

        if self.use_dual_timescale and self.use_chronic_branch and self.use_acute_branch:
            gate_loss = torch.mean(torch.square(branch_gate - 0.5))
            raw_losses["branch_gate"] = gate_loss
            weights["branch_gate"] = self.gate_loss_weight

        return raw_losses, weights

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

        visit_struct = self.visit_struct_proj(visit_states)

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
                    visit_struct,
                    r_hidden,
                    batch["reason_mask"],
                    return_weights=True,
                )
            else:
                reason_ctx = self.visit_reason_attn(visit_struct, r_hidden, batch["reason_mask"])
            visit_fused = self.visit_reason_fusion(torch.cat([visit_struct, reason_ctx], dim=-1))
        else:
            visit_fused = visit_struct
            z_r_cls = self._masked_mean(visit_struct, visit_mask)

        patient_concept_logits = None
        patient_concept_probs = None
        visit_concept_probs = None
        if self.use_concept_bottleneck and self.concept_bottleneck is not None:
            concept_out = self.concept_bottleneck(visit_fused, visit_mask)
            visit_reason_states = concept_out["concept_states"]
            patient_concept_logits = concept_out["patient_logits"]
            patient_concept_probs = concept_out["patient_probs"]
            visit_concept_probs = concept_out["visit_probs"]
        else:
            visit_reason_states = visit_fused

        branch_out = self.dual_reasoner(
            visit_states=visit_reason_states,
            overall_state=self.visit_struct_proj(struct_out["patient_state"]),
            visit_mask=visit_mask,
            recency_days=batch["time_intervals"].squeeze(-1),
            use_dual_timescale=self.use_dual_timescale,
            use_chronic_branch=self.use_chronic_branch,
            use_acute_branch=self.use_acute_branch,
        )

        patient_hidden = self.patient_head(
            torch.cat(
                [
                    branch_out["patient_state"],
                    branch_out["chronic_state"],
                    branch_out["acute_state"],
                ],
                dim=-1,
            )
        )
        logits = self.classifier(patient_hidden)
        if not self.use_rationale:
            z_r_cls = patient_hidden

        raw_aux_losses, aux_loss_weights = self._compute_auxiliary_losses(
            batch=batch,
            patient_concept_logits=patient_concept_logits,
            chronic_state=branch_out["chronic_state"],
            branch_gate=branch_out["branch_gate"],
        )

        out = {
            "logits": logits,
            "z_e": patient_hidden,
            "z_r": z_r_cls,
            "visit_attention_local": branch_out["acute_attention"],
            "visit_attention_global": branch_out["chronic_attention"],
            "visit_attention_fused": branch_out["fused_attention"],
            "visit_attention_gate": branch_out["branch_gate"],
            "aux_loss_terms": raw_aux_losses,
            "aux_loss_weights": aux_loss_weights,
        }
        if patient_concept_probs is not None:
            out["patient_concept_probs"] = patient_concept_probs
            out["visit_concept_probs"] = visit_concept_probs
            out["concept_names"] = self.concept_names
        if return_explanations:
            out["visit_states"] = visit_states
            out["visit_struct"] = visit_struct
            out["visit_fused"] = visit_fused
            out["chronic_state"] = branch_out["chronic_state"]
            out["acute_state"] = branch_out["acute_state"]
            if self.use_notes and note_attn is not None:
                out["note_attention"] = note_attn
            if self.use_rationale and reason_attn is not None:
                out["reason_attention"] = reason_attn
        return out
