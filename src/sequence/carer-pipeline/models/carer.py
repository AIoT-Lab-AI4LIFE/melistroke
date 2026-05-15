"""
Full CARER Model (Section 3.4, Appendix A)

Paper fusion (Appendix A):
  zS = zI + zV + zD                              structured sum (all d=64)
  zfN = attn_pool(zS, zN_tokens)                  attention-pooled notes
  zE = zS + MLP(zfN)                              multimodal features
  zR = ClinicalLongformer(rationale)               reasoning features
  zfR = attn_pool(zE, zR_tokens)                   attention-pooled reasoning
  z = MLP(concat(zE, zfR))                         fused representation
  logits = FC(z)                                   prediction
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from models.encoders import (
    ICDSequenceEncoder, LabValueEncoder,
    DemographicEncoder, ClinicalNoteEncoder,
    HiTANetStructuredEncoder,
)


class _AttentionPooling(nn.Module):
    """Cross-attention pooling supporting patient-level and visit-level queries."""
    def __init__(self, q_dim, kv_dim, out_dim):
        super().__init__()
        self.Wq = nn.Linear(q_dim, out_dim)
        self.Wk = nn.Linear(kv_dim, out_dim)
        self.Wv = nn.Linear(kv_dim, out_dim)
        self.scale = out_dim ** 0.5

    @staticmethod
    def _masked_softmax(scores, mask=None):
        if mask is None:
            return F.softmax(scores, dim=-1)
        mask_bool = mask.bool()
        scores = scores.masked_fill(~mask_bool, -1e9)
        w = F.softmax(scores, dim=-1)
        w = w * mask_bool.float()
        return w / w.sum(dim=-1, keepdim=True).clamp_min(1e-6)

    def forward(self, query, kv_tokens, mask=None, return_weights: bool = False):
        if query.dim() == 2 and kv_tokens.dim() == 3:
            q = self.Wq(query).unsqueeze(1)           # (B,1,d)
            k = self.Wk(kv_tokens)                    # (B,S,d)
            v = self.Wv(kv_tokens)                    # (B,S,d)
            scores = torch.bmm(q, k.transpose(1, 2)) / self.scale
            if mask is not None:
                mask = mask.unsqueeze(1)
            w = self._masked_softmax(scores, mask)
            pooled = torch.bmm(w, v).squeeze(1)        # (B,d)
            if return_weights:
                return pooled, w.squeeze(1)
            return pooled

        if query.dim() == 3 and kv_tokens.dim() == 3:
            q = self.Wq(query)                        # (B,T,d)
            k = self.Wk(kv_tokens)                    # (B,S,d)
            v = self.Wv(kv_tokens)                    # (B,S,d)
            scores = torch.einsum("btd,bsd->bts", q, k) / self.scale
            if mask is not None:
                mask = mask.unsqueeze(1).expand(-1, query.size(1), -1)
            w = self._masked_softmax(scores, mask)
            pooled = torch.einsum("bts,bsd->btd", w, v)  # (B,T,d)
            if return_weights:
                return pooled, w
            return pooled

        if query.dim() == 3 and kv_tokens.dim() == 4:
            q = self.Wq(query)                        # (B,T,d)
            k = self.Wk(kv_tokens)                    # (B,T,S,d)
            v = self.Wv(kv_tokens)                    # (B,T,S,d)
            scores = torch.einsum("btd,btsd->bts", q, k) / self.scale
            w = self._masked_softmax(scores, mask)
            pooled = torch.einsum("bts,btsd->btd", w, v)  # (B,T,d)
            if return_weights:
                return pooled, w
            return pooled

        raise ValueError(
            f"Unsupported attention shapes: query={tuple(query.shape)}, kv={tuple(kv_tokens.shape)}"
        )


class CARERModel(nn.Module):
    def __init__(self, num_icd_codes: int, num_lab_items: int,
                 demo_input_dim: int, num_classes: int,
                 embed_dim: int = 64, hidden_dim: int = 256,
                 dropout: float = 0.3,
                 longformer_name: str = "yikuan8/Clinical-Longformer",
                 use_notes: bool = False, max_visits: int = 50,
                 freeze_reason_layers: int = 9,
                 use_rationale: bool = True,
                 pretrained_kwargs: dict | None = None):
        super().__init__()
        from transformers import AutoModel
        pretrained_kwargs = pretrained_kwargs or {}

        self.use_notes = use_notes
        self.use_rationale = bool(use_rationale)
        self.embed_dim = embed_dim  # all structured encoders output this dim

        # --- Multimodal encoders (all output embed_dim=64 per paper) ---
        self.icd_enc  = ICDSequenceEncoder(num_icd_codes, embed_dim,
                                           dropout=dropout, max_visits=max_visits)
        self.lab_enc  = LabValueEncoder(num_lab_items, embed_dim, dropout=dropout)
        self.demo_enc = DemographicEncoder(demo_input_dim, embed_dim, dropout=dropout)

        # Paper Appendix A: zE = zS + MLP(zfN) where zS = zI + zV + zD
        # For notes: attention-pool note tokens using zS as query, then project
        if use_notes:
            self.note_enc = ClinicalNoteEncoder(
                longformer_name,
                embed_dim,
                freeze=True,
                pretrained_kwargs=pretrained_kwargs,
            )
            note_hidden = 768  # ClinicalLongformer hidden size
            self.note_attn_pool = _AttentionPooling(embed_dim, note_hidden, embed_dim)
            self.note_proj = nn.Sequential(
                nn.Linear(embed_dim, embed_dim), nn.ReLU(),
            )

        # Project from encoder dim to hidden dim for alignment/fusion
        self.struct_proj = nn.Linear(embed_dim, hidden_dim)

        # --- Reasoning encoder (ClinicalLongformer, fine-tuned) ---
        if self.use_rationale:
            self.reason_model = AutoModel.from_pretrained(longformer_name, **pretrained_kwargs)
            self.reason_hidden = self.reason_model.config.hidden_size   # 768

            # Paper Appendix F: "freeze the 9 first encoder layers during training"
            if freeze_reason_layers > 0:
                for p in self.reason_model.embeddings.parameters():
                    p.requires_grad = False
                for i in range(min(freeze_reason_layers,
                                   len(self.reason_model.encoder.layer))):
                    for p in self.reason_model.encoder.layer[i].parameters():
                        p.requires_grad = False

            self.reason_cls_proj = nn.Linear(self.reason_hidden, hidden_dim)
            self.attn_pool = _AttentionPooling(hidden_dim, self.reason_hidden, hidden_dim)
            self.fusion = nn.Sequential(
                nn.Linear(hidden_dim * 2, hidden_dim), nn.ReLU(), nn.Dropout(dropout),
                nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            )
        else:
            # No-rationale mode: skip Longformer entirely.
            self.reason_model = None
            self.reason_hidden = hidden_dim
            self.reason_cls_proj = None
            self.attn_pool = None
            self.fusion = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout),
                nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            )

        self.classifier = nn.Linear(hidden_dim, num_classes)

    def forward(self, batch: dict, return_explanations: bool = False) -> dict:
        # 1. Structured modalities (paper: zS = zI + zV + zD, elementwise sum)
        z_i = self.icd_enc(batch["icd_seq"], batch["time_intervals"], batch["visit_mask"])
        z_v = self.lab_enc(batch["lab_seq"], batch["elapsed_time"], batch["visit_mask"],
                           batch.get("lab_mask"))
        z_d = self.demo_enc(batch["demo"])

        z_s = z_i + z_v + z_d  # (B, embed_dim=64)

        # 2. Notes fusion
        note_attn = None
        if self.use_notes and "note_ids" in batch:
            with torch.no_grad():
                note_out = self.note_enc.model(
                    input_ids=batch["note_ids"],
                    attention_mask=batch["note_mask"],
                )
            if return_explanations:
                z_fn, note_attn = self.note_attn_pool(
                    z_s,
                    note_out.last_hidden_state,
                    batch["note_mask"],
                    return_weights=True,
                )
            else:
                z_fn = self.note_attn_pool(z_s, note_out.last_hidden_state, batch["note_mask"])
            z_s = z_s + self.note_proj(z_fn)

        z_e = self.struct_proj(z_s)  # (B, hidden_dim)

        # 3 & 4. Reasoning + fusion (rationale branch)
        reason_attn = None
        if self.use_rationale and self.reason_model is not None:
            r_out = self.reason_model(
                input_ids=batch["reason_ids"],
                attention_mask=batch["reason_mask"],
            )
            r_hidden = r_out.last_hidden_state
            z_r_cls = self.reason_cls_proj(r_hidden[:, 0])
            if return_explanations:
                z_fr, reason_attn = self.attn_pool(
                    z_e, r_hidden, batch["reason_mask"], return_weights=True,
                )
            else:
                z_fr = self.attn_pool(z_e, r_hidden, batch["reason_mask"])
            z = self.fusion(torch.cat([z_e, z_fr], dim=-1))
        else:
            # When rationale is disabled: z_r mirrors z_e so the alignment loss
            # collapses (caller is expected to set gamma=0 in this case).
            z_r_cls = z_e
            z = self.fusion(z_e)

        logits = self.classifier(z)

        out = {"logits": logits, "z_e": z_e, "z_r": z_r_cls}
        if return_explanations:
            if reason_attn is not None:
                out["reason_attention"] = reason_attn
            if self.use_notes and note_attn is not None:
                out["note_attention"] = note_attn
        return out


class TimeAwareGroundedCARERModel(nn.Module):
    """
    Phase-2 CARER variant:
      1) HiTANet-style structured backbone -> visit states h_t
      2) Visit-level raw-note grounding:      h_t queries note tokens of visit t
      3) Visit-aware rationale grounding:     h_t queries patient-level rationale tokens
      4) Patient-level readout:               gamma_t-weighted sum after fusion
      5) Alignment:                           patient-level z_e with z_r_cls
    """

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
        pretrained_kwargs: dict | None = None,
    ):
        super().__init__()
        from transformers import AutoModel
        pretrained_kwargs = pretrained_kwargs or {}

        self.use_notes = use_notes
        self.use_rationale = bool(use_rationale)
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim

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
            self.reason_hidden = hidden_dim
            self.reason_cls_proj = None
            self.visit_reason_attn = None
            self.visit_reason_fusion = None

        self.patient_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.classifier = nn.Linear(hidden_dim, num_classes)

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

    def forward(self, batch: dict, return_explanations: bool = False) -> dict:
        struct_out = self.struct_enc(
            icd_seq=batch["icd_seq"],
            lab_seq=batch["lab_seq"],
            lab_mask=batch["lab_mask"],
            time_intervals=batch["time_intervals"],
            visit_mask=batch["visit_mask"],
            demo=batch["demo"],
        )

        visit_states = struct_out["visit_states"]  # (B,T,d)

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

        visit_struct = self.visit_struct_proj(visit_states)  # (B,T,H)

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
            z_r_cls = None  # filled below from z_e

        visit_weights = struct_out["fused_attention"].unsqueeze(-1) * batch["visit_mask"].unsqueeze(-1).float()
        z_e = torch.sum(visit_fused * visit_weights, dim=1)

        patient_hidden = self.patient_head(z_e)
        logits = self.classifier(patient_hidden)

        if z_r_cls is None:
            z_r_cls = z_e

        out = {
            "logits": logits,
            "z_e": z_e,
            "z_r": z_r_cls,
            "visit_attention_local": struct_out["local_attention"],
            "visit_attention_global": struct_out["global_attention"],
            "visit_attention_fused": struct_out["fused_attention"],
            "visit_attention_gate": struct_out.get("fusion_gate"),
        }
        if return_explanations:
            out["visit_states"] = visit_states
            out["visit_struct"] = visit_struct
            out["visit_fused"] = visit_fused
            if reason_attn is not None:
                out["reason_attention"] = reason_attn
            if self.use_notes and "note_ids" in batch:
                out["note_attention"] = note_attn
        return out
