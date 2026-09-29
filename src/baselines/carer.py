"""CARER, ported from `main` and run on the HACED harness.

Ported from the branch that produced the paper's MIMIC-IV numbers, retaining
the native architecture and preserving recurrent state across padding:

  * the four multimodal encoders from
    ``src/sequence/carer-pipeline/models/encoders.py`` -- interval-aware
    Transformer over ICD codes, T-LSTM over lab values, MLP over demographics,
    and the frozen Clinical-Longformer note encoder;
  * ``_AttentionPooling`` and ``CARERModel`` from
    ``src/sequence/carer-pipeline/models/carer.py``.

``CARERModel.forward`` already consumes the HACED batch dict and returns
``{"logits", "z_e", "z_r"}``, so it needs no new input view -- ``BatchDictBaseline``
covers it.

RATIONALE BRANCH IS OFF, matching ``exp02_carer_no_rationale`` in
``configs/sequence_aki_v2_1_carer_existing_methods_config.yaml`` on `main`, which
is the CARER row in the paper. With ``use_rationale=False`` the model sets
``z_r = z_e`` so the alignment loss collapses; the config therefore has to keep
``training.gamma: 0.0``. Nothing here reads PrimeKG or an OPENAI_API_KEY.

``HiTANetStructuredEncoder`` is not carried over: only the TimeAware/ChronoConcept
CARER variants use it, and none of those is a paper baseline.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
# ------------------------------------------------------------------
# ICD Sequence Encoder (Transformer with positional + time embeddings)
# ------------------------------------------------------------------

class ICDSequenceEncoder(nn.Module):
    def __init__(self, num_codes: int, embed_dim: int = 64,
                 num_heads: int = 4, num_layers: int = 2,
                 dropout: float = 0.3, max_visits: int = 50):
        super().__init__()
        self.embed_dim = embed_dim
        self.code_proj = nn.Linear(num_codes, embed_dim)

        # J4 FIX: project position and time interval into separate d/2 subspaces
        # rather than summing them additively into the same d-dim space.
        # The original sum conflated visit order (positional) with temporal gap
        # (interval) without any learned gating.  Instead we concatenate the two
        # half-dimension projections, then fuse back to embed_dim with a linear.
        # This lets the transformer attend to position and time independently.
        half = embed_dim // 2
        self.pos_emb   = nn.Embedding(max_visits, half)          # visit-order signal
        self.time_proj = nn.Linear(1, half)                      # temporal-gap signal
        self.input_proj = nn.Linear(embed_dim + half * 2, embed_dim)  # fuse all three

        layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=num_heads,
            dim_feedforward=embed_dim * 4, dropout=dropout, batch_first=True)
        self.transformer = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.out = nn.Linear(embed_dim, embed_dim)

    def forward(self, icd_seq, time_intervals, visit_mask):
        """
        icd_seq:        (B, T, num_codes) multi-hot
        time_intervals: (B, T, 1)
        visit_mask:     (B, T) bool — True for real visits
        """
        B, T, _ = icd_seq.shape
        x_code = self.code_proj(icd_seq)                               # (B, T, d)
        pos     = self.pos_emb(torch.arange(T, device=x_code.device))  # (T, d/2)
        t_emb   = self.time_proj(time_intervals)                       # (B, T, d/2)
        # Concatenate code features with independent pos and time projections,
        # then fuse to embed_dim — each signal occupies its own subspace.
        x = self.input_proj(
            torch.cat([x_code, pos.unsqueeze(0).expand(B, -1, -1), t_emb], dim=-1)
        )                                                              # (B, T, d)

        # J6 FIX: cast visit_mask to bool before passing to Transformer.
        # Dataset produces float mask (0.0/1.0); PyTorch TransformerEncoderLayer
        # requires a boolean src_key_padding_mask — float mask causes RuntimeError.
        visit_mask_bool = visit_mask.bool()

        x = self.transformer(x, src_key_padding_mask=~visit_mask_bool)

        # Last real position per sample
        lengths = visit_mask_bool.sum(dim=1).long().clamp(min=1) - 1  # (B,)
        x = x[torch.arange(B, device=x.device), lengths]              # (B, d)
        return self.out(x)


class _SinusoidalPositionalEncoding(nn.Module):
    """Sinusoidal positional encoding from HiTANet Appendix A."""

    def __init__(self, embed_dim: int, max_len: int = 64):
        super().__init__()
        position = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, embed_dim, 2, dtype=torch.float32)
            * (-math.log(10000.0) / max(embed_dim, 1))
        )
        pe = torch.zeros(max_len, embed_dim, dtype=torch.float32)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1)]
# ------------------------------------------------------------------
# T-LSTM Cell (Baytas et al., 2017) + Lab encoder
# ------------------------------------------------------------------

class _TimeLSTMCell(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int):
        super().__init__()
        self.hidden_dim = hidden_dim
        combined = input_dim + hidden_dim
        self.Wi = nn.Linear(combined, hidden_dim)
        self.Wf = nn.Linear(combined, hidden_dim)
        self.Wo = nn.Linear(combined, hidden_dim)
        self.Wc = nn.Linear(combined, hidden_dim)
        self.W_decay = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, x_t, h, c, dt):
        # time-decay on cell state
        c_short = torch.tanh(self.W_decay(c))
        discount = 1.0 / (torch.log(1.0 + dt) + 1.0)
        c_adj = (c - c_short) + c_short * discount

        cat = torch.cat([x_t, h], dim=-1)
        i = torch.sigmoid(self.Wi(cat))
        f = torch.sigmoid(self.Wf(cat))
        o = torch.sigmoid(self.Wo(cat))
        g = torch.tanh(self.Wc(cat))

        c_new = f * c_adj + i * g
        h_new = o * torch.tanh(c_new)
        return h_new, c_new


class LabValueEncoder(nn.Module):
    def __init__(self, num_labs: int, embed_dim: int = 64, dropout: float = 0.3):
        super().__init__()
        # Input is lab_values concatenated with lab_mask → 2*num_labs
        self.proj = nn.Linear(num_labs * 2, embed_dim)
        self.cell = _TimeLSTMCell(embed_dim, embed_dim)
        self.out = nn.Linear(embed_dim, embed_dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, lab_seq, time_intervals, visit_mask, lab_mask=None):
        """
        lab_seq:        (B, T, num_labs)   z-score normalised
        time_intervals: (B, T, 1)
        visit_mask:     (B, T) bool
        lab_mask:       (B, T, num_labs)   1.0 where lab was observed, 0.0 otherwise
                        REQUIRED: do not rely on the fallback — a z-score of 0.0
                        means the lab was measured at the population mean, NOT that
                        it was absent.  Always pass an explicit lab_mask.
        """
        B, T, L = lab_seq.shape
        dev = lab_seq.device

        if lab_mask is None:
            # J2 FIX: the original fallback (lab_seq != 0) treated z=0.0 (a lab
            # value perfectly at the population mean) as missing.  This silently
            # discarded ~24% of standard-normal observations.
            # Correct behaviour: treat all values as observed when no mask is given,
            # i.e. assume dense input.  Callers that have genuine missing-data
            # information MUST pass an explicit lab_mask — CARERDataset does so.
            lab_mask = torch.ones_like(lab_seq)

        # Concatenate values with their observation mask so the model
        # can distinguish "z=0 (at mean)" from "missing"
        x_in = torch.cat([lab_seq * lab_mask, lab_mask], dim=-1)  # (B, T, 2*L)
        x = self.drop(self.proj(x_in))
        h = torch.zeros(B, self.cell.hidden_dim, device=dev)
        c = torch.zeros(B, self.cell.hidden_dim, device=dev)

        for t in range(T):
            next_h, next_c = self.cell(x[:, t], h, c, time_intervals[:, t])
            m = visit_mask[:, t].unsqueeze(-1).bool()
            h = torch.where(m, next_h, h)
            c = torch.where(m, next_c, c)

        return self.out(h)


# ------------------------------------------------------------------
# Demographic MLP
# ------------------------------------------------------------------

class DemographicEncoder(nn.Module):
    """Input: [age_norm, gender(2), race(N)] → (B, embed_dim)"""
    def __init__(self, input_dim: int, embed_dim: int = 64, dropout: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, embed_dim * 2), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(embed_dim * 2, embed_dim), nn.ReLU(),
        )

    def forward(self, x):
        return self.net(x)


# ------------------------------------------------------------------
# Clinical Note Encoder (ClinicalLongformer [CLS])
# ------------------------------------------------------------------

class ClinicalNoteEncoder(nn.Module):
    def __init__(self, model_name: str = "yikuan8/Clinical-Longformer",
                 output_dim: int = 64, freeze: bool = True,
                 pretrained_kwargs: dict | None = None):
        super().__init__()
        from transformers import AutoModel
        self.model = AutoModel.from_pretrained(model_name, **(pretrained_kwargs or {}))
        self.freeze = bool(freeze)
        if freeze:
            for p in self.model.parameters():
                p.requires_grad = False
            self.model.eval()
        self.proj = nn.Linear(self.model.config.hidden_size, output_dim)

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze:
            self.model.eval()
        return self

    def forward(self, input_ids, attention_mask):
        out = self.model(input_ids=input_ids, attention_mask=attention_mask)
        return self.proj(out.last_hidden_state[:, 0])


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
