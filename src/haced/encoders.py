"""
Multimodal EHR encoders used by HACED.

  ICD codes     → Interval-aware Transformer → z_I  (d=64)
  Lab values    → T-LSTM                     → z_V  (d=64)
  Demographics  → MLP                        → z_D  (d=64)
  Clinical notes→ ClinicalLongformer [CLS]   → z_N  (d=64)
"""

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


class _HiTANetTimeProjector(nn.Module):
    """
    Time embedding block following HiTANet Eq. (2)/(6):
      f_t = 1 - tanh((W * (delta/180) + b)^2)
      r_t = W_r f_t + b_r
      k_t = tanh(W_k o_t + b_k)
    """

    def __init__(self, hidden_dim: int, output_dim: int, post_activation: str | None = None):
        super().__init__()
        self.affine = nn.Linear(1, hidden_dim)
        self.proj = nn.Linear(hidden_dim, output_dim)
        self.post_activation = post_activation

    def forward(self, delta_days: torch.Tensor) -> torch.Tensor:
        scaled = delta_days / 180.0
        hidden = 1.0 - torch.tanh(torch.square(self.affine(scaled)))
        out = self.proj(hidden)
        if self.post_activation == "tanh":
            out = torch.tanh(out)
        elif self.post_activation == "relu":
            out = F.relu(out)
        return out


class HiTANetStructuredEncoder(nn.Module):
    """
    HiTANet-style structured backbone adapted to multimodal HACED inputs.

    Core equations follow HiTANet Section 4:
      e_t = W_e x_t + b_e                                 (Eq. 1)
      r_t = time_embed(delta_t)                           (Eq. 2)
      v_t = e_t + r_t
      [h_1, ..., h_T, h_*] = Transformer([v_1,...,v_T,v_*])  (Eq. 3)
      alpha = softmax(W_eta^T h_t + b_eta)                (Eq. 4)
      q = ReLU(W_q h_* + b_q)                             (Eq. 5)
      k_t = key_time_embed(delta_t)                       (Eq. 6)
      beta = softmax(q^T k_t / sqrt(s))                   (Eq. 7-8)
      z = softmax(W_z h_* + b_z) -> [z_alpha, z_beta]     (Eq. 9)
      gamma_t = alpha_t * z_alpha + beta_t * z_beta       (Eq. 10)
      gamma'_t = gamma_t / sum_j gamma_j                  (Eq. 11)
      h' = sum_t gamma'_t h_t                             (Eq. 12)
    """

    def __init__(
        self,
        num_icd_codes: int,
        num_lab_items: int,
        demo_input_dim: int,
        embed_dim: int = 64,
        time_attn_dim: int = 64,
        num_heads: int = 4,
        num_layers: int = 1,
        dropout: float = 0.3,
        max_visits: int = 50,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.time_attn_dim = time_attn_dim
        self.visit_input_dim = num_icd_codes + num_lab_items * 2 + demo_input_dim

        self.visit_proj = nn.Linear(self.visit_input_dim, embed_dim)
        self.time_embed = _HiTANetTimeProjector(hidden_dim=embed_dim, output_dim=embed_dim)
        self.key_time_embed = _HiTANetTimeProjector(
            hidden_dim=time_attn_dim,
            output_dim=time_attn_dim,
            post_activation="tanh",
        )
        self.overall_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        nn.init.normal_(self.overall_token, mean=0.0, std=0.02)

        self.positional = _SinusoidalPositionalEncoding(embed_dim, max_len=max_visits + 1)
        layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 4,
            dropout=dropout,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.dropout = nn.Dropout(dropout)

        self.local_attn = nn.Linear(embed_dim, 1)
        self.query_proj = nn.Linear(embed_dim, time_attn_dim)
        self.gate_proj = nn.Linear(embed_dim, 2)

    def forward(
        self,
        icd_seq: torch.Tensor,
        lab_seq: torch.Tensor,
        lab_mask: torch.Tensor,
        time_intervals: torch.Tensor,
        visit_mask: torch.Tensor,
        demo: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        bsz, num_visits, _ = icd_seq.shape
        visit_mask_bool = visit_mask.bool()

        demo_expand = demo.unsqueeze(1).expand(-1, num_visits, -1)
        lab_input = torch.cat([lab_seq * lab_mask, lab_mask], dim=-1)
        visit_input = torch.cat([icd_seq, lab_input, demo_expand], dim=-1)

        e = self.visit_proj(visit_input)
        r = self.time_embed(time_intervals)
        v = e + r

        overall_time = self.time_embed(torch.zeros(bsz, 1, 1, device=v.device, dtype=v.dtype))
        overall = self.overall_token.expand(bsz, -1, -1) + overall_time
        x = torch.cat([v, overall], dim=1)
        x = self.dropout(self.positional(x))

        mask_all = torch.cat(
            [
                visit_mask_bool,
                torch.ones((bsz, 1), dtype=torch.bool, device=visit_mask_bool.device),
            ],
            dim=1,
        )
        h_all = self.transformer(x, src_key_padding_mask=~mask_all)
        h_visits = h_all[:, :num_visits, :]
        h_star = h_all[:, num_visits, :]

        local_scores = self.local_attn(h_visits).squeeze(-1)
        local_scores = local_scores.masked_fill(~visit_mask_bool, -1e9)
        alpha = torch.softmax(local_scores, dim=-1) * visit_mask_bool.float()
        alpha = alpha / alpha.sum(dim=-1, keepdim=True).clamp_min(1e-6)

        q = F.relu(self.query_proj(h_star))
        k = self.key_time_embed(time_intervals)
        phi = torch.sum(q.unsqueeze(1) * k, dim=-1) / math.sqrt(float(self.time_attn_dim))
        phi = phi.masked_fill(~visit_mask_bool, -1e9)
        beta = torch.softmax(phi, dim=-1) * visit_mask_bool.float()
        beta = beta / beta.sum(dim=-1, keepdim=True).clamp_min(1e-6)

        z = torch.softmax(self.gate_proj(h_star), dim=-1)
        gamma = alpha * z[:, 0:1] + beta * z[:, 1:2]
        gamma = gamma * visit_mask_bool.float()
        gamma = gamma / gamma.sum(dim=-1, keepdim=True).clamp_min(1e-6)

        patient_state = torch.sum(gamma.unsqueeze(-1) * h_visits, dim=1)
        return {
            "visit_states": h_visits,
            "overall_state": h_star,
            "local_attention": alpha,
            "global_attention": beta,
            "fused_attention": gamma,
            "fusion_gate": z,
            "patient_state": patient_state,
        }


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
            # Information must pass an explicit lab mask; HACEDDataset supplies it.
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
                 trainable_layers: int = 0,
                 pretrained_kwargs: dict | None = None):
        super().__init__()
        from transformers import AutoModel
        self.model = AutoModel.from_pretrained(model_name, **(pretrained_kwargs or {}))
        self.trainable_layers = int(trainable_layers)
        if self.trainable_layers < 0:
            raise ValueError("trainable_layers must be nonnegative.")
        self.freeze = bool(freeze) and self.trainable_layers == 0
        if self.trainable_layers:
            layers = getattr(getattr(self.model, "encoder", None), "layer", None)
            if layers is None or self.trainable_layers > len(layers):
                raise ValueError(
                    f"Cannot unfreeze {self.trainable_layers} final encoder layers for {model_name}."
                )
            for p in self.model.parameters():
                p.requires_grad = False
            for layer in layers[-self.trainable_layers:]:
                for p in layer.parameters():
                    p.requires_grad = True
        elif freeze:
            for p in self.model.parameters():
                p.requires_grad = False
            self.model.eval()
        self.proj = nn.Linear(self.model.config.hidden_size, output_dim)

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze:
            self.model.eval()
        elif self.trainable_layers and mode:
            self.model.eval()
            for layer in self.model.encoder.layer[-self.trainable_layers:]:
                layer.train()
        return self

    def forward(self, input_ids, attention_mask):
        out = self.model(input_ids=input_ids, attention_mask=attention_mask)
        return self.proj(out.last_hidden_state[:, 0])
