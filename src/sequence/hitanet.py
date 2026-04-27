import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class _SinusoidalPositionalEncoding(nn.Module):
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
    HiTANet Eq. (2)/(6):
      f_t = 1 - tanh((W * (delta / 180) + b)^2)
      r_t = W_r f_t + b_r
      k_t = tanh(W_k o_t + b_k)
    """

    def __init__(
        self,
        hidden_dim: int,
        output_dim: int,
        post_activation: str | None = None,
    ):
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


class HiTANetClassifier(nn.Module):
    """
    Standalone HiTANet baseline adapted to the shared structured benchmark.

    Core paper concepts kept intact:
    - visit embedding + time embedding
    - one-layer Transformer over visits plus an overall token
    - local visit attention
    - global time-aware key-query attention
    - dynamic fusion of local/global attention
    - patient representation from fused visit weights
    """

    def __init__(
        self,
        input_dim: int,
        static_dim: int,
        num_classes: int,
        hidden_dim: int = 256,
        time_hidden_dim: int = 64,
        key_hidden_dim: int = 64,
        time_attn_dim: int = 64,
        num_heads: int = 4,
        num_layers: int = 1,
        ff_dim: int = 1024,
        dropout: float = 0.5,
        max_visits: int = 50,
        time_scale: float = 365.0,
        time_feature_index: int | None = None,
        use_static: bool = True,
    ):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.time_attn_dim = int(time_attn_dim)
        self.time_scale = float(time_scale) if time_scale else 1.0
        self.time_feature_index = None if time_feature_index is None else int(time_feature_index)
        self.use_static = bool(use_static)

        visit_input_dim = int(input_dim)
        if self.time_feature_index is not None:
            visit_input_dim -= 1
        if visit_input_dim <= 0:
            raise ValueError(
                "HiTANet requires at least one non-time visit feature after removing the "
                "configured time feature."
            )

        self.visit_proj = nn.Linear(visit_input_dim, self.hidden_dim)
        self.time_embed = _HiTANetTimeProjector(
            hidden_dim=int(time_hidden_dim),
            output_dim=self.hidden_dim,
        )
        self.key_time_embed = _HiTANetTimeProjector(
            hidden_dim=int(key_hidden_dim),
            output_dim=self.time_attn_dim,
            post_activation="tanh",
        )

        self.overall_token = nn.Parameter(torch.zeros(1, 1, self.hidden_dim))
        nn.init.normal_(self.overall_token, mean=0.0, std=0.02)

        self.positional = _SinusoidalPositionalEncoding(
            embed_dim=self.hidden_dim,
            max_len=int(max_visits) + 1,
        )
        layer = nn.TransformerEncoderLayer(
            d_model=self.hidden_dim,
            nhead=int(num_heads),
            dim_feedforward=int(ff_dim),
            dropout=float(dropout),
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=int(num_layers))
        self.input_dropout = nn.Dropout(float(dropout))

        self.local_attn = nn.Linear(self.hidden_dim, 1)
        self.query_proj = nn.Linear(self.hidden_dim, self.time_attn_dim)
        self.gate_proj = nn.Linear(self.hidden_dim, 2)

        pred_dim = self.hidden_dim + (int(static_dim) if self.use_static else 0)
        self.pred_dropout = nn.Dropout(float(dropout))
        self.classifier = nn.Linear(pred_dim, int(num_classes))

    def _strip_time_feature(self, x_seq: torch.Tensor) -> torch.Tensor:
        if self.time_feature_index is None:
            return x_seq
        idx = self.time_feature_index
        return torch.cat([x_seq[:, :, :idx], x_seq[:, :, idx + 1 :]], dim=-1)

    def _build_reverse_time_to_last(
        self,
        lengths: torch.Tensor,
        times: torch.Tensor | None,
        seq_len: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        if times is None:
            steps = torch.arange(seq_len, device=device, dtype=dtype).unsqueeze(0)
            last_steps = (lengths.to(dtype) - 1.0).clamp(min=0.0).unsqueeze(1)
            reverse = (last_steps - steps).clamp(min=0.0)
            return reverse.unsqueeze(-1)

        if times.dim() == 3:
            times = times.squeeze(-1)
        times = times.to(device=device, dtype=dtype)

        last_idx = (lengths - 1).clamp(min=0)
        last_time = times[torch.arange(times.size(0), device=device), last_idx].unsqueeze(1)
        reverse = (last_time - times).clamp(min=0.0)
        reverse = reverse * self.time_scale
        return reverse.unsqueeze(-1)

    def forward(
        self,
        x_seq: torch.Tensor,
        lengths: torch.Tensor,
        x_static: torch.Tensor | None = None,
        times: torch.Tensor | None = None,
        return_explanations: bool = False,
    ) -> torch.Tensor:
        bsz, seq_len, _ = x_seq.shape
        device = x_seq.device
        dtype = x_seq.dtype

        visit_mask = torch.arange(seq_len, device=device).unsqueeze(0) < lengths.unsqueeze(1)

        visit_input = self._strip_time_feature(x_seq)
        e = self.visit_proj(visit_input)

        delta_days = self._build_reverse_time_to_last(
            lengths=lengths,
            times=times,
            seq_len=seq_len,
            device=device,
            dtype=dtype,
        )
        delta_days = delta_days * visit_mask.unsqueeze(-1).to(dtype)

        r = self.time_embed(delta_days)
        v = e + r

        overall_time = self.time_embed(torch.zeros(bsz, 1, 1, device=device, dtype=dtype))
        overall = self.overall_token.expand(bsz, -1, -1) + overall_time

        x = torch.cat([v, overall], dim=1)
        x = self.input_dropout(self.positional(x))

        mask_all = torch.cat(
            [visit_mask, torch.ones((bsz, 1), dtype=torch.bool, device=device)],
            dim=1,
        )
        h_all = self.transformer(x, src_key_padding_mask=~mask_all)
        h_visits = h_all[:, :seq_len, :]
        h_star = h_all[:, seq_len, :]

        local_scores = self.local_attn(h_visits).squeeze(-1)
        local_scores = local_scores.masked_fill(~visit_mask, -1e9)
        alpha = torch.softmax(local_scores, dim=-1) * visit_mask.float()
        alpha = alpha / alpha.sum(dim=-1, keepdim=True).clamp_min(1e-6)

        q = F.relu(self.query_proj(h_star))
        k = self.key_time_embed(delta_days)
        phi = torch.sum(q.unsqueeze(1) * k, dim=-1) / math.sqrt(float(self.time_attn_dim))
        phi = phi.masked_fill(~visit_mask, -1e9)
        beta = torch.softmax(phi, dim=-1) * visit_mask.float()
        beta = beta / beta.sum(dim=-1, keepdim=True).clamp_min(1e-6)

        z = torch.softmax(self.gate_proj(h_star), dim=-1)
        gamma = alpha * z[:, 0:1] + beta * z[:, 1:2]
        gamma = gamma * visit_mask.float()
        gamma = gamma / gamma.sum(dim=-1, keepdim=True).clamp_min(1e-6)

        patient_state = torch.sum(gamma.unsqueeze(-1) * h_visits, dim=1)
        if self.use_static and x_static is not None:
            patient_state = torch.cat([patient_state, x_static], dim=-1)

        logits = self.classifier(self.pred_dropout(patient_state))
        if not return_explanations:
            return logits
        return {
            "logits": logits,
            "patient_state": patient_state,
            "visit_states": h_visits,
            "local_attention": alpha,
            "global_attention": beta,
            "fused_attention": gamma,
            "fusion_gate": z,
        }
