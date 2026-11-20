"""Visit sequence baselines; no HACED model, dataset or trainer."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence

from src.baselines.hitanet import HiTANetClassifier
from src.baselines.lstm import LSTMClassifier


class SequenceModel(nn.Module):
    def __init__(self, kind: str, input_dim: int, hidden: int, max_visits: int):
        super().__init__()
        self.kind = kind
        self.project = nn.Sequential(
            nn.Linear(input_dim, hidden), nn.ReLU(), nn.Dropout(0.2)
        )
        if kind == "gru":
            self.core = nn.GRU(hidden, hidden, batch_first=True)
            self.head = nn.Linear(hidden, 1)
        elif kind == "lstm":
            self.core = LSTMClassifier(
                hidden, 0, hidden_dim=hidden, num_classes=1, dropout=0.2
            )
        elif kind == "hitanet":
            self.core = HiTANetClassifier(
                hidden,
                0,
                num_classes=1,
                hidden_dim=hidden,
                time_hidden_dim=16,
                key_hidden_dim=16,
                time_attn_dim=16,
                num_heads=4,
                num_layers=1,
                ff_dim=hidden * 2,
                dropout=0.2,
                max_visits=max_visits,
                time_scale=1.0,
                use_static=False,
            )
        elif kind == "retain":
            self.alpha_gru = nn.GRU(hidden, hidden, batch_first=True)
            self.beta_gru = nn.GRU(hidden, hidden, batch_first=True)
            self.alpha = nn.Linear(hidden, 1)
            self.beta = nn.Linear(hidden, hidden)
            self.head = nn.Linear(hidden, 1)
        else:
            raise ValueError("Unsupported sequence model")

    def forward(self, x, lengths, gaps):
        z = self.project(x)
        if self.kind == "gru":
            packed = pack_padded_sequence(
                z, lengths.cpu(), batch_first=True, enforce_sorted=False
            )
            _, hidden = self.core(packed)
            return self.head(hidden[-1]).squeeze(-1)
        if self.kind == "lstm":
            return self.core(z, lengths).squeeze(-1)
        if self.kind == "hitanet":
            # Chronological elapsed time between observed discharges; gap to
            # index is separately included in each visit vector.
            elapsed = (gaps[:, :1] - gaps).clamp(min=0)
            return self.core(z, lengths, times=elapsed).squeeze(-1)
        # Reverse-time two-level attention; an adaptation, not the authors' code.
        reverse = torch.stack(
            [
                torch.cat((z[i, : int(n)].flip(0), z[i, int(n) :]), dim=0)
                for i, n in enumerate(lengths)
            ]
        )
        a, _ = self.alpha_gru(reverse)
        b, _ = self.beta_gru(reverse)
        mask = torch.arange(z.shape[1], device=z.device)[None, :] < lengths[:, None]
        weights = torch.softmax(
            self.alpha(a).squeeze(-1).masked_fill(~mask, -1e9), dim=1
        )
        context = (weights[:, :, None] * torch.tanh(self.beta(b)) * reverse).sum(dim=1)
        return self.head(context).squeeze(-1)
