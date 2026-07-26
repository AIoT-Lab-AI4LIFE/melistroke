"""Attention pooling used to fuse visit states with clinical note tokens."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class AttentionPooling(nn.Module):
    """Cross-attention pooling for patient, visit, and token representations."""

    def __init__(self, q_dim: int, kv_dim: int, out_dim: int):
        super().__init__()
        self.query = nn.Linear(q_dim, out_dim)
        self.key = nn.Linear(kv_dim, out_dim)
        self.value = nn.Linear(kv_dim, out_dim)
        self.scale = out_dim**0.5

    @staticmethod
    def _masked_softmax(scores: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        if mask is None:
            return F.softmax(scores, dim=-1)
        mask = mask.bool()
        scores = scores.masked_fill(~mask, -1e9)
        weights = F.softmax(scores, dim=-1) * mask.float()
        return weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-6)

    def forward(
        self,
        query: torch.Tensor,
        kv_tokens: torch.Tensor,
        mask: torch.Tensor | None = None,
        return_weights: bool = False,
    ):
        if query.dim() == 2 and kv_tokens.dim() == 3:
            q = self.query(query).unsqueeze(1)
            k = self.key(kv_tokens)
            v = self.value(kv_tokens)
            scores = torch.bmm(q, k.transpose(1, 2)) / self.scale
            if mask is not None:
                mask = mask.unsqueeze(1)
            weights = self._masked_softmax(scores, mask)
            pooled = torch.bmm(weights, v).squeeze(1)
            return (pooled, weights.squeeze(1)) if return_weights else pooled

        if query.dim() == 3 and kv_tokens.dim() == 3:
            q = self.query(query)
            k = self.key(kv_tokens)
            v = self.value(kv_tokens)
            scores = torch.einsum("btd,bsd->bts", q, k) / self.scale
            if mask is not None:
                mask = mask.unsqueeze(1).expand(-1, query.size(1), -1)
            weights = self._masked_softmax(scores, mask)
            pooled = torch.einsum("bts,bsd->btd", weights, v)
            return (pooled, weights) if return_weights else pooled

        if query.dim() == 3 and kv_tokens.dim() == 4:
            q = self.query(query)
            k = self.key(kv_tokens)
            v = self.value(kv_tokens)
            scores = torch.einsum("btd,btsd->bts", q, k) / self.scale
            weights = self._masked_softmax(scores, mask)
            pooled = torch.einsum("bts,btsd->btd", weights, v)
            return (pooled, weights) if return_weights else pooled

        raise ValueError(
            f"Unsupported attention shapes: query={tuple(query.shape)}, "
            f"kv_tokens={tuple(kv_tokens.shape)}"
        )
