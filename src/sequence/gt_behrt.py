from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.sequence.gt_behrt_dataset import (
    NODE_TYPE_ICD,
    NODE_TYPE_LAB,
    NODE_TYPE_OMR,
    NODE_TYPE_PAD,
    NODE_TYPE_VST,
)


EDGE_SELF = 0
EDGE_VST = 1
EDGE_ICD_ICD = 2
EDGE_LAB_LAB = 3
EDGE_OMR_OMR = 4
EDGE_MIXED = 5
EDGE_PAD = 6


class DenseGraphTransformerLayer(nn.Module):
    """Dense visit-graph Transformer layer following the GT-BEHRT conv block.

    The original notebook uses a PyG MessagePassing implementation where edge
    embeddings are added to keys and values before attention. This version keeps
    the same computation over small dense visit graphs to avoid a PyG dependency.
    """

    def __init__(self, dim: int, heads: int = 2, dropout: float = 0.2, edge_vocab_size: int = 7):
        super().__init__()
        self.dim = int(dim)
        self.heads = int(heads)
        if self.dim % self.heads != 0:
            raise ValueError(f"Graph dim={dim} must be divisible by heads={heads}.")
        self.head_dim = self.dim // self.heads
        self.dropout = float(dropout)
        self.norm1 = nn.LayerNorm(self.dim)
        self.norm2 = nn.LayerNorm(self.dim)
        self.q_proj = nn.Linear(self.dim, self.dim)
        self.k_proj = nn.Linear(self.dim, self.dim)
        self.v_proj = nn.Linear(self.dim, self.dim)
        self.edge_embed = nn.Embedding(int(edge_vocab_size), self.dim)
        self.edge_k_proj = nn.Linear(self.dim, self.dim, bias=False)
        self.edge_v_proj = nn.Linear(self.dim, self.dim, bias=False)
        self.out_proj = nn.Linear(self.dim, self.dim)
        self.ffn = nn.Sequential(
            nn.Linear(self.dim, self.dim),
            nn.GELU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.dim, self.dim),
            nn.Dropout(self.dropout),
        )

    def forward(self, x: torch.Tensor, node_mask: torch.Tensor, edge_types: torch.Tensor) -> torch.Tensor:
        bsz, num_nodes, _ = x.shape
        residual = x
        h = self.norm1(x)
        q = self.q_proj(h).view(bsz, num_nodes, self.heads, self.head_dim)
        k = self.k_proj(h).view(bsz, num_nodes, self.heads, self.head_dim)
        v = self.v_proj(h).view(bsz, num_nodes, self.heads, self.head_dim)

        edge = self.edge_embed(edge_types.clamp_min(0).clamp_max(self.edge_embed.num_embeddings - 1))
        edge_k = self.edge_k_proj(edge).view(bsz, num_nodes, num_nodes, self.heads, self.head_dim)
        edge_v = self.edge_v_proj(edge).view(bsz, num_nodes, num_nodes, self.heads, self.head_dim)

        q_i = q.unsqueeze(2)
        k_j = k.unsqueeze(1) + edge_k
        scores = (q_i * k_j).sum(dim=-1) / math.sqrt(float(self.head_dim))
        key_mask = node_mask[:, None, :, None].bool()
        scores = scores.masked_fill(~key_mask, -1e4)
        attn = torch.softmax(scores, dim=2)
        attn = F.dropout(attn, p=self.dropout, training=self.training)

        v_j = v.unsqueeze(1) + edge_v
        out = (attn.unsqueeze(-1) * v_j).sum(dim=2).reshape(bsz, num_nodes, self.dim)
        out = self.out_proj(out)
        out = F.dropout(out, p=self.dropout, training=self.training)
        x = residual + out
        x = x.masked_fill(~node_mask.unsqueeze(-1).bool(), 0.0)

        residual = x
        out = self.ffn(self.norm2(x))
        x = residual + out
        return x.masked_fill(~node_mask.unsqueeze(-1).bool(), 0.0)


class GTBEHRTGraphEncoder(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 108,
        num_layers: int = 3,
        num_heads: int = 2,
        dropout: float = 0.2,
        edge_vocab_size: int = 7,
        pad_token_id: int = 1,
    ):
        super().__init__()
        self.embed_dim = int(embed_dim)
        self.pad_token_id = int(pad_token_id)
        self.token_embedding = nn.Embedding(int(vocab_size), self.embed_dim, padding_idx=self.pad_token_id)
        self.layers = nn.ModuleList(
            [
                DenseGraphTransformerLayer(
                    dim=self.embed_dim,
                    heads=int(num_heads),
                    dropout=float(dropout),
                    edge_vocab_size=int(edge_vocab_size),
                )
                for _ in range(int(num_layers))
            ]
        )

    def forward(
        self,
        node_ids: torch.Tensor,
        node_type_ids: torch.Tensor,
        node_mask: torch.Tensor,
    ) -> torch.Tensor:
        edge_types = build_edge_types(node_type_ids, node_mask)
        x = self.token_embedding(node_ids)
        x = x.masked_fill(~node_mask.unsqueeze(-1).bool(), 0.0)
        for layer in self.layers:
            x = layer(x, node_mask=node_mask, edge_types=edge_types)
        return x[:, 0, :]


class GTBEHRTClassifier(nn.Module):
    """GT-BEHRT adapted to masked multi-horizon stroke prediction."""

    def __init__(
        self,
        vocab_size: int,
        num_horizons: int,
        max_visits: int = 50,
        graph_embed_dim: int = 108,
        graph_layers: int = 3,
        graph_heads: int = 2,
        graph_dropout: float = 0.2,
        hidden_size: int | None = None,
        temporal_layers: int = 6,
        temporal_heads: int = 12,
        intermediate_size: int = 512,
        dropout: float = 0.2,
        age_vocab_size: int = 103,
        time_vocab_size: int = 367,
        type_vocab_size: int = 11,
        pad_token_id: int = 1,
    ):
        super().__init__()
        self.graph_embed_dim = int(graph_embed_dim)
        self.hidden_size = int(hidden_size or self.graph_embed_dim * 5)
        if self.hidden_size != self.graph_embed_dim * 5:
            raise ValueError(
                "GT-BEHRT hidden_size must equal 5 * graph_embed_dim because the paper "
                "concatenates visit graph, type, position, age, and time embeddings."
            )
        if self.hidden_size % int(temporal_heads) != 0:
            raise ValueError(f"hidden_size={self.hidden_size} must be divisible by temporal_heads={temporal_heads}.")

        self.graph_encoder = GTBEHRTGraphEncoder(
            vocab_size=int(vocab_size),
            embed_dim=self.graph_embed_dim,
            num_layers=int(graph_layers),
            num_heads=int(graph_heads),
            dropout=float(graph_dropout),
            pad_token_id=int(pad_token_id),
        )
        self.type_embeddings = nn.Embedding(int(type_vocab_size), self.graph_embed_dim, padding_idx=0)
        self.age_embeddings = nn.Embedding.from_pretrained(
            sinusoidal_table(int(age_vocab_size), self.graph_embed_dim),
            freeze=False,
        )
        self.time_embeddings = nn.Embedding.from_pretrained(
            sinusoidal_table(int(time_vocab_size), self.graph_embed_dim),
            freeze=False,
        )
        self.pos_embeddings = nn.Embedding.from_pretrained(
            sinusoidal_table(int(max_visits), self.graph_embed_dim),
            freeze=False,
        )
        self.cls_token = nn.Parameter(torch.randn(1, 1, self.hidden_size) * 0.02)
        self.seq_layers = nn.Sequential(
            nn.LayerNorm(self.hidden_size),
            nn.Dropout(float(dropout)),
            nn.Linear(self.hidden_size, self.hidden_size),
            nn.GELU(),
            nn.Linear(self.hidden_size, self.hidden_size),
            nn.GELU(),
        )
        self.embedding_norm = nn.LayerNorm(self.hidden_size)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.hidden_size,
            nhead=int(temporal_heads),
            dim_feedforward=int(intermediate_size),
            dropout=float(dropout),
            activation="gelu",
            batch_first=True,
            norm_first=False,
        )
        self.temporal_encoder = nn.TransformerEncoder(encoder_layer, num_layers=int(temporal_layers))
        self.pooler = nn.Sequential(nn.Linear(self.hidden_size, self.hidden_size), nn.Tanh())
        self.dropout = nn.Dropout(float(dropout))
        self.classifier = nn.Linear(self.hidden_size, int(num_horizons))
        self._reset_parameters()

    def forward(
        self,
        node_ids: torch.Tensor,
        node_type_ids: torch.Tensor,
        node_mask: torch.Tensor,
        visit_mask: torch.Tensor,
        age_ids: torch.Tensor,
        time_ids: torch.Tensor,
        type_ids: torch.Tensor,
        pos_ids: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        bsz, max_visits, max_nodes = node_ids.shape
        flat_visit = bsz * max_visits
        graph_visit = self.graph_encoder(
            node_ids=node_ids.reshape(flat_visit, max_nodes),
            node_type_ids=node_type_ids.reshape(flat_visit, max_nodes),
            node_mask=node_mask.reshape(flat_visit, max_nodes),
        ).view(bsz, max_visits, self.graph_embed_dim)

        type_emb = self.type_embeddings(type_ids.clamp_min(0).clamp_max(self.type_embeddings.num_embeddings - 1))
        pos_emb = self.pos_embeddings(pos_ids.clamp_min(0).clamp_max(self.pos_embeddings.num_embeddings - 1))
        age_emb = self.age_embeddings(age_ids.clamp_min(0).clamp_max(self.age_embeddings.num_embeddings - 1))
        time_emb = self.time_embeddings(time_ids.clamp_min(0).clamp_max(self.time_embeddings.num_embeddings - 1))
        visit_embeddings = torch.cat([graph_visit, type_emb, pos_emb, age_emb, time_emb], dim=-1)

        cls_tokens = self.cls_token.expand(bsz, -1, -1)
        embeddings = torch.cat([cls_tokens, visit_embeddings], dim=1)
        embeddings = self.embedding_norm(self.seq_layers(embeddings))
        cls_mask = torch.ones((bsz, 1), dtype=torch.bool, device=visit_mask.device)
        temporal_mask = torch.cat([cls_mask, visit_mask.bool()], dim=1)
        encoded = self.temporal_encoder(embeddings, src_key_padding_mask=~temporal_mask)
        pooled = self.pooler(encoded[:, 0, :])
        logits = self.classifier(self.dropout(pooled))
        return {
            "logits": logits,
            "visit_embeddings": graph_visit,
            "patient_embedding": pooled,
        }

    def _reset_parameters(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.trunc_normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)


def build_edge_types(node_type_ids: torch.Tensor, node_mask: torch.Tensor) -> torch.Tensor:
    src = node_type_ids.unsqueeze(2)
    dst = node_type_ids.unsqueeze(1)
    edge = torch.full_like(src.expand(-1, -1, node_type_ids.size(1)), EDGE_MIXED)
    valid = node_mask.unsqueeze(2).bool() & node_mask.unsqueeze(1).bool()
    same = src == dst

    node_count = node_type_ids.size(1)
    eye = torch.eye(node_count, dtype=torch.bool, device=node_type_ids.device).unsqueeze(0)
    edge = torch.where(eye & valid, torch.full_like(edge, EDGE_SELF), edge)
    has_vst = (src == NODE_TYPE_VST) | (dst == NODE_TYPE_VST)
    edge = torch.where(has_vst & valid & ~eye, torch.full_like(edge, EDGE_VST), edge)
    edge = torch.where(same & (src == NODE_TYPE_ICD) & valid & ~eye, torch.full_like(edge, EDGE_ICD_ICD), edge)
    edge = torch.where(same & (src == NODE_TYPE_LAB) & valid & ~eye, torch.full_like(edge, EDGE_LAB_LAB), edge)
    edge = torch.where(same & (src == NODE_TYPE_OMR) & valid & ~eye, torch.full_like(edge, EDGE_OMR_OMR), edge)
    edge = torch.where(~valid | (src == NODE_TYPE_PAD) | (dst == NODE_TYPE_PAD), torch.full_like(edge, EDGE_PAD), edge)
    return edge


def sinusoidal_table(num_embeddings: int, dim: int) -> torch.Tensor:
    table = torch.zeros(int(num_embeddings), int(dim), dtype=torch.float32)
    if num_embeddings <= 0 or dim <= 0:
        return table
    positions = torch.arange(num_embeddings, dtype=torch.float32).unsqueeze(1)
    div_term = torch.exp(torch.arange(0, dim, 2, dtype=torch.float32) * (-math.log(10000.0) / float(dim)))
    table[:, 0::2] = torch.sin(positions * div_term)
    if dim > 1:
        table[:, 1::2] = torch.cos(positions * div_term[: table[:, 1::2].shape[1]])
    return table
