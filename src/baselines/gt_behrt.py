"""GT-BEHRT, ported from ``src/sequence`` on `main` and run on the HACED harness.

Two pieces are copied verbatim from the branch that produced the paper's
MIMIC-IV numbers, with only import paths changed:

  * ``GTBEHRTVisitTokenizer`` from ``src/sequence/gt_behrt_dataset.py`` -- turns
    a visit's structured feature row into medical-code graph nodes. ICD slots
    become code nodes directly; continuous labs become train-fitted quantile-bin
    nodes, so a lab value is a *token*, not a number.
  * ``GTBEHRTClassifier`` and its graph encoder from ``src/sequence/gt_behrt.py``.

The tokenizer holds fitted state (the vocabulary and the bin edges), so it must
be fitted on the training fold only -- exactly like the lab z-scoring statistics
and the ODE-GAT adjacency already are in ``run_baselines.py``. Fitting it on the
full cohort would leak the test distribution into the vocabulary.

The OMR node type is kept so the file stays a faithful copy, but the eICU
cohorts carry no OMR channel and pass ``include_omr_bins=False``.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


GTBEHRT_VST_TOKEN = "<VST>"
GTBEHRT_PAD_TOKEN = "<PAD>"

NODE_TYPE_PAD = 0
NODE_TYPE_VST = 1
NODE_TYPE_ICD = 2
NODE_TYPE_LAB = 3
NODE_TYPE_OMR = 4


@dataclass
class _ValueFeature:
    feature_name: str
    value_index: int
    mask_index: int | None
    token_prefix: str
    node_type: int


@dataclass
class GTBEHRTVisitTokenizer:
    """Fit and apply GT-BEHRT visit-graph tokens on the v2.1 structured tensor.

    The original GT-BEHRT code builds one graph per visit from medical-code nodes
    plus a virtual visit node. For our fair structured benchmark, ICD features are
    used directly as code nodes and continuous labs/OMR vitals are converted to
    train-fitted quantile-bin code nodes.
    """

    feature_names: list[str]
    static_feature_names: list[str] | None = None
    max_nodes_per_visit: int = 32
    num_value_bins: int = 10
    include_icd: bool = True
    include_lab_bins: bool = True
    include_omr_bins: bool = True
    min_values_for_bins: int = 8
    vocab: dict[str, int] = field(default_factory=dict)
    token_node_types: dict[str, int] = field(default_factory=dict)
    value_bin_edges: dict[str, list[float]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.feature_names = [str(name) for name in self.feature_names]
        self.static_feature_names = [str(name) for name in (self.static_feature_names or [])]
        self.max_nodes_per_visit = int(self.max_nodes_per_visit)
        self.num_value_bins = int(self.num_value_bins)
        if self.max_nodes_per_visit < 2:
            raise ValueError("GT-BEHRT requires max_nodes_per_visit >= 2.")
        if not self.vocab:
            self.vocab = {GTBEHRT_VST_TOKEN: 0, GTBEHRT_PAD_TOKEN: 1}
            self.token_node_types = {
                GTBEHRT_VST_TOKEN: NODE_TYPE_VST,
                GTBEHRT_PAD_TOKEN: NODE_TYPE_PAD,
            }
        self._feature_index = {name: i for i, name in enumerate(self.feature_names)}
        self._icd_features = self._resolve_icd_features()
        self._value_features = self._resolve_value_features()

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    @property
    def pad_token_id(self) -> int:
        return self.vocab[GTBEHRT_PAD_TOKEN]

    @property
    def vst_token_id(self) -> int:
        return self.vocab[GTBEHRT_VST_TOKEN]

    def fit(self, X_seq: np.ndarray, lengths: np.ndarray) -> "GTBEHRTVisitTokenizer":
        X = np.asarray(X_seq)
        L = np.asarray(lengths, dtype=np.int64)
        if X.ndim != 3:
            raise ValueError(f"Expected X_seq with shape [N,T,F], got {X.shape}.")
        if X.shape[2] != len(self.feature_names):
            raise ValueError(
                f"Feature metadata length {len(self.feature_names)} does not match X_seq dim {X.shape[2]}."
            )

        if self.include_icd:
            for token, _ in self._icd_features:
                self._add_token(token, NODE_TYPE_ICD)

        for item in self._value_features:
            values = self._collect_values(X, L, item)
            if values.size == 0:
                continue
            edges = self._fit_edges(values)
            self.value_bin_edges[item.feature_name] = [float(v) for v in edges.tolist()]
            for bin_idx in range(len(edges) + 1):
                self._add_token(f"{item.token_prefix}::bin_{bin_idx}", item.node_type)
        return self

    def encode_sequence(
        self,
        seq: np.ndarray,
        length: int,
        static: np.ndarray | None = None,
        times_days: np.ndarray | None = None,
    ) -> dict[str, np.ndarray]:
        seq = np.asarray(seq)
        max_visits = int(seq.shape[0])
        node_ids = np.full(
            (max_visits, self.max_nodes_per_visit),
            self.pad_token_id,
            dtype=np.int64,
        )
        node_type_ids = np.zeros_like(node_ids, dtype=np.int64)
        node_mask = np.zeros_like(node_ids, dtype=np.bool_)
        visit_mask = np.zeros((max_visits,), dtype=np.bool_)
        age_ids = np.zeros((max_visits,), dtype=np.int64)
        time_ids = np.zeros((max_visits,), dtype=np.int64)
        type_ids = np.zeros((max_visits,), dtype=np.int64)
        pos_ids = np.arange(max_visits, dtype=np.int64)

        static = None if static is None else np.asarray(static, dtype=np.float32)
        age_id = self._age_id(static)
        usable_len = min(max(int(length), 0), max_visits)
        for t in range(max_visits):
            node_ids[t, 0] = self.vst_token_id
            node_type_ids[t, 0] = NODE_TYPE_VST
            node_mask[t, 0] = True
            age_ids[t] = age_id
            pos_ids[t] = min(t, max_visits - 1)
            if t >= usable_len:
                continue
            visit_mask[t] = True
            type_ids[t] = 1
            if times_days is not None and t < len(times_days):
                time_ids[t] = self._clip_id(times_days[t], upper=366)
            tokens = self._visit_tokens(seq[t])
            for dst, (token_id, node_type) in enumerate(tokens[: self.max_nodes_per_visit - 1], start=1):
                node_ids[t, dst] = token_id
                node_type_ids[t, dst] = node_type
                node_mask[t, dst] = True

        return {
            "node_ids": node_ids,
            "node_type_ids": node_type_ids,
            "node_mask": node_mask,
            "visit_mask": visit_mask,
            "age_ids": age_ids,
            "time_ids": time_ids,
            "type_ids": type_ids,
            "pos_ids": pos_ids,
        }

    def dump_metadata(self, path: str | Path) -> None:
        payload = asdict(self)
        payload["vocab_size"] = self.vocab_size
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with Path(path).open("w") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)

    def _resolve_icd_features(self) -> list[tuple[str, int]]:
        if not self.include_icd:
            return []
        out = []
        for idx, name in enumerate(self.feature_names):
            if name.startswith("icd::"):
                out.append((name, idx))
        return out

    def _resolve_value_features(self) -> list[_ValueFeature]:
        out: list[_ValueFeature] = []
        if self.include_lab_bins:
            out.extend(
                self._resolve_group_features(
                    value_prefix="lab::",
                    mask_prefix="lab_mask::",
                    token_group="lab",
                    node_type=NODE_TYPE_LAB,
                )
            )
        if self.include_omr_bins:
            out.extend(
                self._resolve_group_features(
                    value_prefix="omr::",
                    mask_prefix="omr_mask::",
                    token_group="omr",
                    node_type=NODE_TYPE_OMR,
                )
            )
        return out

    def _resolve_group_features(
        self,
        value_prefix: str,
        mask_prefix: str,
        token_group: str,
        node_type: int,
    ) -> list[_ValueFeature]:
        out = []
        for value_name, value_idx in self._feature_index.items():
            if not value_name.startswith(value_prefix):
                continue
            short_name = value_name.removeprefix(value_prefix)
            mask_idx = self._feature_index.get(f"{mask_prefix}{short_name}")
            out.append(
                _ValueFeature(
                    feature_name=value_name,
                    value_index=value_idx,
                    mask_index=mask_idx,
                    token_prefix=f"{token_group}::{short_name}",
                    node_type=node_type,
                )
            )
        return out

    def _collect_values(self, X: np.ndarray, lengths: np.ndarray, item: _ValueFeature) -> np.ndarray:
        values = []
        for row_idx, length in enumerate(lengths.astype(np.int64).tolist()):
            if length <= 0:
                continue
            visit_values = X[row_idx, : int(length), item.value_index]
            if item.mask_index is not None:
                valid = X[row_idx, : int(length), item.mask_index] > 0.5
            else:
                valid = np.isfinite(visit_values) & (np.abs(visit_values) > 1e-12)
            if valid.any():
                values.append(visit_values[valid])
        if not values:
            return np.zeros((0,), dtype=np.float32)
        return np.concatenate(values).astype(np.float32)

    def _fit_edges(self, values: np.ndarray) -> np.ndarray:
        values = values[np.isfinite(values)]
        if values.size < max(2, int(self.min_values_for_bins)):
            return np.asarray([], dtype=np.float32)
        quantiles = np.linspace(0.0, 1.0, int(self.num_value_bins) + 1)[1:-1]
        edges = np.quantile(values, quantiles).astype(np.float32)
        return np.unique(edges)

    def _visit_tokens(self, visit: np.ndarray) -> list[tuple[int, int]]:
        out: list[tuple[int, int]] = []
        if self.include_icd:
            for token, idx in self._icd_features:
                if float(visit[idx]) > 0.5:
                    out.append((self.vocab[token], NODE_TYPE_ICD))
        for item in self._value_features:
            edges = self.value_bin_edges.get(item.feature_name)
            if edges is None:
                continue
            value = float(visit[item.value_index])
            if not np.isfinite(value):
                continue
            if item.mask_index is not None and float(visit[item.mask_index]) <= 0.5:
                continue
            if item.mask_index is None and abs(value) <= 1e-12:
                continue
            bin_idx = int(np.digitize(value, np.asarray(edges, dtype=np.float32), right=False))
            token = f"{item.token_prefix}::bin_{bin_idx}"
            token_id = self.vocab.get(token)
            if token_id is not None:
                out.append((token_id, item.node_type))
        return out

    def _add_token(self, token: str, node_type: int) -> None:
        if token in self.vocab:
            return
        self.vocab[token] = len(self.vocab)
        self.token_node_types[token] = int(node_type)

    def _age_id(self, static: np.ndarray | None) -> int:
        if static is None or "age_norm" not in self.static_feature_names:
            return 0
        idx = self.static_feature_names.index("age_norm")
        if idx >= len(static):
            return 0
        return self._clip_id(float(static[idx]) * 100.0, upper=102)

    @staticmethod
    def _clip_id(value: float, upper: int) -> int:
        if not np.isfinite(value):
            return 0
        return int(np.clip(round(float(value)), 0, int(upper)))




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
