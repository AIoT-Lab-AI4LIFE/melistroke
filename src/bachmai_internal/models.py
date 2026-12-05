"""Causal state/innovation model and isolated adapters around repository cores."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pack_padded_sequence
from torch.utils.checkpoint import checkpoint

from src.bachmai_internal.original import ORIGINAL_BINARY, HACEDOriginalBinary
from src.baselines.carer import DemographicEncoder, ICDSequenceEncoder, LabValueEncoder
from src.baselines.ethos import EthosTransformerLM
from src.baselines.gt_behrt import GTBEHRTClassifier
from src.baselines.hitanet import HiTANetClassifier
from src.baselines.kedgn import KEDGNClassifier
from src.baselines.lstm import LSTMClassifier
from src.baselines.ode_gat import ODEGATClassifier
from src.baselines.tft_bce import TemporalFusionCore
from src.haced.attention import AttentionPooling


def masked_pool(x, scores, mask):
    w = torch.softmax(scores.masked_fill(~mask, -1e9), -1) * mask
    w = w / w.sum(-1, keepdim=True).clamp_min(1e-8)
    return (w[..., None] * x).sum(1), w


class VisitFusion(nn.Module):
    """Visit-local structured query over frozen segment means, exact no-note path."""

    def __init__(self, structured_dim, note_dim, hidden, dropout):
        super().__init__()
        self.struct = nn.Linear(structured_dim, hidden)
        self.key = nn.Linear(note_dim, hidden, bias=False)
        self.value = nn.Linear(note_dim, hidden, bias=False)
        self.query = nn.Linear(hidden, hidden, bias=False)
        self.norm = nn.LayerNorm(hidden)
        self.drop = nn.Dropout(dropout)
        self.hidden = hidden

    def attention_context(self, b):
        s = self.struct(b["struct"])
        key = self.key(b["chunks"])
        val = self.value(b["chunks"])
        scores = (self.query(s)[..., None, :] * key).sum(-1) / (self.hidden**0.5)
        scores = scores + torch.log(b["chunk_mass"].clamp_min(1))
        mask = b["chunk_mask"]
        weights = torch.softmax(scores.masked_fill(~mask, -1e9), -1) * mask
        weights = weights / weights.sum(-1, keepdim=True).clamp_min(1e-8)
        context = (weights[..., None] * val).sum(-2)
        return s, context

    def forward(self, b):
        s, context = self.attention_context(b)
        return self.drop(self.norm(s + context)) * b["mask"][..., None]

    def note_only(self, b):
        _, context = self.attention_context(b)
        available = b["chunk_mask"].any(-1) & b["mask"]
        return self.drop(self.norm(context)) * available[..., None]


class HACEDInternal(nn.Module):
    tag = "haced-internal"

    def __init__(
        self,
        structured_dim,
        note_dim,
        hidden=32,
        dropout=0.2,
        variant="haced-internal",
        *,
        num_outputs=1,
    ):
        super().__init__()
        self.variant = variant
        self.encoder = VisitFusion(structured_dim, note_dim, hidden, dropout)
        self.gru = nn.GRU(hidden + 1, hidden, batch_first=True)
        self.state_score = nn.Linear(hidden, 1)
        self.expected = nn.Sequential(
            nn.Linear(hidden + 1, hidden),
            nn.Tanh(),
            nn.Linear(hidden, structured_dim + note_dim),
        )
        self.innovation = nn.Sequential(
            nn.Linear(structured_dim + note_dim, hidden), nn.LayerNorm(hidden)
        )
        self.ordinary = (
            nn.Linear(hidden, hidden) if variant == "haced-ordinary-residual" else None
        )
        self.recent = (
            nn.Linear(hidden, hidden)
            if variant in {"haced-recent", "haced-ordinary-residual"}
            else None
        )
        self.dual = (
            nn.GRU(hidden, hidden, batch_first=True)
            if variant == "haced-dual"
            else None
        )
        self.innovation_score = nn.Linear(hidden, 1)
        self.decay = nn.Parameter(torch.tensor(-2.0))
        self.state_norm = nn.LayerNorm(hidden)
        self.gate = nn.Sequential(
            nn.Linear(2 * hidden + 2, hidden), nn.Tanh(), nn.Linear(hidden, 1)
        )
        self.head = nn.Linear(hidden, num_outputs)
        self.bypass = (
            nn.Linear(3 * hidden, num_outputs) if variant == "haced-bypass" else None
        )
        if variant == "haced-state-only":
            for module in [self.innovation, self.innovation_score, self.gate]:
                module.requires_grad_(False)
            self.decay.requires_grad_(False)
        if variant in {"haced-dual", "haced-recent", "haced-ordinary-residual"}:
            self.innovation.requires_grad_(False)
        if variant == "haced-fixed-gate":
            self.gate.requires_grad_(False)
        if variant == "haced-bypass":
            self.head.requires_grad_(False)

    def prefix_states(self, b):
        h = self.encoder(b)
        dt = (torch.log1p(b["dt"]) / 6)[..., None]
        c, _ = self.gru(torch.cat((h, dt), -1))
        previous = torch.cat((torch.zeros_like(c[:, :1]), c[:, :-1]), 1)
        expected = self.expected(torch.cat((previous, dt), -1))
        delta = (b["anchor"] - expected.detach()) * b["anchor_valid"]
        return h, c, expected, delta, previous

    def forward(self, b, gate_override=None, zero_stream=None):
        h, c, expected, delta, previous = self.prefix_states(b)
        mask = b["mask"]
        imask = mask.clone()
        imask &= b["innovation_mask"]
        imask[:, 0] = False
        state, _ = masked_pool(c, self.state_score(c).squeeze(-1), mask)
        state = self.state_norm(state)
        a = self.innovation(delta)
        if self.variant == "haced-ordinary-residual":
            a = self.recent(h - self.ordinary(previous))
        if self.variant == "haced-recent":
            a = self.recent(h)
        if self.variant == "haced-dual":
            a, _ = self.dual(h)
        recency = b["times"].gather(1, (b["lengths"] - 1)[:, None]) - b["times"]
        scores = self.innovation_score(a).squeeze(-1) - F.softplus(
            self.decay
        ) * torch.log1p(recency.clamp_min(0))
        innovation, _ = masked_pool(a, scores, imask)
        available = imask.any(-1)
        n = torch.log1p(b["lengths"].float())[:, None]
        span = torch.log1p(b["times"].gather(1, (b["lengths"] - 1)[:, None])) / 6
        alpha = torch.sigmoid(
            self.gate(torch.cat((state, innovation, n, span), -1))
        ).squeeze(-1)
        if self.variant == "haced-fixed-gate":
            alpha = torch.full_like(alpha, 0.5)
        if gate_override is not None:
            alpha = torch.full_like(alpha, float(gate_override))
        alpha = torch.where(available, alpha, torch.ones_like(alpha))
        if self.variant in {"haced-state-only", "shared-backbone"}:
            alpha = torch.ones_like(alpha)
        if zero_stream == "state":
            state = torch.zeros_like(state)
        if zero_stream == "innovation":
            innovation = torch.zeros_like(innovation)
        mixture = alpha[:, None] * state + (1 - alpha[:, None]) * innovation
        logit = (
            self.head(mixture)
            if self.bypass is None
            else self.bypass(torch.cat((mixture, state, innovation), -1))
        ).squeeze(-1)
        valid = b["anchor_valid"] * imask[..., None]
        errors = (
            F.smooth_l1_loss(expected, b["anchor"], reduction="none") * valid
        ).sum(-1) / valid.sum(-1).clamp_min(1)
        pair_weight = b.get("pair_weight", imask.float()) * imask
        denominator = (
            b["pair_normalizer"] * len(mask)
            if "pair_normalizer" in b
            else pair_weight.sum().clamp_min(1)
        )
        pred_loss = (errors * pair_weight).sum() / denominator
        return {
            "logits": logit,
            "prediction_loss": pred_loss,
            "gate": alpha,
            "innovation_available": available,
            "state": state,
            "innovation": innovation,
            "expected": expected,
            "delta": delta,
        }


class SharedBackbone(nn.Module):
    """Same local fusion and causal prefix-prediction task, one predictive stream."""

    def __init__(self, structured_dim, note_dim, hidden, dropout):
        super().__init__()
        self.encoder = VisitFusion(structured_dim, note_dim, hidden, dropout)
        self.gru = nn.GRU(hidden + 1, hidden, batch_first=True)
        self.score = nn.Linear(hidden, 1)
        self.head = nn.Linear(hidden, 1)
        self.expected = nn.Sequential(
            nn.Linear(hidden + 1, hidden),
            nn.Tanh(),
            nn.Linear(hidden, structured_dim + note_dim),
        )

    def forward(self, b):
        h = self.encoder(b)
        dt = (torch.log1p(b["dt"]) / 6)[..., None]
        c, _ = self.gru(torch.cat((h, dt), -1))
        z, _ = masked_pool(c, self.score(c).squeeze(-1), b["mask"])
        prev = torch.cat((torch.zeros_like(c[:, :1]), c[:, :-1]), 1)
        expected = self.expected(torch.cat((prev, dt), -1))
        valid = b["anchor_valid"].clone() * b["innovation_mask"][..., None]
        valid[:, 0] = 0
        valid *= b["mask"][..., None]
        error = (F.smooth_l1_loss(expected, b["anchor"], reduction="none") * valid).sum(
            -1
        ) / valid.sum(-1).clamp_min(1)
        w = b.get("pair_weight", b["mask"].float()).clone()
        w[:, 0] = 0
        w *= b["innovation_mask"]
        denominator = (
            b["pair_normalizer"] * len(w)
            if "pair_normalizer" in b
            else w.sum().clamp_min(1)
        )
        return {
            "logits": self.head(z).squeeze(-1),
            "prediction_loss": (error * w).sum() / denominator,
        }


def packed_graph_forward(core, b):
    """Exact GT-BEHRT computation on real graphs, with bounded-memory recompute.

    Masked graph padding is omitted. Each real visit retains every node.
    No legacy core class or parameter definition is changed.
    """
    visits = b["visit_mask"].bool()
    valid = visits.reshape(-1)
    nodes = b["node_ids"]
    types = b["node_type_ids"]
    mask = b["node_mask"]
    n = nodes.shape[-1]
    ids = nodes.reshape(-1, n)[valid]
    nt = types.reshape(-1, n)[valid]
    nm = mask.reshape(-1, n)[valid]
    output = []

    def encode(x, y, z):
        return core.graph_encoder(node_ids=x, node_type_ids=y, node_mask=z)

    for start in range(0, len(ids), 16):
        x, y, z = (
            ids[start : start + 16],
            nt[start : start + 16],
            nm[start : start + 16],
        )
        width = max(1, int(z.sum(-1).max()))
        x, y, z = x[:, :width], y[:, :width], z[:, :width]
        encoded = (
            checkpoint(encode, x, y, z, use_reentrant=False)
            if core.training and torch.is_grad_enabled()
            else encode(x, y, z)
        )
        output.append(encoded)
    graph = torch.zeros(
        (valid.numel(), core.graph_embed_dim),
        device=nodes.device,
        dtype=core.cls_token.dtype,
    )
    graph[valid] = torch.cat(output)
    graph = graph.reshape(*visits.shape, core.graph_embed_dim)
    type_emb = core.type_embeddings(
        b["type_ids"].clamp_min(0).clamp_max(core.type_embeddings.num_embeddings - 1)
    )
    pos_emb = core.pos_embeddings(
        b["pos_ids"].clamp_min(0).clamp_max(core.pos_embeddings.num_embeddings - 1)
    )
    age_emb = core.age_embeddings(
        b["age_ids"].clamp_min(0).clamp_max(core.age_embeddings.num_embeddings - 1)
    )
    time_emb = core.time_embeddings(
        b["time_ids"].clamp_min(0).clamp_max(core.time_embeddings.num_embeddings - 1)
    )
    embedding = torch.cat([graph, type_emb, pos_emb, age_emb, time_emb], -1)
    cls = core.cls_token.expand(len(visits), -1, -1)
    embedding = core.embedding_norm(core.seq_layers(torch.cat([cls, embedding], 1)))
    temporal_mask = torch.cat(
        [torch.ones((len(visits), 1), device=visits.device, dtype=torch.bool), visits],
        1,
    )
    hidden = core.temporal_encoder(embedding, src_key_padding_mask=~temporal_mask)
    return core.classifier(core.dropout(core.pooler(hidden[:, 0])))


class SequenceAdapter(nn.Module):
    def __init__(
        self,
        kind,
        structured_dim,
        note_dim,
        hidden,
        dropout,
        max_visits,
        code_dim,
        num_dim,
        native=None,
        *,
        num_outputs=1,
    ):
        super().__init__()
        self.kind = kind
        self.encoder = (
            VisitFusion(structured_dim, note_dim, hidden, dropout)
            if kind != "carer"
            else None
        )
        self.score = nn.Linear(hidden, 1)
        self.head = nn.Linear(hidden, num_outputs)
        if kind == "gru":
            self.core = nn.GRU(hidden + 1, hidden, batch_first=True)
        elif kind == "lstm":
            self.core = LSTMClassifier(
                hidden + 1,
                0,
                hidden_dim=hidden,
                num_classes=num_outputs,
                dropout=dropout,
            )
        elif kind == "retain":
            self.alpha = nn.GRU(hidden + 1, hidden, batch_first=True)
            self.beta = nn.GRU(hidden + 1, hidden, batch_first=True)
            self.sa = nn.Linear(hidden, 1)
            self.sb = nn.Linear(hidden, hidden)
        elif kind == "hitanet":
            self.core = HiTANetClassifier(
                hidden + 1,
                0,
                num_outputs,
                hidden_dim=hidden,
                time_hidden_dim=hidden,
                key_hidden_dim=hidden,
                time_attn_dim=hidden,
                num_heads=2,
                num_layers=1,
                ff_dim=hidden * 2,
                dropout=dropout,
                max_visits=max_visits,
                time_scale=1,
                use_static=False,
            )
        elif kind == "tft":
            self.core = TemporalFusionCore(
                hidden + 1, structured_dim, num_outputs, hidden, hidden * 2, 2, dropout
            )
        elif kind == "carer":
            self.icd = ICDSequenceEncoder(
                code_dim,
                hidden,
                num_heads=2,
                num_layers=1,
                dropout=dropout,
                max_visits=max_visits,
            )
            self.num = LabValueEncoder(num_dim, hidden, dropout)
            self.demo = DemographicEncoder(structured_dim, hidden, dropout)
            self.note_pool = AttentionPooling(hidden, note_dim, hidden)
            self.note_project = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU())
            self.fusion = nn.Sequential(
                nn.Linear(hidden, hidden),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden, hidden),
                nn.ReLU(),
            )
        elif kind == "ode_gat":
            self.core = ODEGATClassifier(
                structured_dim,
                0,
                num_outputs,
                hidden,
                hidden,
                2,
                dropout,
                [hidden],
                dropout,
                solver="rk4",
                time_scale=365,
                step_size=1,
            )
            self.core.set_adj_matrix(native["adjacency"])
        elif kind == "gt_behrt":
            self.core = GTBEHRTClassifier(
                native["vocab_size"],
                num_outputs,
                max_visits,
                graph_embed_dim=hidden,
                graph_layers=1,
                graph_heads=2,
                graph_dropout=dropout,
                temporal_layers=1,
                temporal_heads=2,
                intermediate_size=hidden * 4,
                dropout=dropout,
            )
        elif kind == "kedgn":
            self.core = KEDGNClassifier(
                native["num_variables"],
                num_outputs,
                hidden_dim=8,
                static_dim=0,
                classifier_hidden=hidden,
                query_vector_dim=4,
                node_emb_dim=8,
                plm_rep_dim=note_dim,
                variable_reps=native["semantics"],
                use_static=False,
            )
        elif kind == "ethos":
            self.core = EthosTransformerLM(
                native["vocab_size"],
                native["max_seq_len"],
                hidden,
                2,
                1,
                ff_mult=2,
                dropout=dropout,
                num_horizons=num_outputs,
            )
        elif kind == "adacare":
            self.convs = nn.ModuleList(
                [nn.Conv1d(hidden + 1, hidden, 3, dilation=d) for d in [1, 2, 4]]
            )
            self.recalibrate = nn.Sequential(
                nn.Linear(hidden * 3, hidden),
                nn.ReLU(),
                nn.Linear(hidden, hidden * 3),
                nn.Sigmoid(),
            )
            self.core = nn.GRU(hidden * 3, hidden, batch_first=True)
        else:
            raise ValueError(kind)
        self.code_dim = code_dim

    def forward(self, b):
        h = (
            (
                self.encoder.note_only(b)
                if self.kind in {"ode_gat", "gt_behrt", "kedgn", "ethos"}
                else self.encoder(b)
            )
            if self.encoder is not None
            else None
        )
        x = (
            torch.cat((h, (torch.log1p(b["dt"]) / 6)[..., None]), -1)
            if h is not None
            else None
        )
        kind = self.kind
        if kind == "lstm":
            logit = self.core(x, b["lengths"]).squeeze(-1)
        elif kind == "gru":
            _, hidden = self.core(
                pack_padded_sequence(
                    x, b["lengths"].cpu(), batch_first=True, enforce_sorted=False
                )
            )
            logit = self.head(hidden[-1]).squeeze(-1)
        elif kind == "retain":
            rev = torch.stack(
                [
                    torch.cat((x[i, :n].flip(0), x[i, n:]))
                    for i, n in enumerate(b["lengths"])
                ]
            )
            a, _ = self.alpha(rev)
            bb, _ = self.beta(rev)
            z, _ = masked_pool(
                torch.tanh(self.sb(bb)) * rev[..., : h.shape[-1]],
                self.sa(a).squeeze(-1),
                b["mask"],
            )
            logit = self.head(z).squeeze(-1)
        elif kind == "hitanet":
            logit = self.core(x, b["lengths"], times=b["times"]).squeeze(-1)
        elif kind == "tft":
            logit = self.core(x, b["static"], b["mask"])["logits"].squeeze(-1)
        elif kind == "carer":
            zi = self.icd(
                b["struct"][..., : self.code_dim],
                (torch.log1p(b["dt"]) / 6)[..., None],
                b["mask"],
            )
            zv = self.num(
                b["values"][..., self.code_dim :],
                (torch.log1p(b["dt"]) / 6)[..., None],
                b["mask"],
                b["observed"][..., self.code_dim :],
            )
            # Same frozen segments; original patient-level query fusion, no rationale LM.
            zd = self.demo(b["static"])
            z = zi + zv + zd
            notes = b["chunks"].flatten(1, 2)
            note_mask = b["chunk_mask"].flatten(1, 2)
            ctx = self.note_pool(z, notes, note_mask)
            z = z + self.note_project(ctx) * note_mask.any(1)[:, None]
            logit = self.head(self.fusion(z)).squeeze(-1)
        elif kind == "ode_gat":
            base = self.core(
                b["struct"], b["lengths"], times=b["times"], last_only=True
            )[0].squeeze(-1)
            textmask = b["mask"] & b["chunk_mask"].any(-1)
            ctx, _ = masked_pool(h, self.score(h).squeeze(-1), textmask)
            logit = base + self.head(ctx).squeeze(-1) * textmask.any(-1).view(
                -1, *([1] if base.ndim == 2 else [])
            )
        elif kind == "gt_behrt":
            base = packed_graph_forward(self.core, b).squeeze(-1)
            textmask = b["mask"] & b["chunk_mask"].any(-1)
            ctx, _ = masked_pool(h, self.score(h).squeeze(-1), textmask)
            logit = base + self.head(ctx).squeeze(-1) * textmask.any(-1).view(
                -1, *([1] if base.ndim == 2 else [])
            )
        elif kind == "kedgn":
            base = self.core(b["kv"], b["km"], b["lengths"], b["ka"], b["kt"]).squeeze(
                -1
            )
            textmask = b["mask"] & b["chunk_mask"].any(-1)
            ctx, _ = masked_pool(h, self.score(h).squeeze(-1), textmask)
            logit = base + self.head(ctx).squeeze(-1) * textmask.any(-1).view(
                -1, *([1] if base.ndim == 2 else [])
            )
        elif kind == "ethos":
            rep = self.core.get_prefix_representation(b["prefix_ids"], b["prefix_mask"])
            base = self.core.multihorizon_head(rep).squeeze(-1)
            textmask = b["mask"] & b["chunk_mask"].any(-1)
            ctx, _ = masked_pool(h, self.score(h).squeeze(-1), textmask)
            logit = base + self.head(ctx).squeeze(-1) * textmask.any(-1).view(
                -1, *([1] if base.ndim == 2 else [])
            )
        elif kind == "adacare":
            xx = x.transpose(1, 2)
            conv = torch.cat(
                [
                    F.relu(c(F.pad(xx, (2 * d, 0)))).transpose(1, 2)
                    for c, d in zip(self.convs, [1, 2, 4])
                ],
                -1,
            )
            conv = conv * self.recalibrate(conv)
            _, hn = self.core(
                pack_padded_sequence(
                    conv, b["lengths"].cpu(), batch_first=True, enforce_sorted=False
                )
            )
            logit = self.head(hn[-1]).squeeze(-1)
        else:
            raise ValueError(kind)
        return {"logits": logit, "prediction_loss": logit.new_zeros(())}


@lru_cache(maxsize=128)
def matched_width(name, structured_dim, note_dim, hidden, dropout):
    def construct(width):
        if name == "shared-backbone":
            return SharedBackbone(structured_dim, note_dim, width, dropout)
        return HACEDInternal(structured_dim, note_dim, width, dropout, variant=name)

    def count(model):
        return sum(p.numel() for p in model.parameters() if p.requires_grad)

    with torch.random.fork_rng(devices=[]):
        target = count(HACEDInternal(structured_dim, note_dim, hidden, dropout))
        widths = np.array([16, 32, 64])
        counts = np.array([count(construct(int(w))) for w in widths])
    polynomial = np.polyfit(widths, counts, 2)
    candidates = np.arange(8, hidden * 3 + 1)
    return int(
        candidates[np.argmin(np.abs(np.polyval(polynomial, candidates) - target))]
    )


def build_model(name, features, cfg, hidden, *, mode=None):
    if name == ORIGINAL_BINARY:
        if features.max_visits > cfg["original_history_slots"]:
            raise ValueError("Original HACED history slot limit would truncate input")
        return HACEDOriginalBinary(
            features.code_dim,
            features.num_dim,
            cfg["note_dim"],
            hidden,
            cfg["dropout"],
            cfg["original_history_slots"],
            mode,
        )
    if name in {
        "shared-backbone",
        "haced-dual",
        "haced-recent",
        "haced-ordinary-residual",
    }:
        hidden = matched_width(
            name,
            features.visit_struct.shape[1],
            cfg["note_dim"],
            hidden,
            cfg["dropout"],
        )
    args = (features.visit_struct.shape[1], cfg["note_dim"], hidden, cfg["dropout"])
    if name == "shared-backbone":
        return SharedBackbone(*args)
    if name.startswith("haced"):
        return HACEDInternal(*args, variant=name)
    return SequenceAdapter(
        name,
        *args,
        features.max_visits,
        features.code_dim,
        features.num_dim,
        getattr(features, "native_info", None),
    )
