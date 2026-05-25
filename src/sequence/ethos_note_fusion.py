import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from src.sequence.ethos_model import EthosTransformerLM


class VisitNoteSequenceEncoder(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 256,
        num_layers: int = 1,
        dropout: float = 0.1,
        bidirectional: bool = True,
        pooling: str = "last",
    ):
        super().__init__()
        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_layers = int(num_layers)
        self.bidirectional = bool(bidirectional)
        self.pooling = str(pooling).lower()
        if self.pooling not in {"last", "mean"}:
            raise ValueError(
                f"Unsupported note sequence pooling: {self.pooling}. Choose from {'last', 'mean'}."
            )

        self.num_directions = 2 if self.bidirectional else 1
        self.output_dim = self.hidden_dim * self.num_directions
        self.rnn = nn.GRU(
            input_size=self.input_dim,
            hidden_size=self.hidden_dim,
            num_layers=self.num_layers,
            batch_first=True,
            dropout=dropout if self.num_layers > 1 else 0.0,
            bidirectional=self.bidirectional,
        )
        self.out_dropout = nn.Dropout(dropout)

    def forward(self, note_seq: torch.Tensor | None, visit_lengths: torch.Tensor | None):
        if note_seq is None:
            raise ValueError('note_seq is required for ETHOS note fusion model.')

        batch_size, max_len, _ = note_seq.shape
        device = note_seq.device
        if visit_lengths is None:
            visit_lengths = torch.full((batch_size,), max_len, dtype=torch.long, device=device)
        visit_lengths = visit_lengths.long().clamp(min=1, max=max_len)

        packed = pack_padded_sequence(
            note_seq,
            visit_lengths.detach().cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        packed_out, hidden = self.rnn(packed)
        note_states, _ = pad_packed_sequence(
            packed_out,
            batch_first=True,
            total_length=max_len,
        )
        note_states = self.out_dropout(note_states)

        if self.bidirectional:
            last_hidden = torch.cat([hidden[-2], hidden[-1]], dim=1)
        else:
            last_hidden = hidden[-1]

        if self.pooling == 'mean':
            mask = (torch.arange(max_len, device=device)[None, :] < visit_lengths[:, None]).float()
            pooled = (note_states * mask.unsqueeze(-1)).sum(dim=1) / mask.sum(dim=1, keepdim=True).clamp_min(1.0)
        else:
            pooled = note_states[torch.arange(batch_size, device=device), visit_lengths - 1]
        return note_states, pooled


class EthosLateFusionHead(nn.Module):
    def __init__(
        self,
        structured_dim: int,
        note_dim: int,
        strategy: str = 'gated',
        fusion_dim: int | None = None,
        dropout: float = 0.1,
        num_heads: int = 4,
    ):
        super().__init__()
        self.strategy = str(strategy).lower()
        self.structured_dim = int(structured_dim)
        self.note_dim = int(note_dim)
        self.fusion_dim = int(fusion_dim or structured_dim)
        self.dropout = nn.Dropout(dropout)

        if self.strategy == 'concat':
            self.structured_proj = nn.Linear(self.structured_dim, self.fusion_dim)
            self.note_proj = nn.Linear(self.note_dim, self.fusion_dim)
            self.fuse = nn.Sequential(
                nn.Linear(self.fusion_dim * 2, self.fusion_dim),
                nn.LayerNorm(self.fusion_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            )
        elif self.strategy == 'gated':
            self.structured_proj = nn.Linear(self.structured_dim, self.fusion_dim)
            self.note_proj = nn.Linear(self.note_dim, self.fusion_dim)
            self.gate = nn.Sequential(
                nn.Linear(self.fusion_dim * 2, self.fusion_dim),
                nn.Sigmoid(),
            )
            self.out_norm = nn.LayerNorm(self.fusion_dim)
        elif self.strategy == 'cross_attention':
            self.query_proj = nn.Linear(self.structured_dim, self.fusion_dim)
            self.note_proj = nn.Linear(self.note_dim, self.fusion_dim)
            self.attn = nn.MultiheadAttention(
                embed_dim=self.fusion_dim,
                num_heads=int(num_heads),
                dropout=dropout,
                batch_first=True,
            )
            self.norm1 = nn.LayerNorm(self.fusion_dim)
            self.ffn = nn.Sequential(
                nn.Linear(self.fusion_dim, self.fusion_dim * 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(self.fusion_dim * 2, self.fusion_dim),
            )
            self.norm2 = nn.LayerNorm(self.fusion_dim)
        else:
            raise ValueError(
                f"Unsupported late fusion strategy: {self.strategy}. "
                "Choose from {'concat', 'gated', 'cross_attention'}."
            )

    def forward(
        self,
        structured_repr: torch.Tensor,
        note_states: torch.Tensor,
        note_summary: torch.Tensor,
        visit_lengths: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.strategy == 'concat':
            s = self.structured_proj(structured_repr)
            n = self.note_proj(note_summary)
            return self.fuse(torch.cat([s, n], dim=-1))

        if self.strategy == 'gated':
            s = self.structured_proj(structured_repr)
            n = self.note_proj(note_summary)
            gate = self.gate(torch.cat([s, n], dim=-1))
            fused = gate * n + (1.0 - gate) * s
            return self.out_norm(self.dropout(fused))

        query = self.query_proj(structured_repr).unsqueeze(1)
        kv = self.note_proj(note_states)
        key_padding_mask = None
        if visit_lengths is not None:
            max_len = note_states.size(1)
            key_padding_mask = torch.arange(max_len, device=note_states.device)[None, :] >= visit_lengths[:, None]
        attn_out, _ = self.attn(query, kv, kv, key_padding_mask=key_padding_mask)
        x = self.norm1(query + self.dropout(attn_out))
        x = self.norm2(x + self.dropout(self.ffn(x)))
        return x.squeeze(1)


class EthosCorelikeNoteFusionModel(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        max_seq_len: int,
        num_classes: int,
        note_input_dim: int,
        transformer_cfg: dict,
        note_branch_cfg: dict | None = None,
        late_fusion_cfg: dict | None = None,
    ):
        super().__init__()
        note_branch_cfg = note_branch_cfg or {}
        late_fusion_cfg = late_fusion_cfg or {}

        self.structured_model = EthosTransformerLM(
            vocab_size=int(vocab_size),
            max_seq_len=int(max_seq_len),
            d_model=int(transformer_cfg.get('d_model', 256)),
            num_heads=int(transformer_cfg.get('num_heads', 8)),
            num_layers=int(transformer_cfg.get('num_layers', 4)),
            ff_mult=int(transformer_cfg.get('ff_mult', 4)),
            dropout=float(transformer_cfg.get('dropout', 0.1)),
            tie_weights=bool(transformer_cfg.get('tie_weights', True)),
        )

        self.note_encoder = VisitNoteSequenceEncoder(
            input_dim=int(note_input_dim),
            hidden_dim=int(note_branch_cfg.get('hidden_dim', 256)),
            num_layers=int(note_branch_cfg.get('num_layers', 1)),
            dropout=float(note_branch_cfg.get('dropout', 0.1)),
            bidirectional=bool(note_branch_cfg.get('bidirectional', True)),
            pooling=str(note_branch_cfg.get('pooling', 'last')),
        )

        self.late_fusion = EthosLateFusionHead(
            structured_dim=int(self.structured_model.d_model),
            note_dim=int(self.note_encoder.output_dim),
            strategy=str(late_fusion_cfg.get('strategy', 'gated')),
            fusion_dim=int(late_fusion_cfg.get('fusion_dim', self.structured_model.d_model)),
            dropout=float(late_fusion_cfg.get('dropout', 0.1)),
            num_heads=int(late_fusion_cfg.get('num_attention_heads', 4)),
        )

        fusion_dim = int(self.late_fusion.fusion_dim)
        classifier_hidden = int(late_fusion_cfg.get('classifier_hidden', fusion_dim))
        self.classifier = nn.Sequential(
            nn.Linear(fusion_dim, classifier_hidden),
            nn.LayerNorm(classifier_hidden),
            nn.GELU(),
            nn.Dropout(float(late_fusion_cfg.get('dropout', 0.1))),
            nn.Linear(classifier_hidden, int(num_classes)),
        )

    def compute_lm_loss(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None):
        return self.structured_model.compute_lm_loss(input_ids, attention_mask)

    def classify_from_prefix(
        self,
        prefix_ids: torch.Tensor,
        prefix_mask: torch.Tensor,
        label_token_ids: list[int] | None = None,
        note_seq: torch.Tensor | None = None,
        visit_lengths: torch.Tensor | None = None,
    ) -> torch.Tensor:
        structured_repr = self.structured_model.get_prefix_representation(prefix_ids, prefix_mask)
        note_states, note_summary = self.note_encoder(note_seq, visit_lengths)
        fused_repr = self.late_fusion(
            structured_repr=structured_repr,
            note_states=note_states,
            note_summary=note_summary,
            visit_lengths=visit_lengths,
        )
        return self.classifier(fused_repr)
