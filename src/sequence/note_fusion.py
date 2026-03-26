import torch
import torch.nn as nn

from src.sequence.model import LSTMClassifier
from src.sequence.ode_gat import ODEGATClassifier


class VisitNoteFusion(nn.Module):
    def __init__(
        self,
        structured_dim: int,
        note_dim: int,
        strategy: str = "concat",
        output_dim: int | None = None,
        dropout: float = 0.1,
        num_heads: int = 4,
    ):
        super().__init__()
        self.strategy = str(strategy).lower()
        self.structured_dim = int(structured_dim)
        self.note_dim = int(note_dim)
        self.output_dim = int(output_dim or structured_dim)
        self.dropout = nn.Dropout(dropout)

        if self.strategy == "concat":
            self.concat_mlp = nn.Sequential(
                nn.Linear(self.structured_dim + self.note_dim, self.output_dim),
                nn.LayerNorm(self.output_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            )
        elif self.strategy == "gated":
            self.structured_proj = nn.Linear(self.structured_dim, self.output_dim)
            self.note_proj = nn.Linear(self.note_dim, self.output_dim)
            self.gate = nn.Sequential(
                nn.Linear(self.output_dim * 2, self.output_dim),
                nn.Sigmoid(),
            )
            self.out_norm = nn.LayerNorm(self.output_dim)
        elif self.strategy == "cross_attention":
            self.query_proj = nn.Linear(self.structured_dim, self.output_dim)
            self.note_proj = nn.Linear(self.note_dim, self.output_dim)
            self.attn = nn.MultiheadAttention(
                embed_dim=self.output_dim,
                num_heads=int(num_heads),
                dropout=dropout,
                batch_first=True,
            )
            self.norm1 = nn.LayerNorm(self.output_dim)
            self.ffn = nn.Sequential(
                nn.Linear(self.output_dim, self.output_dim * 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(self.output_dim * 2, self.output_dim),
            )
            self.norm2 = nn.LayerNorm(self.output_dim)
        else:
            raise ValueError(
                f"Unsupported note fusion strategy: {strategy}. "
                "Choose from {'concat', 'gated', 'cross_attention'}."
            )

    def forward(self, structured_seq: torch.Tensor, note_seq: torch.Tensor | None) -> torch.Tensor:
        if note_seq is None:
            if self.strategy == "concat":
                zeros = structured_seq.new_zeros(*structured_seq.shape[:-1], self.note_dim)
                return self.concat_mlp(torch.cat([structured_seq, zeros], dim=-1))
            if self.strategy == "gated":
                structured = self.structured_proj(structured_seq)
                zeros = structured.new_zeros(structured.shape)
                gate = self.gate(torch.cat([structured, zeros], dim=-1))
                return self.out_norm(gate * zeros + (1.0 - gate) * structured)
            query = self.query_proj(structured_seq)
            zeros = query.new_zeros(query.shape)
            attn_out, _ = self.attn(query.reshape(-1, 1, self.output_dim), zeros.reshape(-1, 1, self.output_dim), zeros.reshape(-1, 1, self.output_dim))
            attn_out = attn_out.reshape_as(query)
            x = self.norm1(query + self.dropout(attn_out))
            return self.norm2(x + self.dropout(self.ffn(x)))

        if self.strategy == "concat":
            return self.concat_mlp(torch.cat([structured_seq, note_seq], dim=-1))

        if self.strategy == "gated":
            structured = self.structured_proj(structured_seq)
            note = self.note_proj(note_seq)
            gate = self.gate(torch.cat([structured, note], dim=-1))
            fused = gate * note + (1.0 - gate) * structured
            return self.out_norm(self.dropout(fused))

        query = self.query_proj(structured_seq)
        kv = self.note_proj(note_seq)
        bsz, seq_len, _ = query.shape
        attn_out, _ = self.attn(
            query.reshape(bsz * seq_len, 1, self.output_dim),
            kv.reshape(bsz * seq_len, 1, self.output_dim),
            kv.reshape(bsz * seq_len, 1, self.output_dim),
        )
        attn_out = attn_out.reshape_as(query)
        x = self.norm1(query + self.dropout(attn_out))
        return self.norm2(x + self.dropout(self.ffn(x)))


class NoteAwareSequenceWrapper(nn.Module):
    def __init__(self, base_model: nn.Module, note_fusion: VisitNoteFusion):
        super().__init__()
        self.base_model = base_model
        self.note_fusion = note_fusion

    def forward(self, x_seq, lengths, x_static=None, times=None, note_seq=None):
        fused_seq = self.note_fusion(x_seq, note_seq)
        return self.base_model(fused_seq, lengths, x_static, times=times)


def build_note_aware_model(model_cfg: dict, input_dim: int, static_dim: int, note_dim: int):
    base_type = str(model_cfg.get("base_type", "lstm")).lower()
    fusion_cfg = model_cfg.get("fusion", {})
    fusion = VisitNoteFusion(
        structured_dim=input_dim,
        note_dim=note_dim,
        strategy=str(fusion_cfg.get("strategy", "concat")),
        output_dim=int(fusion_cfg.get("output_dim", input_dim)),
        dropout=float(fusion_cfg.get("dropout", 0.1)),
        num_heads=int(fusion_cfg.get("num_attention_heads", 4)),
    )

    fused_input_dim = int(fusion.output_dim)
    if base_type == "lstm":
        base_model = LSTMClassifier(
            input_dim=fused_input_dim,
            static_dim=static_dim,
            hidden_dim=int(model_cfg["hidden_dim"]),
            num_layers=int(model_cfg["num_layers"]),
            dropout=float(model_cfg["dropout"]),
            bidirectional=bool(model_cfg["bidirectional"]),
            num_classes=int(model_cfg["num_classes"]),
        )
        return NoteAwareSequenceWrapper(base_model=base_model, note_fusion=fusion)

    if base_type == "ode_gat":
        ode_cfg = model_cfg["ode"]
        gat_cfg = model_cfg["gat"]
        fusion_head_cfg = model_cfg["fusion_head"]
        base_model = ODEGATClassifier(
            input_dim=fused_input_dim,
            static_dim=static_dim,
            num_classes=int(model_cfg["num_classes"]),
            ode_hidden=int(ode_cfg["hidden_dim"]),
            gat_hidden=int(gat_cfg["hidden_dim"]),
            gat_heads=int(gat_cfg["num_heads"]),
            gat_dropout=float(gat_cfg["dropout"]),
            mlp_hidden=fusion_head_cfg["mlp_hidden"],
            mlp_dropout=float(fusion_head_cfg.get("dropout", 0.2)),
            solver=ode_cfg.get("solver", "dopri5"),
            atol=float(ode_cfg.get("atol", 1e-3)),
            rtol=float(ode_cfg.get("rtol", 1e-3)),
            max_delta_t=ode_cfg.get("max_delta_t"),
        )
        return NoteAwareSequenceWrapper(base_model=base_model, note_fusion=fusion)

    raise ValueError(f"Unsupported base_type for note-aware sequence model: {base_type}")
