"""Original HACED evidence and readout for a single Bach Mai binary target."""

import torch
from torch import nn
from torch.nn import functional as F

from src.haced.attention import AttentionPooling
from src.haced.encoders import HiTANetStructuredEncoder
from src.haced.model import HACEDEvidenceModule

ORIGINAL_BINARY = "haced-original-binary"


class HACEDOriginalBinary(nn.Module):
    """Reuse the original encoder and evidence module with one task slot."""

    def __init__(
        self,
        code_dim,
        value_dim,
        note_dim,
        hidden,
        dropout,
        history_slots,
        mode,
        *,
        num_horizons=1,
    ):
        super().__init__()
        if mode not in {"structured", "multimodal"}:
            raise ValueError(
                "Original HACED requires a structured or multimodal input mode"
            )
        self.history_slots = history_slots
        # All visit values, including demographics, retain their visit-level masks.
        self.struct_enc = HiTANetStructuredEncoder(
            num_icd_codes=code_dim,
            num_lab_items=value_dim,
            demo_input_dim=0,
            embed_dim=64,
            time_attn_dim=64,
            num_heads=4,
            num_layers=1,
            dropout=dropout,
            max_visits=history_slots,
        )
        self.code_dim = code_dim
        self.note_pool = None
        if mode == "multimodal":
            self.note_pool = AttentionPooling(64, note_dim, 64)
            self.note_proj = nn.Sequential(
                nn.Linear(64, 64), nn.ReLU(), nn.Dropout(dropout)
            )
        self.visit_proj = nn.Linear(64, hidden)
        self.target_query = nn.Parameter(torch.empty(1, hidden))
        nn.init.normal_(self.target_query)
        # A binary task uses one learned slot. Multi-horizon tasks retain the
        # original horizon embeddings and horizon-conditioned gate.
        self.num_horizons = num_horizons
        self.evidence = HACEDEvidenceModule(
            hidden_dim=hidden,
            num_horizons=num_horizons,
            hist_feature_dim=0,
            dropout=dropout,
            use_historical_stream=False,
        )
        self.evidence.historical_attn.requires_grad_(False)
        self.head_hidden = nn.Sequential(
            nn.Linear(6 * hidden, hidden), nn.ReLU(), nn.Dropout(dropout)
        )
        self.head = nn.Linear(hidden, 1)

    def forward(self, batch):
        observed_visits = batch["mask"].bool()
        visits = observed_visits.size(1)
        padding = self.history_slots - visits
        if padding < 0:
            raise ValueError(
                "History exceeds configured slots. Increase the slot limit explicitly."
            )
        visit_mask = F.pad(observed_visits, (0, padding))
        last = batch["times"].gather(1, (batch["lengths"] - 1)[:, None])
        recency = (last - batch["times"]).clamp_min(0).masked_fill(~observed_visits, 0)
        recency = F.pad(recency, (0, padding))
        # Keep the overall token position and evidence position denominators
        # independent of which patients share a minibatch.
        values = F.pad(batch["values"], (0, 0, 0, padding))
        measured = F.pad(batch["observed"], (0, 0, 0, padding))
        structured = self.struct_enc(
            icd_seq=values[..., : self.code_dim],
            lab_seq=values[..., self.code_dim :],
            lab_mask=measured[..., self.code_dim :],
            time_intervals=recency.unsqueeze(-1),
            visit_mask=visit_mask,
            demo=values.new_empty((values.size(0), 0)),
        )
        states = structured["visit_states"]
        has_note = torch.zeros_like(observed_visits)
        if self.note_pool is not None:
            note_mask = batch["chunk_mask"] & observed_visits.unsqueeze(-1)
            has_note = note_mask.any(-1)
            context = self.note_pool(states[:, :visits], batch["chunks"], note_mask)
            update = self.note_proj(context) * has_note.unsqueeze(-1)
            states = states + F.pad(update, (0, 0, 0, padding))
        fused = self.visit_proj(states) * visit_mask.unsqueeze(-1)
        base_state = (fused * structured["fused_attention"].unsqueeze(-1)).sum(1)
        query = self.target_query.expand(fused.size(0), -1)
        output = self.evidence(
            visit_states=fused,
            base_state=base_state,
            visit_mask=visit_mask,
            recency_days=recency,
            hist_features=None,
            target_embedding=query,
            has_any_note=has_note.any(-1),
        )
        if self.num_horizons == 1:
            readout = torch.cat(
                [
                    output["z_interval"][:, 0],
                    output["z_chronic"],
                    output["z_acute"],
                    output["z_historical"],
                    output["horizon_embedding"][:, 0],
                    query,
                ],
                dim=-1,
            )
            return {
                "logits": self.head(self.head_hidden(readout)).squeeze(-1),
                "gate": output["stream_gate"][:, 0, 0],
            }

        def across_horizons(value):
            return value.unsqueeze(1).expand(-1, self.num_horizons, -1)

        readout = torch.cat(
            [
                output["z_interval"],
                across_horizons(output["z_chronic"]),
                across_horizons(output["z_acute"]),
                across_horizons(output["z_historical"]),
                output["horizon_embedding"],
                across_horizons(query),
            ],
            dim=-1,
        )
        return {
            "logits": self.head(self.head_hidden(readout)).squeeze(-1),
            "gate": output["stream_gate"][..., 0],
            "gate_logits": output["stream_gate_logits"],
        }
