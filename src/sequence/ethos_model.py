import torch
import torch.nn as nn
import torch.nn.functional as F


class EthosTransformerLM(nn.Module):
    """
    Lightweight causal Transformer LM for ETHOS-style token prediction.
    """

    def __init__(
        self,
        vocab_size: int,
        max_seq_len: int,
        d_model: int = 256,
        num_heads: int = 8,
        num_layers: int = 4,
        ff_mult: int = 4,
        dropout: float = 0.1,
        tie_weights: bool = True,
        num_horizons: int | None = None,
    ):
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.max_seq_len = int(max_seq_len)
        self.d_model = int(d_model)

        self.token_emb = nn.Embedding(self.vocab_size, self.d_model)
        self.pos_emb = nn.Embedding(self.max_seq_len, self.d_model)
        self.dropout = nn.Dropout(dropout)

        layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=num_heads,
            dim_feedforward=int(ff_mult * self.d_model),
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=False,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(self.d_model)
        self.lm_head = nn.Linear(self.d_model, self.vocab_size, bias=False)
        self.num_horizons = 0 if num_horizons is None else int(num_horizons)
        self.multihorizon_head = (
            nn.Linear(self.d_model, self.num_horizons) if self.num_horizons > 0 else None
        )

        if tie_weights:
            self.lm_head.weight = self.token_emb.weight

    def _causal_mask(self, length: int, device: torch.device) -> torch.Tensor:
        return torch.triu(torch.ones(length, length, device=device, dtype=torch.bool), diagonal=1)

    def encode_hidden(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        """
        Returns hidden states after causal transformer encoding.
        input_ids: (B, L)
        attention_mask: (B, L), 1 = valid, 0 = pad
        """
        bsz, seq_len = input_ids.shape
        if seq_len > self.max_seq_len:
            raise ValueError(
                f"Input length {seq_len} exceeds model max_seq_len={self.max_seq_len}"
            )

        device = input_ids.device
        pos = torch.arange(seq_len, device=device).unsqueeze(0).expand(bsz, seq_len)
        x = self.token_emb(input_ids) + self.pos_emb(pos)
        x = self.dropout(x)

        causal_mask = self._causal_mask(seq_len, device=device)
        key_padding_mask = None
        if attention_mask is not None:
            key_padding_mask = attention_mask == 0

        x = self.encoder(
            x,
            mask=causal_mask,
            src_key_padding_mask=key_padding_mask,
        )
        x = self.norm(x)
        return x

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None):
        hidden = self.encode_hidden(input_ids, attention_mask=attention_mask)
        logits = self.lm_head(hidden)
        return logits

    def compute_lm_loss(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Next-token prediction loss on padded sequences.
        Returns (loss, logits_for_inputs_without_last_token).
        """
        x = input_ids[:, :-1]
        targets = input_ids[:, 1:]

        x_mask = None if attention_mask is None else attention_mask[:, :-1]
        y_mask = None if attention_mask is None else attention_mask[:, 1:]

        logits = self.forward(x, attention_mask=x_mask)
        loss = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            targets.reshape(-1),
            reduction="none",
        )

        if y_mask is None:
            loss = loss.mean()
        else:
            flat_mask = y_mask.reshape(-1).float()
            loss = (loss * flat_mask).sum() / flat_mask.sum().clamp_min(1.0)
        return loss, logits

    def get_prefix_representation(
        self,
        prefix_ids: torch.Tensor,
        prefix_mask: torch.Tensor,
    ) -> torch.Tensor:
        hidden = self.encode_hidden(prefix_ids, attention_mask=prefix_mask)
        lengths = prefix_mask.sum(dim=1).clamp(min=1).long()
        last_idx = lengths - 1
        return hidden[torch.arange(hidden.size(0), device=hidden.device), last_idx]

    def classify_from_prefix(
        self,
        prefix_ids: torch.Tensor,
        prefix_mask: torch.Tensor,
        label_token_ids: list[int],
    ) -> torch.Tensor:
        """
        Returns class logits from the next-token distribution after the prefix.
        """
        logits = self.forward(prefix_ids, attention_mask=prefix_mask)
        lengths = prefix_mask.sum(dim=1).clamp(min=1).long()
        last_idx = lengths - 1
        next_logits = logits[torch.arange(logits.size(0), device=logits.device), last_idx]
        token_ids = torch.tensor(label_token_ids, device=logits.device, dtype=torch.long)
        return next_logits.index_select(dim=1, index=token_ids)

    def classify_multihorizon_from_prefix(
        self,
        prefix_ids: torch.Tensor,
        prefix_mask: torch.Tensor,
    ) -> torch.Tensor:
        if self.multihorizon_head is None:
            raise RuntimeError("EthosTransformerLM was created without num_horizons.")
        rep = self.get_prefix_representation(prefix_ids, prefix_mask)
        return self.multihorizon_head(rep)
