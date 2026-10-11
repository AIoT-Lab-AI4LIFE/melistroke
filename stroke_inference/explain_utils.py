"""Presentation helpers for the model's note attention weights."""

from __future__ import annotations

import re
from typing import Any


WORD_RE = re.compile(r"^[\wÀ-ỹ]{3,}$", re.UNICODE)
DISPLAY_STOPWORDS = {"and", "the", "was", "for", "with", "from", "this", "that"}


def top_note_words(
    tokenizer: Any,
    token_ids: list[list[int]],
    token_masks: list[list[int]],
    token_weights: list[list[float]],
    visit_weights: list[float],
    top_k: int = 12,
) -> list[dict]:
    """Join BPE pieces into display words; weights remain attention, not attribution."""
    entries = []
    specials = set(tokenizer.all_special_ids)
    for visit_index, (ids, masks, weights) in enumerate(zip(token_ids, token_masks, token_weights, strict=True)):
        parts: list[str] = []
        word_weight = 0.0

        def finish() -> None:
            nonlocal parts, word_weight
            word = "".join(parts).strip(".,:;!?()[]{}\"'")
            if (WORD_RE.fullmatch(word) or word.lower() in {"no", "af"}) and word.lower() not in DISPLAY_STOPWORDS:
                entries.append({
                    "token": word,
                    "visit_index": visit_index + 1,
                    "attention_weight": round(word_weight, 6),
                })
            parts = []
            word_weight = 0.0

        for token_id, active, weight in zip(ids, masks, weights, strict=True):
            if not active or token_id in specials:
                finish()
                continue
            raw = tokenizer.convert_ids_to_tokens(int(token_id))
            starts_word = raw.startswith(("Ġ", "▁"))
            if starts_word or "Ċ" in raw:
                finish()
            piece = raw.lstrip("Ġ▁").replace("Ċ", "")
            if not piece or not any(character.isalnum() for character in piece):
                finish()
                continue
            parts.append(piece)
            word_weight = max(word_weight, float(weight) * float(visit_weights[visit_index]))
        finish()
    entries.sort(key=lambda item: item["attention_weight"], reverse=True)
    return entries[:top_k]


def top_note_chunks(note_mask: Any, chunk_attention: Any, visit_attention: Any, top_k: int = 12) -> list[dict]:
    """Report chunk-level attention; PhoBERT's chunk pooling has no token weights."""
    entries = []
    for visit_idx in range(note_mask.shape[0]):
        for chunk_idx in range(note_mask.shape[1]):
            if not bool(note_mask[visit_idx, chunk_idx].any()):
                continue
            entries.append({
                "visit_index": visit_idx + 1,
                "chunk_index": chunk_idx + 1,
                "attention_weight": round(
                    float(chunk_attention[visit_idx, chunk_idx]) * float(visit_attention[visit_idx]), 6,
                ),
            })
    entries.sort(key=lambda item: item["attention_weight"], reverse=True)
    return entries[:top_k]
