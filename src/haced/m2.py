"""Opt-in M2 components. No patient outcome is an inference feature."""
from __future__ import annotations

from itertools import islice

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def accumulation_batches(loader, steps):
    """Buffer CPU microbatches only, normalize even a partial final window.

    BCE is weighted by observed labels, not by padded microbatch count.
    Auxiliary/monotonic terms use that same observation weighting.
    Pair losses remain within each forward batch, not across accumulation.
    """
    iterator = iter(loader)
    while window := list(islice(iterator, steps)):
        counts = [float(b["target_masks"].sum()) for b in window]
        denominator = max(sum(counts), 1.)
        for i, (batch, count) in enumerate(zip(window, counts)):
            yield batch, (1. if steps == 1 else count / denominator), i == 0, i == len(window) - 1


def history_context(record, max_visits):
    """Coarse matching strata from *available history*, never index/outcome."""
    visits = record["input_visits"][-max_visits:]
    return 2 * int(any(v.get("acute_stroke_admission") is True for v in visits)) + int(len(visits) > 1)


def proper_nll(logits, labels, masks):
    """Unweighted log loss, macro over observed horizons (stable at saturation)."""
    z, y, m = (np.asarray(x, dtype=np.float64) for x in (logits, labels, masks))
    if z.shape != y.shape or m.shape != y.shape or not np.isfinite(z).all():
        raise ValueError("Invalid logit/label/mask arrays.")
    loss = np.logaddexp(0., z) - y * z
    n = m.sum(axis=0)
    active = n > 0
    return float(((loss * m).sum(axis=0)[active] / n[active]).mean()) if active.any() else float("nan")


def null_logits(labels, masks):
    y, m = np.asarray(labels), np.asarray(masks)
    p = np.clip((y * m).sum(axis=0) / m.sum(axis=0).clip(min=1), 1e-6, 1 - 1e-6)
    return np.log(p) - np.log1p(-p)


class GuardedAPSelector:
    """Max validation AP under a fixed NLL guard; min-NLL fallback if none pass.

    The reference prevalence is fitted on TRAIN, evaluated on validation. This
    is an engineering guard, not proof of clinical calibration or safety.
    """
    def __init__(self, nll_limit):
        self.limit = float(nll_limit)
        self.qualified = False
        self.best_ap = -float("inf")
        self.best_nll = float("inf")

    def consider(self, ap, nll):
        if not np.isfinite(ap) or not np.isfinite(nll):
            return False
        eligible = nll <= self.limit
        improve = ((eligible and (not self.qualified or ap > self.best_ap + 1e-12))
                   or (not eligible and not self.qualified and nll < self.best_nll))
        if improve:
            self.qualified, self.best_ap, self.best_nll = eligible, float(ap), float(nll)
        return improve

    def state_dict(self):
        return dict(limit=self.limit, qualified=self.qualified, best_ap=self.best_ap, best_nll=self.best_nll)

    def load_state_dict(self, state):
        if not np.isclose(state["limit"], self.limit, rtol=1e-10):
            raise ValueError("M2 selection reference changed on resume.")
        for key in ("qualified", "best_ap", "best_nll"):
            setattr(self, key, state[key])


class ControlledFusion(nn.Module):
    """Availability-aware convex fusion; text dropout never removes structured.

    A gate is a learned mixing coefficient, not a causal/clinical explanation.
    Auxiliary predictions use separate parameters and only supervise training.
    """
    def __init__(self, dim, horizons, note_dropout=.15):
        super().__init__()
        if not 0 <= note_dropout < 1:
            raise ValueError("note_modality_dropout must be in [0,1).")
        self.note_dropout = float(note_dropout)
        self.struct_norm, self.text_norm = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.gate = nn.Linear(dim * 2 + 1, 1)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)
        self.struct_head, self.text_head = nn.Linear(dim, horizons), nn.Linear(dim, horizons)

    def forward(self, structured, text, present, visit_mask):
        if present.shape != visit_mask.shape or text.shape != structured.shape:
            raise ValueError("Controlled fusion requires per-visit note/structured tensors.")
        s, t = self.struct_norm(structured), self.text_norm(text)
        available = present.bool() & visit_mask.bool()
        if self.training and self.note_dropout:
            keep = torch.rand((len(s), 1), device=s.device) >= self.note_dropout
            available = available & keep
        gate = torch.sigmoid(self.gate(torch.cat([s, t, available.unsqueeze(-1).float()], -1)))
        gate = gate * available.unsqueeze(-1)
        fused = ((1 - gate) * s + gate * t) * visit_mask.unsqueeze(-1)
        return fused, gate.squeeze(-1), s, t, available

    def auxiliary_loss(self, s, t, available, visit_mask, targets, masks):
        def mean_pool(x, m):
            return (x * m.unsqueeze(-1)).sum(1) / m.sum(1).clamp_min(1).unsqueeze(-1)
        def masked_loss(z, mask):
            return (F.binary_cross_entropy_with_logits(z, targets.float(), reduction="none") * mask).sum() / mask.sum().clamp_min(1)
        struct_loss = masked_loss(self.struct_head(mean_pool(s, visit_mask)), masks)
        text_mask = masks * available.any(1).unsqueeze(-1)
        text_loss = masked_loss(self.text_head(mean_pool(t, available)), text_mask)
        return (struct_loss + text_loss) / 2


def context_pair_loss(logits, targets, masks, context, patient_ids, horizons):
    """Pairwise logistic ranking on logits, matched context/distinct patients.

    A day-22 event is a legitimate negative for 7d, positive for 30d.
    Missing outcome masks never supply a negative.
    """
    different = torch.tensor([[a != b for b in patient_ids] for a in patient_ids], device=logits.device)
    same_context = context[:, None] == context[None, :]
    losses = []
    for h in horizons:
        pos = (targets[:, h] > .5) & (masks[:, h] > .5)
        neg = (targets[:, h] < .5) & (masks[:, h] > .5)
        pairs = pos[:, None] & neg[None, :] & same_context & different
        if pairs.any():
            difference = logits[:, h, None] - logits[None, :, h]
            losses.append(F.softplus(-difference[pairs]).mean())
    return torch.stack(losses).mean() if losses else logits.sum() * 0
