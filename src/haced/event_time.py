"""M2R: index-event atom + conditional interval hazards on unchanged labels.

Outcome times are supervision ONLY. Prediction consumes completed historical
visits, M1 time features, and HACED states, never index-encounter findings.
Time denotes the canonical acute-stroke admission timestamp, not symptom onset.
"""
from __future__ import annotations

import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

VERSION = "haced_event_time_v1"


def interval_supervision(record, targets, masks, horizons):
    """{0}, (0,h1], (h1,h2], ...; no negative beyond an observed horizon.

    The index encounter is observed in this admission-indexed cohort. Its
    first-event time identifies the atom at index; this label is never input.
    Censoring inside a bin does NOT receive a complete negative-bin label.
    No midpoint imputation or assumption of complete outside-hospital followup.
    """
    y, m = np.asarray(targets, float), np.asarray(masks, float)
    h = np.asarray(horizons, float)
    if (y.shape != h.shape or m.shape != h.shape or not np.isin(y, [0, 1]).all()
            or not np.isin(m, [0, 1]).all() or not m.any()
            or (h <= 0).any() or (np.diff(h) <= 0).any()):
        raise ValueError("Invalid event-time horizon/label/mask contract.")
    if "event" not in record or "days_to_event" not in record["event"]:
        raise ValueError("Event-time supervision requires canonical days_to_event.")
    event = record["event"]["days_to_event"]
    if event is not None:
        if isinstance(event, bool) or not np.isfinite(float(event)) or float(event) < 0:
            raise ValueError("Invalid event time.")
        event = float(event)
    expected = np.zeros_like(y) if event is None else (event <= h).astype(float)
    if not np.array_equal(y[m > 0], expected[m > 0]):
        raise ValueError("Event time contradicts canonical observed labels.")
    if (np.diff(y[m > 0]) < 0).any():
        raise ValueError("Cumulative event labels must be monotonic.")
    target = np.zeros(len(h) + 1, dtype=np.float32)
    observed = np.zeros_like(target)
    target[0], observed[0] = float(event == 0), 1.
    for k, end in enumerate(h):
        start = 0 if k == 0 else h[k - 1]
        # Once the first event occurred, subsequent conditional hazards are
        # not supervised as positives (or as negatives).
        if event is not None and event <= start:
            break
        if m[k] > 0:
            target[k + 1] = float(event is not None and start < event <= end)
            observed[k + 1] = 1.
    return target, observed


def historical_prior(record, max_visits):
    return int(any(v.get("acute_stroke_admission") is True
                   for v in record["input_visits"][-max_visits:]))


def fit_event_time_contract(dataset, horizons):
    positive = np.zeros(len(horizons) + 1)
    observed = np.zeros_like(positive)
    cells = np.zeros((2, len(horizons), 2), dtype=np.int64)
    for i, record in enumerate(dataset.records):
        target, mask = interval_supervision(record, dataset.labels[i], dataset.label_masks[i], horizons)
        positive += target * mask
        observed += mask
        group = historical_prior(record, dataset.max_visits)
        for k in range(len(horizons)):
            if dataset.label_masks[i, k] > 0:
                cells[group, k, int(dataset.labels[i, k])] += 1
    # Weak Beta smoothing on TRAIN only; zero-support slots are disabled.
    p = (positive + .5) / (observed + 1.)
    p = np.clip(p, 1e-4, 1 - 1e-4)
    weights = np.ones_like(cells, dtype=np.float32)
    for k in range(len(horizons)):
        active = cells[:, k, :] > 0
        if active.any():
            count = cells[:, k, :]
            w = count.sum() / (int(active.sum()) * np.maximum(count, 1))
            # Do not assign large weights to tiny recurrence-positive cells.
            weights[:, k, :] = np.clip(w, .25, 4.)
            weights[:, k, :][~active] = 0.
    return {"version": VERSION, "horizons": list(horizons),
            "intervals": ["index_atom"] + [f"({0 if k == 0 else horizons[k-1]},{end}]" for k, end in enumerate(horizons)],
            "observed": observed.astype(int).tolist(), "positive": positive.astype(int).tolist(),
            "initial_logits": (np.log(p) - np.log1p(-p)).tolist(),
            "support": (observed > 0).tolist(), "recurrence_cells": cells.tolist(),
            "recurrence_weights": weights.tolist(), "fit_partition": "train"}


def cumulative_from_hazards(logits, support):
    """Stable finite cumulative logits, including a point mass at index.

    Unsupported future slots contribute zero hazard, not an untrained risk.
    Outputs beyond supported followup are carry-forwards, never valid claims
    about those horizons. Conditional logits are numerically bounded at +/-30
    for the CDF calculation; the likelihood still uses their original values.
    """
    if logits.ndim != 2 or support.shape != (logits.shape[1],) or not bool(support[0]):
        raise ValueError("A supported index atom and matching conditional slots are required.")
    bounded = logits.clamp(-30., 30.)
    log_s = torch.cumsum(-F.softplus(bounded) * support.to(logits.dtype), -1)
    log_s_horizon = log_s[:, 1:]
    probability = -torch.expm1(log_s_horizon)
    cumulative_logits = torch.log(-torch.expm1(log_s_horizon)) - log_s_horizon
    return cumulative_logits, probability


class EventTimeHead(nn.Module):
    """Small horizon-query head over HACED states, latest state, and real delta.

    Shared low-dimensional trunk borrows strength across rare later events;
    separate slot readouts need not impose identical patient ranking by time.
    Single-visit patients have missing delta explicitly marked, not fabricated.
    """
    def __init__(self, hidden_dim, horizons, width=64, dropout=.15):
        super().__init__()
        self.horizons = tuple(horizons)
        slots = len(horizons) + 1
        self.key = nn.Linear(hidden_dim, width, bias=False)
        self.query = nn.Parameter(torch.empty(slots, width))
        nn.init.normal_(self.query, std=.02)
        self.decay = nn.Parameter(torch.zeros(slots))
        self.register_buffer("time_scale", torch.tensor([math.log1p(horizons[0])] + [math.log1p(h) for h in horizons]))
        # latest, horizon-attended history, latest-minus-earlier, HACED state;
        # seven M1 time/missing features + has_earlier.
        self.trunk = nn.Sequential(nn.Linear(4 * hidden_dim + 8, width), nn.GELU(), nn.Dropout(dropout))
        self.readout_weight = nn.Parameter(torch.zeros(slots, width))
        self.bias = nn.Parameter(torch.full((slots,), -2.))
        self.register_buffer("support", torch.ones(slots, dtype=torch.bool))
        self.register_buffer("recurrence_weights", torch.ones(2, len(horizons), 2))

    def initialize_from_train(self, contract):
        if contract["version"] != VERSION or tuple(contract["horizons"]) != self.horizons:
            raise ValueError("Event-time training contract differs.")
        with torch.no_grad():
            self.bias.copy_(self.bias.new_tensor(contract["initial_logits"]))
            self.support.copy_(self.support.new_tensor(contract["support"]))
            self.recurrence_weights.copy_(self.recurrence_weights.new_tensor(contract["recurrence_weights"]))

    def forward(self, states, haced_states, visit_mask, recency, m1_features):
        mask = visit_mask.bool()
        if not mask.any(1).all() or m1_features.shape[:2] != mask.shape or m1_features.shape[-1] < 7:
            raise ValueError("Event-time head requires real historical visits and M1 time features.")
        n = mask.sum(1)
        last = n.long() - 1
        row = torch.arange(len(states), device=states.device)
        latest = states[row, last]
        earlier_mask = mask.clone(); earlier_mask[row, last] = False
        earlier = (states * earlier_mask.unsqueeze(-1)).sum(1) / earlier_mask.sum(1).clamp_min(1).unsqueeze(-1)
        has_earlier = (n > 1).float()
        delta = (latest - earlier) * has_earlier.unsqueeze(-1)
        score = torch.einsum("btw,kw->bkt", self.key(states), self.query) / math.sqrt(self.query.shape[-1])
        score = score - F.softplus(self.decay)[None, :, None] * torch.log1p(recency)[:, None, :] / self.time_scale[None, :, None]
        score = score.masked_fill(~mask[:, None, :], -1e9)
        attention = torch.softmax(score, -1) * mask[:, None, :]
        attention = attention / attention.sum(-1, keepdim=True).clamp_min(1e-6)
        context = torch.einsum("bkt,btd->bkd", attention, states)
        slots = len(self.horizons) + 1
        expand = lambda x: x[:, None, :].expand(-1, slots, -1)
        metadata = torch.cat([m1_features[row, last, :7], has_earlier[:, None]], -1)
        # Atom and first interval share the existing 7d HACED state, but have
        # different attention queries/readouts. Other intervals use own state.
        z = torch.cat([haced_states[:, :1], haced_states], 1)
        representation = torch.cat([expand(latest), context, expand(delta), z, expand(metadata)], -1)
        latent = self.trunk(representation)
        hazard_logits = torch.einsum("bkw,kw->bk", latent, self.readout_weight) + self.bias
        logits, probability = cumulative_from_hazards(hazard_logits, self.support)
        return {"logits": logits, "probabilities": probability, "risk": probability,
                "event_time_logits": hazard_logits, "event_time_attention": attention,
                "index_event_probability": torch.sigmoid(hazard_logits[:, 0]),
                "interval_hazard": torch.sigmoid(hazard_logits[:, 1:]) * self.support[1:],
                "cumulative_hazard": torch.cumsum(F.softplus(hazard_logits.clamp(-30., 30.)) * self.support, -1)[:, 1:]}


def event_time_likelihood(logits, targets, masks):
    # Per-person sum of observed conditional log-likelihood terms. No division
    # by future bins that are censored or after the first event.
    loss = F.binary_cross_entropy_with_logits(logits, targets.float(), reduction="none")
    return (loss * masks).sum() / masks[:, 0].sum().clamp_min(1)


def recurrence_balanced_loss(logits, targets, masks, prior, weights):
    y = targets.long()
    horizon = torch.arange(logits.shape[1], device=logits.device)[None, :]
    w = weights[prior.long()[:, None], horizon, y]
    raw = F.binary_cross_entropy_with_logits(logits, targets.float(), reduction="none")
    return (raw * w * masks).sum() / masks.sum().clamp_min(1)
