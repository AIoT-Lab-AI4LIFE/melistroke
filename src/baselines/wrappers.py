"""Adapters that let the ported baselines run inside the HACED harness.

Every baseline here keeps the architecture exactly as it is on the `main`
branch. What changes is only the plumbing: instead of each model bringing its
own dataset, trainer and fold logic, they all consume the batch dict that
``HACEDDataset`` already produces and return the ``{"logits": ...}`` contract
that ``HACEDTrainer`` already understands.

That is deliberate. The paper states that all methods share cohort
construction, temporal filtering, splits and metric implementations; running the
baselines through a second pipeline would quietly break that and make the
comparison table meaningless. With this wrapper the only thing that differs
between a baseline row and the HACED row is the architecture.

Forward conventions are copied from ``MultiHorizonSequenceTrainer`` on `main`:
a tuple output means ``outputs[0]`` is the logits, and 3-D logits are read at
the last valid visit.
"""

from __future__ import annotations

import torch
import torch.nn as nn


def dense_visit_features(batch: dict) -> torch.Tensor:
    """Flatten the structured channels into the (B, T, F) matrix these models expect.

    Order matches the sequence benchmark on `main`: diagnoses, laboratory values,
    then the laboratory observation mask. The mask is a feature in its own right
    because an unmeasured lab differs from a measured zero.
    """
    return torch.cat([batch["icd_seq"], batch["lab_seq"], batch["lab_mask"]], dim=-1)


def dense_feature_dim(num_icd_features: int, num_lab_items: int) -> int:
    return int(num_icd_features) + 2 * int(num_lab_items)


def _visit_lengths(batch: dict) -> torch.Tensor:
    return batch["visit_mask"].sum(dim=1).clamp_min(1).long()


def _extract_logits(outputs):
    """Mirror MultiHorizonSequenceTrainer._extract_logits_and_aux."""
    if isinstance(outputs, dict):
        return outputs["logits"], outputs
    if isinstance(outputs, (tuple, list)):
        return outputs[0], {"tuple_aux": tuple(outputs[1:])}
    return outputs, {}


def _last_step_logits(logits: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    """Mirror MultiHorizonSequenceTrainer._last_step_logits."""
    if logits.dim() != 3:
        return logits
    last = (lengths - 1).clamp_min(0)
    return logits[torch.arange(logits.size(0), device=logits.device), last]


class DenseSequenceBaseline(nn.Module):
    """Wraps any model with a ``(x_seq, lengths, x_static, times)`` signature.

    Covers LSTM, HiTANet and ODE-GAT. ``times`` is the reverse time-to-last-visit
    channel, which is what HiTANet's time projector expects.
    """

    def __init__(self, core: nn.Module, ode_lambda_1: float = 0.0, ode_lambda_2: float = 0.0):
        super().__init__()
        self.core = core
        self.ode_lambda_1 = float(ode_lambda_1)
        self.ode_lambda_2 = float(ode_lambda_2)

    def set_adj_matrix(self, adj: torch.Tensor) -> None:
        if hasattr(self.core, "set_adj_matrix"):
            self.core.set_adj_matrix(adj)

    def _ode_aux(self, aux: dict, lengths: torch.Tensor, seq_len: int, device):
        """Port of MultiHorizonSequenceTrainer._ode_aux_loss.

        Returned through aux_loss_terms so HACEDTrainer._compute_loss adds it the
        same way it adds HACED's own auxiliary terms.
        """
        tuple_aux = aux.get("tuple_aux")
        if not tuple_aux or len(tuple_aux) < 2:
            return {}, {}
        if self.ode_lambda_1 <= 0 and self.ode_lambda_2 <= 0:
            return {}, {}
        h_ode, attention_weights = tuple_aux[0], tuple_aux[1]
        mask = (torch.arange(seq_len, device=device)[None, :] < lengths[:, None]).float()
        terms, weights = {}, {}
        if self.ode_lambda_1 > 0 and h_ode.size(1) > 1:
            h_diff = h_ode[:, 1:, :] - h_ode[:, :-1, :]
            mask_diff = mask[:, 1:] * mask[:, :-1]
            terms["ode_temporal_smoothness"] = (
                ((h_diff ** 2).mean(dim=-1) * mask_diff).sum() / mask_diff.sum().clamp_min(1.0)
            )
            weights["ode_temporal_smoothness"] = self.ode_lambda_1
        if self.ode_lambda_2 > 0:
            terms["ode_attention_l2"] = (
                ((attention_weights ** 2).mean(dim=(2, 3)) * mask).sum() / mask.sum().clamp_min(1.0)
            )
            weights["ode_attention_l2"] = self.ode_lambda_2
        return terms, weights

    def forward(self, batch: dict, return_explanations: bool = False) -> dict:
        del return_explanations
        x_seq = dense_visit_features(batch)
        lengths = _visit_lengths(batch)
        outputs = self.core(
            x_seq,
            lengths,
            batch["demo"],
            times=batch["time_intervals"].squeeze(-1),
        )
        logits, aux = _extract_logits(outputs)
        logits = _last_step_logits(logits, lengths)
        terms, weights = self._ode_aux(aux, lengths, x_seq.size(1), x_seq.device)
        return {
            "logits": logits,
            "probabilities": torch.sigmoid(logits),
            "aux_loss_terms": terms,
            "aux_loss_weights": weights,
        }


class BatchDictBaseline(nn.Module):
    """Wraps models that already consume the HACED batch dict (TFT-BCE)."""

    def __init__(self, core: nn.Module):
        super().__init__()
        self.core = core

    def forward(self, batch: dict, return_explanations: bool = False) -> dict:
        del return_explanations
        out = self.core(batch)
        logits = out["logits"]
        return {
            "logits": logits,
            "probabilities": out.get("probabilities", torch.sigmoid(logits)),
            "aux_loss_terms": {},
            "aux_loss_weights": {},
        }
