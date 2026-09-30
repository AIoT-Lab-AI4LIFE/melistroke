"""Adapters that let the ported baselines run inside the HACED harness.

The models use the architectures ported from the `main` branch. Instead of each
model bringing its own dataset, trainer and fold logic, they consume the batch dict that
``HACEDDataset`` already produces and return the ``{"logits": ...}`` contract
that ``HACEDTrainer`` already understands.

That is deliberate. The paper states that all methods share cohort
construction, temporal filtering, splits and metric implementations; running the
baselines through a second pipeline would quietly break that and make the
comparison table meaningless. With this wrapper the only thing that differs
between a baseline row and the HACED row is the architecture.

Forward conventions are copied from ``MultiHorizonSequenceTrainer`` on `main`:
a tuple output means ``outputs[0]`` is the logits, and 3-D logits are read at
the last valid visit/window. ODE-GAT can compute the graph and classifier only
at that window when its loss does not consume historical graph attention.
"""

from __future__ import annotations

import numpy as np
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


def chronological_times(batch: dict) -> torch.Tensor:
    """Elapsed clock from the first retained window, in the dataset time unit."""
    if "elapsed_time" in batch:
        times = batch["elapsed_time"].squeeze(-1).cumsum(dim=1)
    else:
        recency = batch["time_intervals"].squeeze(-1)
        times = recency[:, :1] - recency
    return times * batch["visit_mask"].to(times.dtype)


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

    Covers LSTM, HiTANet and ODE-GAT. HiTANet reads reverse time-to-index;
    ODE-GAT reads an increasing clock so integration gaps are nonnegative.
    """

    def __init__(self, core: nn.Module, ode_lambda_1: float = 0.0, ode_lambda_2: float = 0.0,
                 chronological: bool = False, last_step_only: bool = False):
        super().__init__()
        self.core = core
        self.ode_lambda_1 = float(ode_lambda_1)
        self.ode_lambda_2 = float(ode_lambda_2)
        self.chronological = bool(chronological)
        # Attention L2 consumes every valid window. Temporal smoothness only
        # consumes the ODE trajectory, which the last-window readout preserves.
        self.last_step_only = bool(last_step_only) and self.ode_lambda_2 <= 0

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
        kwargs = {"last_only": True} if self.last_step_only else {}
        outputs = self.core(
            x_seq,
            lengths,
            batch["demo"],
            times=(chronological_times(batch) if self.chronological
                   else batch["time_intervals"].squeeze(-1)),
            **kwargs,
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


def structured_feature_names(icd_codes: list[str], include_other: bool, lab_names: list[str]) -> list[str]:
    """Name every column of ``dense_visit_features`` the way `main` names them.

    GT-BEHRT and KEDGN both discover their inputs by prefix (``icd::``, ``lab::``,
    ``lab_mask::``, ``omr::``), so the dense matrix has to be labelled with the
    same convention the sequence benchmark on `main` uses. Order must match
    ``dense_visit_features`` exactly: diagnoses, lab values, lab masks.

    The eICU cohorts have no OMR channel, so no ``omr::`` name is emitted and the
    two models are configured with their OMR groups disabled.
    """
    names = [f"icd::{code}" for code in icd_codes]
    if include_other:
        names.append("icd::OTHER")
    names.extend(f"lab::{name}" for name in lab_names)
    names.extend(f"lab_mask::{name}" for name in lab_names)
    return names


# Column names of ``_build_demo_vector``: normalized age, two sex indicators,
# then the canonical race one-hot. GT-BEHRT reads "age_norm" out of this to build
# its age embedding id.
STATIC_FEATURE_NAMES = [
    "age_norm", "sex_m", "sex_f",
    "race_white", "race_black", "race_asian", "race_hispanic", "race_other",
]


class _NumpyViewBaseline(nn.Module):
    """Base for baselines whose input view is rebuilt from the dense matrix.

    GT-BEHRT needs a visit graph and KEDGN needs a variable-level series; neither
    can read ``(B, T, F)`` directly. Both ship a fitted encoder on `main` that
    turns one dense sequence into their own view, so the wrapper calls that same
    encoder per sample instead of reimplementing the transformation.

    The encoder carries state fitted on the training fold (a token vocabulary and
    bin edges for GT-BEHRT, normalisation statistics for KEDGN). It is attached
    by ``run_baselines.py`` after the training dataset exists, mirroring how the
    ODE-GAT adjacency is estimated -- fitting it anywhere else would leak the
    test distribution.
    """

    def __init__(self, core: nn.Module):
        super().__init__()
        self.core = core
        self.encoder = None

    def set_view_encoder(self, encoder) -> None:
        self.encoder = encoder

    def _require_encoder(self):
        if self.encoder is None:
            raise RuntimeError(
                f"{type(self).__name__} has no view encoder. run_baselines.py must call "
                "set_view_encoder() with the encoder fitted on the training fold."
            )
        return self.encoder

    @staticmethod
    def _numpy_view(batch: dict):
        x = dense_visit_features(batch).detach().cpu().numpy()
        lengths = _visit_lengths(batch)
        times = batch["time_intervals"].squeeze(-1).detach().cpu().numpy()
        demo = batch["demo"].detach().cpu().numpy()
        return x, lengths, times, demo

    @staticmethod
    def _stack(rows: list[dict], keys, device) -> dict:
        import numpy as _np

        out = {}
        for key in keys:
            arr = _np.stack([row[key] for row in rows])
            tensor = torch.from_numpy(arr)
            if tensor.dtype == torch.bool:
                out[key] = tensor.to(device)
            elif tensor.dtype.is_floating_point:
                out[key] = tensor.float().to(device)
            else:
                out[key] = tensor.long().to(device)
        return out


class GraphViewBaseline(_NumpyViewBaseline):
    """GT-BEHRT: one medical-code graph per visit, then a temporal Transformer."""

    KEYS = ("node_ids", "node_type_ids", "node_mask", "visit_mask",
            "age_ids", "time_ids", "type_ids", "pos_ids")

    def forward(self, batch: dict, return_explanations: bool = False) -> dict:
        del return_explanations
        tokenizer = self._require_encoder()
        x, lengths, times, demo = self._numpy_view(batch)
        rows = [
            tokenizer.encode_sequence(
                x[i], int(lengths[i].item()), static=demo[i], times_days=times[i]
            )
            for i in range(x.shape[0])
        ]
        view = self._stack(rows, self.KEYS, batch["visit_mask"].device)
        view["node_mask"] = view["node_mask"].bool()
        view["visit_mask"] = view["visit_mask"].bool()
        out = self.core(**view)
        logits = out["logits"]
        return {
            "logits": logits,
            "probabilities": torch.sigmoid(logits),
            "aux_loss_terms": {},
            "aux_loss_weights": {},
        }


class VariableViewBaseline(_NumpyViewBaseline):
    """KEDGN: per-variable irregular series with explicit observation masks."""

    KEYS = ("values", "observed_mask", "times", "avg_interval")

    def __init__(self, core: nn.Module, use_static: bool = True):
        super().__init__(core)
        self.use_static = bool(use_static)

    def forward(self, batch: dict, return_explanations: bool = False) -> dict:
        del return_explanations
        adapter = self._require_encoder()
        x, lengths, times, _ = self._numpy_view(batch)
        times = chronological_times(batch).detach().cpu().numpy()
        rows = [
            adapter.transform_sequence(x[i], int(lengths[i].item()), times_days=times[i])
            for i in range(x.shape[0])
        ]
        view = self._stack(rows, self.KEYS, batch["visit_mask"].device)
        logits = self.core(
            values=view["values"],
            observed_mask=view["observed_mask"],
            lengths=lengths.to(batch["visit_mask"].device),
            avg_interval=view["avg_interval"],
            times=view["times"],
            static=batch["demo"] if self.use_static else None,
        )
        return {
            "logits": logits,
            "probabilities": torch.sigmoid(logits),
            "aux_loss_terms": {},
            "aux_loss_weights": {},
        }


class TokenStreamBaseline(_NumpyViewBaseline):
    """ETHOS: the visit sequence serialised into an event-token stream.

    The tokenizer signature takes a label, but the multi-horizon runner on `main`
    passes a vector of zeros there and carries the real labels separately
    (``run_sequence_multihorizon.py:322-327``). The outcome token is a constant
    placeholder, so no label ever enters the token stream and the LM objective is
    pure next-event prediction. This wrapper does the same.

    Stage-2's combined objective is expressed through ``aux_loss_terms``: the
    wrapper hands the LM loss to ``HACEDTrainer._compute_loss`` with weight
    ``stage2_lm_weight``, reproducing
    ``stage2_cls_weight * cls + stage2_lm_weight * lm`` from
    ``MultiHorizonEthosTrainer`` on `main`.
    """

    def __init__(self, core: nn.Module, lm_weight: float = 0.1, time_unit: str = "days"):
        super().__init__(core)
        self.lm_weight = float(lm_weight)
        self.time_unit = str(time_unit).lower()
        if self.time_unit not in {"days", "hours"}:
            raise ValueError(f"Unsupported ETHOS time_unit={time_unit!r}.")

    def _tokenize(self, batch: dict):
        tokenizer = self._require_encoder()
        x, lengths, times, demo = self._numpy_view(batch)
        times = chronological_times(batch).detach().cpu().numpy()
        # ETHOS separator boundaries are explicitly defined in days. A 4h gap
        # must produce a 2h-6h token, rather than a multi-day token.
        if self.time_unit == "hours":
            times = times / 24.0
        # Placeholder outcome token, exactly as the multi-horizon runner on
        # `main` does. Passing batch["targets"] here would both crash on the
        # (B, K) shape and put a label inside the stream.
        dummy = np.zeros((x.shape[0],), dtype=np.int64)
        tokenized = tokenizer.transform(
            X_seq=x,
            lengths=lengths.cpu().numpy(),
            y=dummy,
            X_static=demo,
            times=times,
        )
        device = batch["visit_mask"].device
        as_long = lambda a: torch.from_numpy(np.asarray(a)).long().to(device)  # noqa: E731
        return (as_long(tokenized.prefix_ids), as_long(tokenized.prefix_mask),
                as_long(tokenized.input_ids), as_long(tokenized.attention_mask))

    def pretrain(self, loader, epochs: int, lr: float, weight_decay: float,
                 grad_clip: float, device, patience: int = 0, logger=None) -> None:
        """Stage 1: prefix-LM next-token pre-training over the event stream."""
        if epochs <= 0:
            return
        optimizer = torch.optim.AdamW(self.core.parameters(), lr=lr, weight_decay=weight_decay)
        best, bad = float("inf"), 0
        self.core.to(device)
        for epoch in range(int(epochs)):
            self.core.train()
            total, seen = 0.0, 0
            for batch in loader:
                batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
                _, _, input_ids, attention_mask = self._tokenize(batch)
                optimizer.zero_grad()
                loss, _ = self.core.compute_lm_loss(input_ids, attention_mask)
                loss.backward()
                if grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(self.core.parameters(), grad_clip)
                optimizer.step()
                total += float(loss.item())
                seen += 1
            mean = total / max(seen, 1)
            if logger is not None:
                logger.info(f"ETHOS prefix-LM pretrain | epoch {epoch:02d} | lm_loss={mean:.4f}")
            if mean < best - 1e-4:
                best, bad = mean, 0
            else:
                bad += 1
                if patience > 0 and bad >= patience:
                    if logger is not None:
                        logger.info(f"ETHOS pretrain early stop at epoch {epoch:02d}")
                    break

    def forward(self, batch: dict, return_explanations: bool = False) -> dict:
        del return_explanations
        prefix_ids, prefix_mask, input_ids, attention_mask = self._tokenize(batch)
        logits = self.core.classify_multihorizon_from_prefix(prefix_ids, prefix_mask)
        terms, weights = {}, {}
        if self.training and self.lm_weight > 0:
            lm_loss, _ = self.core.compute_lm_loss(input_ids, attention_mask)
            terms["ethos_lm"] = lm_loss
            weights["ethos_lm"] = self.lm_weight
        return {
            "logits": logits,
            "probabilities": torch.sigmoid(logits),
            "aux_loss_terms": terms,
            "aux_loss_weights": weights,
        }
