"""Regularized linear readout on frozen HACED representations.

Feature scaling and fitting use TRAIN observed pairs only. One common C is
chosen on validation macro AP; no test data are accepted by selection. This
is a readout diagnostic, not full DFR, a backbone update, or calibration.
"""
from __future__ import annotations

from dataclasses import dataclass
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

VERSION = "haced_frozen_linear_probe_v1"


def validate_partition(part):
    x, y, m = (np.asarray(part[k]) for k in ("features", "labels", "masks"))
    if x.ndim != 3 or y.shape != x.shape[:2] or m.shape != y.shape or not len(x):
        raise ValueError("Malformed frozen-representation partition.")
    if not np.isfinite(x).all() or not np.isin(y, [0, 1]).all() or not np.isin(m, [0, 1]).all():
        raise ValueError("Nonfinite features or nonbinary targets/masks.")
    for key in ("idx", "patient_id", "sample_id"):
        if np.asarray(part[key]).shape != (len(x),):
            raise ValueError(f"Missing/malformed partition identity: {key}.")
    if len(np.unique(part["idx"])) != len(x) or len(np.unique(part["sample_id"])) != len(x):
        raise ValueError("Duplicate representation sample.")


def check_disjoint(train, val):
    validate_partition(train); validate_partition(val)
    if train["features"].shape[1:] != val["features"].shape[1:]:
        raise ValueError("Representation dimensions differ.")
    for key in ("idx", "patient_id", "sample_id"):
        if set(np.asarray(train[key]).astype(str)) & set(np.asarray(val[key]).astype(str)):
            raise ValueError(f"Partition leakage: {key}.")


@dataclass
class FrozenLinearHead:
    mean: np.ndarray
    scale: np.ndarray
    coef: np.ndarray
    intercept: np.ndarray
    supported: np.ndarray
    class_counts: np.ndarray
    C: float

    def decision_function(self, features):
        x = np.asarray(features, dtype=np.float64)
        if x.ndim != 3 or x.shape[1:] != self.mean.shape or not np.isfinite(x).all():
            raise ValueError("Linear head received wrong/nonfinite representation.")
        return (((x-self.mean) / self.scale) * self.coef).sum(-1) + self.intercept

    def to_arrays(self):
        return {"version": np.asarray(VERSION), "mean": self.mean, "scale": self.scale,
                "coef": self.coef, "intercept": self.intercept, "supported": self.supported,
                "class_counts": self.class_counts, "C": np.asarray(self.C)}

    @classmethod
    def from_arrays(cls, arrays):
        if str(arrays["version"]) != VERSION:
            raise ValueError("Unknown frozen head version.")
        names = ("mean", "scale", "coef", "intercept", "supported", "class_counts")
        out = cls(**{name: np.array(arrays[name], copy=True) for name in names}, C=float(arrays["C"]))
        if out.mean.ndim != 2 or out.scale.shape != out.mean.shape or out.coef.shape != out.mean.shape:
            raise ValueError("Invalid head dimensions.")
        h = out.mean.shape[0]
        if out.intercept.shape != (h,) or out.supported.shape != (h,) or out.class_counts.shape != (h, 2):
            raise ValueError("Invalid head metadata.")
        if not all(np.isfinite(getattr(out, n)).all() for n in ("mean", "scale", "coef", "intercept")) or (out.scale <= 0).any():
            raise ValueError("Invalid head numeric state.")
        return out


def fit_head(train, C, *, max_iter=2000, tol=1e-6):
    validate_partition(train)
    if not np.isfinite(C) or C <= 0 or max_iter < 1 or not np.isfinite(tol) or tol <= 0:
        raise ValueError("Invalid linear-head optimizer settings.")
    x, y, m = (np.asarray(train[k]) for k in ("features", "labels", "masks"))
    h, dim = x.shape[1:]
    mean, scale, coef = np.zeros((h, dim)), np.ones((h, dim)), np.zeros((h, dim))
    intercept, supported, class_counts = np.zeros(h), np.zeros(h, bool), np.zeros((h, 2), int)
    for j in range(h):
        obs = m[:, j].astype(bool); xx, yy = x[obs, j].astype(float), y[obs, j].astype(int)
        class_counts[j] = [int((yy == 0).sum()), int((yy == 1).sum())]
        if not len(yy):
            continue  # Stored but explicitly unsupported; never evaluated as a learned horizon.
        mean[j], scale[j] = xx.mean(0), xx.std(0)
        constant = scale[j] < 1e-6
        scale[j, constant] = 1.
        if np.unique(yy).size < 2:
            p = (yy.sum() + .5) / (len(yy) + 1.)
            intercept[j] = np.log(p) - np.log1p(-p)
            continue
        supported[j] = True
        # No class/group weights or resampling in this first diagnostic.
        clf = LogisticRegression(C=float(C), solver="lbfgs", max_iter=int(max_iter),
                                 tol=float(tol), random_state=0)
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            try:
                clf.fit((xx-mean[j]) / scale[j], yy)
            except ConvergenceWarning as exc:
                raise RuntimeError("Probe did not converge; increase head_probe.max_iter.") from exc
        coef[j], intercept[j] = clf.coef_[0], clf.intercept_[0]
        coef[j, constant] = 0.
    return FrozenLinearHead(mean, scale, coef, intercept, supported, class_counts, float(C))


def select_head(train, val, c_grid, *, max_iter=2000, tol=1e-6):
    """Return head + validation-only search receipt; deliberately no test arg."""
    check_disjoint(train, val)
    grid = sorted(set(map(float, c_grid)))
    if not grid or any(not np.isfinite(c) or c <= 0 for c in grid):
        raise ValueError("C grid must contain positive finite numbers.")
    best, best_ap, rows = None, -float("inf"), []
    for C in grid:
        head = fit_head(train, C, max_iter=max_iter, tol=tol)
        logits = head.decision_function(val["features"])
        aps, aucs, nlls = [], [], []
        for j in range(logits.shape[1]):
            mask = val["masks"][:, j].astype(bool); yy = val["labels"][mask, j]; z = logits[mask, j]
            if not head.supported[j] or np.unique(yy).size < 2:
                continue
            # True logits avoid saturated sigmoid ties during selection.
            aps.append(average_precision_score(yy, z)); aucs.append(roc_auc_score(yy, z))
            nlls.append(np.mean(np.logaddexp(0., z) - yy*z))
        if not aps:
            raise ValueError("No supported two-class validation horizon for head selection.")
        score = float(np.mean(aps))
        rows.append({"C": C, "validation_macro_AUPRC": score, "validation_macro_AUC": float(np.mean(aucs)),
                     "validation_macro_NLL": float(np.mean(nlls)), "supported_horizons": len(aps)})
        # Grid ascending: ties retain stronger regularization (smaller C).
        if score > best_ap + 1e-8:
            best, best_ap = head, score
    for row in rows: row["selected"] = row["C"] == best.C
    return best, rows


def frozen_head_inputs(model, batch):
    """Use exactly the source M1 BCE head inputs; no gradient/training path."""
    import torch
    if model.training or any(p.requires_grad for p in model.parameters()):
        raise ValueError("Representation extraction requires eval + completely frozen parameters.")
    if model.prediction_head != "bce" or model.m1_projection is None:
        raise ValueError("This diagnostic requires an M1 BCE source model.")
    with torch.inference_mode():
        encoded = model._encode_patient_state(batch, batch["time_intervals"])
        target = model.target_embedding(torch.zeros(len(batch["visit_mask"]), dtype=torch.long,
                                                    device=batch["visit_mask"].device))
        evidence = model.evidence(visit_states=encoded["visit_fused"], base_state=encoded["base_state"],
            visit_mask=batch["visit_mask"].bool(), recency_days=batch["time_intervals"].squeeze(-1),
            hist_features=batch.get("target_like_features"), target_embedding=target,
            hard_negative=batch.get("hard_negative"), has_any_note=batch.get("has_any_note"))
        if model.functional_ablation != "full":
            raise ValueError("Functional ablation must be disabled.")
        features = model._head_inputs(evidence, target)
        logits = model.bce_head(features).squeeze(-1)
        return features, logits, torch.sigmoid(logits)
