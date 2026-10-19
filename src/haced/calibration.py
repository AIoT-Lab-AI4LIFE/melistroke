"""Small validation-only calibration primitives; no model fitting on test."""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit


def fit_positive_platt(logits, labels, regularization=1e-3):
    z, y = np.asarray(logits, dtype=float), np.asarray(labels, dtype=float)
    if z.shape != y.shape or z.ndim != 1 or not np.isfinite(z).all():
        raise ValueError("Invalid calibration arrays.")
    if not len(y) or np.unique(y).size < 2:
        return {"a": 1., "b": 0., "status": "identity_single_class", "n": len(y)}
    scale = max(float(z.std()), 1.)
    center = float(z.mean())
    x = (z - center) / scale
    prevalence = np.clip(y.mean(), 1e-6, 1-1e-6)
    initial = np.array([1., np.log(prevalence / (1-prevalence))])

    def objective(theta):
        slope, intercept = theta
        calibrated = slope * x + intercept
        penalty = regularization * (slope * slope + intercept * intercept) / 2
        loss = np.mean(np.logaddexp(0., calibrated) - y * calibrated) + penalty
        error = expit(calibrated) - y
        grad = np.array([np.mean(error * x), error.mean()]) + regularization * theta
        return loss, grad

    result = minimize(objective, initial, jac=True, method="L-BFGS-B",
                      bounds=[(1e-6, 100.), (-30., 30.)], options={"maxiter": 1000, "ftol": 1e-12})
    if not result.success or not np.isfinite(result.x).all():
        raise RuntimeError(f"Calibration optimizer failed: {result.message}")
    a = float(result.x[0] / scale)
    return {"a": a, "b": float(result.x[1] - a * center), "status": "fitted_positive_slope",
            "n": len(y), "positive": int(y.sum()), "regularization": regularization}


def apply_platt(logits, parameters):
    return expit(parameters["a"] * np.asarray(logits, dtype=float) + parameters["b"])


def monotone_probabilities(probabilities):
    """Equal-weight PAV projection across cumulative horizons, without labels.

    Unlike per-head Platt, projection may change ranking, so report separately.
    Only genuinely supported horizons should be passed to this function.
    """
    p = np.asarray(probabilities, dtype=float)
    if p.ndim != 2 or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Invalid cumulative probabilities.")
    out = np.empty_like(p)
    for i, row in enumerate(p):
        blocks = []
        for value in row:
            blocks.append([float(value), 1])
            while len(blocks) >= 2 and blocks[-2][0] > blocks[-1][0]:
                b, a = blocks.pop(), blocks.pop()
                n = a[1] + b[1]
                blocks.append([(a[0]*a[1] + b[0]*b[1])/n, n])
        out[i] = np.concatenate([np.repeat(v, n) for v, n in blocks])
    return out
