"""Small clinical-only and frozen-HACED residual boosted readouts.

Masked log loss fits TRAIN only; a common tree configuration/round/lambda is
selected by VAL macro AP. TEST is intentionally absent from the fitting API.
The zero-residual candidate exactly reproduces its supplied base logits.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from pathlib import Path
import json

import numpy as np
from sklearn.metrics import average_precision_score
import xgboost as xgb

from src.haced.clinical_features import file_sha, save_json
from src.haced.head_probe import check_disjoint

VERSION = "clinical_hybrid_boost_v1"


def validate_settings(settings):
    required = {"depths", "reg_lambdas", "learning_rate", "max_rounds", "eval_every",
                "lambda_grid", "min_delta", "min_child_weight", "threads", "seed"}
    if set(settings) != required:
        raise ValueError(f"Unknown/missing booster settings: {set(settings)^required}")
    for key in ("depths", "reg_lambdas", "lambda_grid"):
        if not settings[key] or not np.isfinite(settings[key]).all():
            raise ValueError(f"Invalid {key} grid.")
    if any(int(d) != d or not 1 <= d <= 5 for d in settings["depths"]):
        raise ValueError("Clinical trees must be shallow (depth 1..5).")
    if any(v <= 0 for v in settings["reg_lambdas"]):
        raise ValueError("Positive L2 regularization required.")
    if 0. not in settings["lambda_grid"] or any(not 0 <= v <= 1 for v in settings["lambda_grid"]):
        raise ValueError("lambda_grid must include zero and be contained in [0,1].")
    for key in ("max_rounds", "eval_every", "threads"):
        if int(settings[key]) != settings[key] or settings[key] < 1:
            raise ValueError(f"Positive integral {key} required.")
    if (not 0 < settings["learning_rate"] <= 1 or settings["min_delta"] < 0
            or settings["min_child_weight"] <= 0
            or not np.isfinite([settings[k] for k in ("learning_rate", "min_delta", "min_child_weight")]).all()):
        raise ValueError("Invalid booster optimizer/selection settings.")


def validate_matrix(part, names):
    x = np.asarray(part["clinical"], dtype=np.float32)
    if x.shape != (len(part["idx"]), len(names)) or np.isinf(x).any():
        raise ValueError("Clinical feature dimensions/infinite values invalid.")
    return x


def masked_ap(y, masks, logits, supported):
    ap, nll = [], []
    for h in range(y.shape[1]):
        keep = masks[:, h].astype(bool)
        if not supported[h] or len(np.unique(y[keep, h])) != 2:
            continue
        yy, zz = y[keep, h], logits[keep, h]
        ap.append(average_precision_score(yy, zz))
        nll.append(np.mean(np.logaddexp(0., zz)-yy*zz))
    if not ap:
        raise ValueError("No supported two-class validation horizon.")
    return float(np.mean(ap)), float(np.mean(nll))


@dataclass
class ClinicalBooster:
    models: list
    feature_names: list[str]
    supported: np.ndarray
    rounds: int
    multiplier: float
    selection: dict

    def correction(self, clinical):
        x = np.asarray(clinical, dtype=np.float32)
        if x.ndim != 2 or x.shape[1] != len(self.feature_names) or np.isinf(x).any():
            raise ValueError("Clinical model received wrong schema/numerics.")
        output = np.zeros((len(x), len(self.models)), dtype=np.float64)
        if self.multiplier == 0 or self.rounds == 0:
            return output
        data = xgb.DMatrix(x, feature_names=self.feature_names, base_margin=np.zeros(len(x)))
        for h, model in enumerate(self.models):
            if model is not None:
                output[:, h] = model.predict(data, output_margin=True, iteration_range=(0, self.rounds))
        return output

    def decision_function(self, clinical, base_logits):
        base = np.asarray(base_logits, dtype=np.float64)
        if base.shape != (len(clinical), len(self.models)) or not np.isfinite(base).all():
            raise ValueError("Finite base logits with matching horizons required.")
        if self.multiplier == 0:
            return base.copy()  # Never round, calibrate or reconstruct the archived zero candidate.
        return base + self.multiplier*self.correction(clinical)

    def save(self, directory):
        path = Path(directory); path.mkdir(parents=True, exist_ok=True)
        files = {}
        for h, model in enumerate(self.models):
            if model is not None:
                name = f"horizon_{h}.json"
                # Do not ship unused post-selection trees or attribute their gains.
                model[:self.rounds].save_model(path/name)
                files[name] = file_sha(path/name)
        save_json(path/"model.json", {"version": VERSION, "feature_names": self.feature_names,
            "supported": self.supported.tolist(), "rounds": self.rounds, "multiplier": self.multiplier,
            "selection": self.selection, "models": files, "xgboost": xgb.__version__})

    @classmethod
    def load(cls, directory):
        path = Path(directory); metadata = json.loads((path/"model.json").read_text())
        if metadata["version"] != VERSION:
            raise ValueError("Clinical model version mismatch.")
        models = []
        for h, _ in enumerate(metadata["supported"]):
            name = f"horizon_{h}.json"
            if name not in metadata["models"]:
                models.append(None); continue
            if file_sha(path/name) != metadata["models"][name]:
                raise ValueError("Clinical booster checksum changed.")
            model = xgb.Booster(); model.load_model(path/name)
            model.set_param({"nthread": 2})
            if model.feature_names != metadata["feature_names"]:
                raise ValueError("Stored tree feature schema changed.")
            models.append(model)
        return cls(models, metadata["feature_names"], np.asarray(metadata["supported"], bool),
                   metadata["rounds"], metadata["multiplier"], metadata["selection"])


def train_priors(train):
    y, m = np.asarray(train["labels"]), np.asarray(train["masks"])
    positives, counts = (y*m).sum(0), m.sum(0)
    p = (positives+.5)/(counts+1.)
    return np.log(p)-np.log1p(-p)


def select_booster(train, val, base_train, base_val, names, settings, *, clinical_only=False, logger=None):
    """No test argument; no preprocessing/scaler is fitted on validation."""
    validate_settings(settings); check_disjoint(train, val)
    xt, xv = validate_matrix(train, names), validate_matrix(val, names)
    y, masks = np.asarray(train["labels"]), np.asarray(train["masks"])
    vy, vm = np.asarray(val["labels"]), np.asarray(val["masks"])
    h_count = y.shape[1]
    bt, bv = np.asarray(base_train, float), np.asarray(base_val, float)
    if bt.shape != y.shape or bv.shape != vy.shape or not np.isfinite(bt).all() or not np.isfinite(bv).all():
        raise ValueError("Base logits must be finite and label-shaped.")
    supported = np.asarray([len(np.unique(y[masks[:, h].astype(bool), h])) == 2 for h in range(h_count)])
    if not supported.any():
        raise ValueError("No train horizon contains both classes.")
    baseline_ap, baseline_nll = masked_ap(vy, vm, bv, supported)
    search = [{"depth": 0, "reg_lambda": 0., "rounds": 0, "multiplier": 0.,
               "validation_macro_AUPRC": baseline_ap, "validation_macro_NLL": baseline_nll}]
    best_score, best_models, best_row = baseline_ap, [None]*h_count, search[0]
    lambda_grid = [1.] if clinical_only else sorted(set(settings["lambda_grid"])-{0.})
    rounds = sorted(set(range(settings["eval_every"], settings["max_rounds"]+1, settings["eval_every"]))
                    | {settings["max_rounds"]})
    for depth, l2 in product(sorted(set(settings["depths"])), sorted(set(settings["reg_lambdas"]), reverse=True)):
        models, correction = [], {}
        for h in range(h_count):
            if not supported[h]:
                models.append(None); continue
            keep = masks[:, h].astype(bool)
            data = xgb.DMatrix(xt[keep], label=y[keep, h], base_margin=bt[keep, h], feature_names=names)
            model = xgb.train({"objective": "binary:logistic", "tree_method": "hist",
                "max_depth": depth, "eta": settings["learning_rate"], "lambda": l2,
                "min_child_weight": settings["min_child_weight"], "nthread": settings["threads"],
                "seed": settings["seed"], "subsample": 1., "colsample_bytree": 1., "verbosity": 0},
                data, num_boost_round=settings["max_rounds"])
            models.append(model)
            val_data = xgb.DMatrix(xv, feature_names=names, base_margin=np.zeros(len(xv)))
            for n in rounds:
                correction[h, n] = model.predict(val_data, output_margin=True, iteration_range=(0, n)).astype(float)
        for n, multiplier in product(rounds, lambda_grid):
            z = bv.copy()
            for h in range(h_count):
                if supported[h]:
                    z[:, h] += multiplier*correction[h, n]
            score, nll = masked_ap(vy, vm, z, supported)
            row = {"depth": depth, "reg_lambda": l2, "rounds": n, "multiplier": multiplier,
                   "validation_macro_AUPRC": score, "validation_macro_NLL": nll}
            search.append(row)
            # Common settings for all horizons, ties retain lower-complexity candidate.
            if score > best_score+1e-8:
                best_score, best_models, best_row = score, models, row
        if logger:
            logger.info("Tree grid depth=%d L2=%g | best validation AP=%.5f (base %.5f)", depth, l2, best_score, baseline_ap)
    if best_score < baseline_ap+settings["min_delta"]:
        best_models, best_row = [None]*h_count, search[0]
    for row in search:
        row["selected"] = row is best_row
    receipt = {"fit_partition": "train", "selection_partition": "val", "test_used_for_selection": False,
               "objective": "masked_logloss_with_base_margin", "clinical_only": clinical_only,
               "baseline_validation_macro_AUPRC": baseline_ap, "min_delta": settings["min_delta"],
               "chosen": {k: v for k, v in best_row.items() if k != "selected"}, "search": search}
    return ClinicalBooster(best_models, list(names), supported, best_row["rounds"], best_row["multiplier"], receipt)
